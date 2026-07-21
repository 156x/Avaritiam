"""
eval_harness.py — score a fine-tuned model on the frozen native eval set.

Runs three automated checks per eval example, at PRODUCTION sampling settings
(never temperature 0 — you must measure the model you will actually ship):

  1. keyword_recall     — fraction of protected keywords that survive in the
                          rewrite (terminology guarantee).
  2. meaning_preserved  — LLM-as-judge equivalence between AI source and the
                          model's rewrite (not vs. the gold human target, so
                          valid alternative rewrites aren't penalized).
  3. style_ok           — did the model emit a well-formed <SPEC>/<REWRITE>,
                          and is the rewrite's sentence-length variance in a
                          human-like range (not metronomic).

This is the SCOREBOARD that replaces detector scores. The weekly blind human
panel (A runs it) is the qualitative complement; this is the fast automated
gate for choosing checkpoints and sampling settings.

Two model backends:
  --backend gemini   quick smoke test using few-shot prompting (no GPU) so the
                     loop is exercisable before any fine-tune exists.
  --backend openai_compat  hits a local vLLM/OpenAI-style endpoint (your Modal
                     deployment or `vllm serve`) — the real evaluation path.

Usage:
    python eval_harness.py --backend gemini --limit 10
    python eval_harness.py --backend openai_compat \
        --base-url http://localhost:8000/v1 --model my-lora --temp 0.85 --min-p 0.07
"""

import argparse
import json
import re
import statistics
import sys

import config
import utils
import diagnostics

SPEC_RE = re.compile(r"<SPEC>(.*?)</SPEC>", re.S)
REWRITE_RE = re.compile(r"<REWRITE>(.*?)</REWRITE>", re.S)


# ------------------------------------------------------------- backends ----
def gemini_backend(temp):
    g = utils.Gemini()
    few_shot = (
        "You are a two-stage rewriting engine. Given AI-sounding text, first "
        "output <SPEC> (topic, keywords to keep, cliches/hedging to remove, "
        "target style), then <REWRITE> with the cleaned prose. Preserve all "
        "meaning and technical terms.\n\n")

    def run(user_text):
        return g.generate(few_shot + f"AI TEXT:\n{user_text}",
                          temperature=temp, max_output_tokens=1024)
    return run


def openai_compat_backend(base_url, model, temp, min_p):
    try:
        import requests
    except ImportError:
        sys.exit("pip install requests")

    def run(user_text):
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "temperature": temp,
            "max_tokens": 1024,
        }
        if min_p is not None:
            payload["extra_body"] = {"min_p": min_p}   # vLLM supports min_p
        r = requests.post(f"{base_url}/chat/completions", json=payload,
                          timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    return run


# --------------------------------------------------------------- checks ----
def keyword_recall(rewrite, keywords):
    if not keywords:
        return 1.0
    low = rewrite.lower()
    hits = sum(1 for k in keywords if k.lower() in low)
    return hits / len(keywords)


def style_ok(output):
    m = REWRITE_RE.search(output)
    if not m or not SPEC_RE.search(output):
        return False, "malformed_output"
    rewrite = m.group(1).strip()
    lens = [utils.word_count(s) for s in re.split(r"(?<=[.!?])\s+", rewrite)
            if utils.word_count(s) > 0]
    if len(lens) >= 5 and statistics.pstdev(lens) < 2.0:
        return False, "metronomic_output"
    return True, rewrite


MEANING_JUDGE = """Do these two passages assert the same facts and claims? \
Ignore style entirely. Return ONLY JSON: {{"equivalent": <1-5>, \
"reason": "<short>"}}.

A (input):
{a}

B (rewrite):
{b}"""


def meaning_preserved(judge_model, ai_source, rewrite):
    raw = judge_model.generate(
        MEANING_JUDGE.format(a=ai_source, b=rewrite),
        temperature=0.0, max_output_tokens=128)
    v = utils.extract_json(raw)
    return (v or {}).get("equivalent", 0), (v or {}).get("reason", "unparsed")


# ---------------------------------------------------------------- driver ----
def run(args):
    if args.backend == "gemini":
        model = gemini_backend(args.temp)
    else:
        model = openai_compat_backend(args.base_url, args.model, args.temp,
                                      args.min_p)
    judge = utils.Gemini()   # judge is always Gemini (cheap, free tier)

    recalls, equivs, style_pass = [], [], 0
    n = 0
    for rec in utils.read_jsonl(config.EVAL_OUT):
        if args.limit and n >= args.limit:
            break
        n += 1
        user_text = rec["messages"][1]["content"]
        meta = rec.get("_meta", {})
        keywords = meta.get("keywords_to_keep", [])

        output = model(user_text)
        ok, rewrite_or_reason = style_ok(output)
        style_pass += int(ok)
        rewrite = rewrite_or_reason if ok else output

        recalls.append(keyword_recall(rewrite, keywords))
        eq, _ = meaning_preserved(judge, user_text, rewrite)
        equivs.append(eq)

    if not n:
        sys.exit("No eval examples found. Run compile.py first.")

    print("\n=== eval results ===")
    print(f"  examples            : {n}")
    print(f"  keyword recall (avg): {statistics.mean(recalls):.2%}")
    print(f"  meaning equiv (avg) : {statistics.mean(equivs):.2f} / 5")
    print(f"  well-formed + rhythm: {style_pass / n:.0%}")
    print(f"  sampling            : temp={args.temp} min_p={args.min_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gemini", "openai_compat"],
                    default="gemini")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="lora")
    ap.add_argument("--temp", type=float, default=0.85)
    ap.add_argument("--min-p", type=float, default=0.07)
    ap.add_argument("--limit", type=int, default=None)
    run(ap.parse_args())
