"""
judge.py — Stage 3: meaning-preservation gate.

The AI-ification step is instructed to preserve meaning, but LLMs drift: they
drop a clause, soften a claim, or invent a detail. Every pair that drifts is a
BAD lesson (it teaches the rewrite model that changing meaning is acceptable),
so we reject it here. This is the automated half of meaning QA; A samples the
survivors to confirm the judge isn't leaking.

Judge direction matters: we check that the AI SOURCE preserved the meaning of
the HUMAN TARGET, and separately that no NEW facts were introduced, because at
training time the model must reproduce the target's meaning from the source.

WHY NOT GRAMMARLY HERE: this gate compares TWO texts for semantic equivalence
(same claims, no omissions, no fabrications). Grammar/quality checkers score
one text in isolation and cannot do cross-text meaning comparison — and
Grammarly exposes no public grammar API anyway (their 2026 developer APIs are
enterprise/education OAuth surfaces). Grammarly-style quality scoring belongs
in filter.py's target-quality gate, where a GRAMMAR_BACKEND=grammarly adapter
exists for orgs that hold Enterprise/Education credentials. Meaning judging
stays LLM-based (Gemini free tier).

Input : data/02_pairs.jsonl
Output: data/03_judged.jsonl                (verdict == "keep")
        data/rejects/judge_rejects.jsonl     (verdict == "reject" + reason)

Usage:
    python judge.py
    python judge.py --threshold 4   # min semantic-equivalence score (1-5)
"""

import argparse
import sys

import config
import utils

JUDGE_PROMPT = """You are a strict semantic-equivalence checker for a text \
rewriting dataset. You are given an ORIGINAL passage and a REWRITE of it. The \
rewrite was supposed to change only style, never meaning.

Judge ONLY meaning, never style or quality. Score each dimension 1-5.

Return ONLY a JSON object with these keys:
{{
  "equivalence": <1-5, do the two passages assert the same facts and claims>,
  "omissions": <1-5, 5 = nothing important dropped, 1 = major facts dropped>,
  "additions": <1-5, 5 = no new facts invented, 1 = significant fabrication>,
  "keywords_preserved": <true|false, are all technical terms/proper nouns kept>,
  "reason": "<one short sentence>"
}}

ORIGINAL:
{original}

REWRITE:
{rewrite}"""


def judge_pair(gemini, original, rewrite):
    prompt = JUDGE_PROMPT.format(original=original, rewrite=rewrite)
    raw = gemini.generate(prompt, temperature=config.JUDGE_TEMPERATURE,
                          max_output_tokens=256)
    verdict = utils.extract_json(raw)
    return verdict


def run(threshold=4):
    gemini = utils.Gemini()
    done = utils.existing_ids(config.JUDGED, key="pair_id")
    rejected = utils.existing_ids(
        config.REJECTS_DIR / "judge_rejects.jsonl", key="pair_id")
    seen = done | rejected

    kept = dropped = errored = 0
    for pair in utils.read_jsonl(config.PAIRS):
        pid = pair["pair_id"]
        if pid in seen:
            continue
        # NOTE: judge the human target as ORIGINAL vs ai_source as REWRITE
        v = judge_pair(gemini, pair["human_target"], pair["ai_source"])
        if v is None:
            utils.log_reject("judge", pair, "judge_unparseable")
            errored += 1
            continue

        ok = (v.get("equivalence", 0) >= threshold
              and v.get("omissions", 0) >= threshold
              and v.get("additions", 0) >= threshold
              and bool(v.get("keywords_preserved", False)))
        record = {**pair, "judge": v}
        if ok:
            utils.append_jsonl(config.JUDGED, record)
            kept += 1
        else:
            utils.log_reject("judge", record,
                             f"meaning:{v.get('reason', 'low_score')}")
            dropped += 1

    total = kept + dropped
    print(f"\n=== judge.py: kept {kept}, dropped {dropped}, "
          f"errored {errored} ===")
    if total:
        print(f"  keep rate: {kept / total:.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=4,
                    help="minimum 1-5 score on each meaning dimension")
    args = ap.parse_args()
    run(threshold=args.threshold)
