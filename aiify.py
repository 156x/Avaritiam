"""
aiify.py — Stage 2: generate AI-flavored SOURCE text from human TARGETS.

The inverted-pair core. Each clean human passage (the target the model should
learn to produce) is rewritten by an LLM into a generic, AI-sounding version
(the source the model will receive as input). Meaning is preserved; only style
is degraded. Direction of training will be: source (AI) --> target (human).

Input : data/01_filtered.jsonl   (only rows with qa_status == "approved" by
                                  default — A must sign off first; use --all
                                  to ignore QA during early bootstrapping)
Output: data/02_pairs.jsonl      one row per (target, persona, variant):
        {"id", "pair_id", "target_id", "domain", "persona",
         "human_target", "ai_source", ...}

Personas come from prompts/personas.json (B maintains). A target may be
degraded under several personas so the model sees varied AI styles per idea.

Usage:
    python aiify.py               # only QA-approved targets
    python aiify.py --all         # every filtered target (bootstrap mode)
    python aiify.py --limit 20    # cap for a quick pre-Day-1 test run
"""

import argparse
import json
import random
import sys

import config
import utils


def load_personas():
    try:
        data = json.loads(open(config.PERSONAS_FILE, encoding="utf-8").read())
    except FileNotFoundError:
        sys.exit(f"Missing {config.PERSONAS_FILE}")
    personas = data["personas"]
    if not personas:
        sys.exit("No personas defined.")
    return personas


def personas_for_domain(personas, domain):
    matches = [p for p in personas
               if domain in p.get("domains", []) or not p.get("domains")]
    return matches or personas


def weighted_sample(personas, k):
    """Pick up to k distinct personas by weight, without replacement."""
    pool = list(personas)
    weights = [p.get("weight", 1) for p in pool]
    chosen = []
    k = min(k, len(pool))
    for _ in range(k):
        pick = random.choices(pool, weights=weights, k=1)[0]
        idx = pool.index(pick)
        pool.pop(idx)
        weights.pop(idx)
        chosen.append(pick)
    return chosen


def build_prompt(persona_instruction, human_text):
    return (
        f"{persona_instruction}\n\n"
        "Return ONLY the rewritten passage as plain text — no preamble, no "
        "quotation marks, no explanation.\n\n"
        "PASSAGE:\n"
        f"{human_text}"
    )


def run(process_all=False, limit=None):
    random.seed(config.RANDOM_SEED)
    personas = load_personas()
    gemini = utils.Gemini()

    done_pairs = utils.existing_ids(config.PAIRS, key="pair_id")
    made = 0
    processed_targets = 0

    for row in utils.read_jsonl(config.FILTERED):
        if not process_all and row.get("qa_status") != "approved":
            continue
        if limit and processed_targets >= limit:
            break
        processed_targets += 1

        domain = row.get("domain", "professional")
        chosen = weighted_sample(personas_for_domain(personas, domain),
                                 config.VARIANTS_PER_TARGET)

        for persona in chosen:
            pair_id = f"{row['id']}__{persona['id']}"
            if pair_id in done_pairs:
                continue
            prompt = build_prompt(persona["instruction"], row["text"])
            try:
                ai_source = utils.normalize_ws(gemini.generate(prompt))
            except RuntimeError as e:
                utils.log_reject("aiify", {"pair_id": pair_id}, str(e))
                continue

            # guard: degradation must not collapse or explode length
            wc_h, wc_a = utils.word_count(row["text"]), utils.word_count(ai_source)
            if wc_a < 0.4 * wc_h or wc_a > 2.5 * wc_h:
                utils.log_reject("aiify",
                                 {"pair_id": pair_id, "wc_h": wc_h, "wc_a": wc_a},
                                 "length_ratio_out_of_range")
                continue

            utils.append_jsonl(config.PAIRS, {
                "id": pair_id,
                "pair_id": pair_id,
                "target_id": row["id"],
                "domain": domain,
                "license": row.get("license"),
                "source_corpus": row.get("source"),
                "persona": persona["id"],
                "human_target": row["text"],
                "ai_source": ai_source,
            })
            made += 1

    print(f"\n=== aiify.py: {made} pairs from {processed_targets} targets ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="process all filtered targets, ignoring QA status")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(process_all=args.all, limit=args.limit)
