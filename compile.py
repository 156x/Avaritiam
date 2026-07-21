"""
compile.py — Stage 5: build the SFT-ready train/eval files.

Combines two sources:
  1. data/04_stamped.jsonl   inverted pairs at scale (bulk of training)
  2. data/native_pairs.jsonl hand-written native pairs (real AI draft ->
     founder rewrite). These match what users actually paste, so they are:
        * up-weighted in training (repeated NATIVE_UPWEIGHT times), and
        * the ONLY source of eval examples (frozen, never trained on).

Each output row is a chat triplet:
  system  -> fixed engine instruction (config.SYSTEM_PROMPT)
  user    -> the AI source text (what the user would paste)
  assistant -> <SPEC>...</SPEC>\n<REWRITE>...</REWRITE>

The assistant target teaches the model to first commit to a spec (topic,
protected keywords, problems to remove, target style) and then rewrite in
accordance with it.

native_pairs.jsonl schema (founders produce this by hand):
  {"ai_source": "...", "human_target": "...", "domain": "...",
   "keywords_to_keep": ["...", ...]   # optional; diagnostics fills gaps }

Input : data/04_stamped.jsonl, data/native_pairs.jsonl
Output: data/train.jsonl, data/eval.jsonl

Usage:
    python compile.py
    python compile.py --stats
"""

import argparse
import json
import random

import config
import utils
import diagnostics


def format_spec_block(spec):
    kw = ", ".join(spec.get("keywords_to_keep", [])) or "none"
    cliches = ", ".join(spec.get("ai_cliches_found", [])) or "none"
    hedges = ", ".join(spec.get("hedging_found", [])) or "none"
    ts = spec.get("target_style", {})
    style = (f"sentence-length mean {ts.get('sent_len_mean', '?')} "
             f"stdev {ts.get('sent_len_stdev', '?')}, "
             f"contractions/100w {ts.get('contractions_per_100w', '?')}")
    return (
        "<SPEC>\n"
        f"Topic: {spec.get('topic', 'general')}\n"
        f"Keywords-To-Keep: {kw}\n"
        f"AI-Cliches-To-Remove: {cliches}\n"
        f"Hedging-To-Remove: {hedges}\n"
        f"Target-Style: {style}\n"
        "</SPEC>"
    )


def make_triplet(ai_source, human_target, spec):
    assistant = (f"{format_spec_block(spec)}\n\n"
                 f"<REWRITE>\n{human_target}\n</REWRITE>")
    return {"messages": [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": ai_source},
        {"role": "assistant", "content": assistant},
    ]}


def spec_for_native(row):
    """Native pairs may lack a spec; compute one on the fly."""
    target = row["human_target"]
    source = row["ai_source"]
    blacklist = utils.load_phrase_list(config.BLACKLIST_FILE)
    hedges = utils.load_phrase_list(config.HEDGES_FILE)
    return {
        "topic": row.get("domain", "general"),
        "keywords_to_keep": row.get("keywords_to_keep")
        or diagnostics.extract_keywords(target, config.KEYWORDS_PER_EXAMPLE),
        "ai_cliches_found": diagnostics.count_phrases(source, blacklist),
        "hedging_found": diagnostics.count_phrases(source, hedges),
        "target_style": diagnostics.register_metrics(target),
        "source_style": diagnostics.register_metrics(source),
    }


def run():
    random.seed(config.RANDOM_SEED)

    # ---- inverted pairs (train only) ------------------------------------
    inverted = list(utils.read_jsonl(config.STAMPED))

    # ---- native pairs: split into eval (frozen) + train (up-weighted) ---
    native = list(utils.read_jsonl(config.NATIVE_PAIRS))
    random.shuffle(native)
    n_eval = int(len(native) * config.EVAL_FRACTION_NATIVE)
    native_eval, native_train = native[:n_eval], native[n_eval:]

    # ---- write eval.jsonl ----------------------------------------------
    n_written = 0
    open(config.EVAL_OUT, "w").close()
    for row in native_eval:
        spec = spec_for_native(row)
        rec = make_triplet(row["ai_source"], row["human_target"], spec)
        # keep raw fields alongside for the eval harness (keyword recall etc.)
        rec["_meta"] = {"keywords_to_keep": spec["keywords_to_keep"],
                        "domain": row.get("domain", "general"),
                        "kind": "native"}
        utils.append_jsonl(config.EVAL_OUT, rec)
        n_written += 1

    # ---- write train.jsonl ---------------------------------------------
    open(config.TRAIN_OUT, "w").close()
    n_train = 0
    for pair in inverted:
        rec = make_triplet(pair["ai_source"], pair["human_target"],
                           pair["spec"])
        rec["_meta"] = {"kind": "inverted", "persona": pair.get("persona"),
                        "domain": pair.get("domain")}
        utils.append_jsonl(config.TRAIN_OUT, rec)
        n_train += 1
    for row in native_train:
        spec = spec_for_native(row)
        rec = make_triplet(row["ai_source"], row["human_target"], spec)
        rec["_meta"] = {"kind": "native", "domain": row.get("domain")}
        for _ in range(config.NATIVE_UPWEIGHT):        # up-weight natives
            utils.append_jsonl(config.TRAIN_OUT, rec)
            n_train += 1

    print(f"\n=== compile.py ===")
    print(f"  inverted pairs           : {len(inverted)}")
    print(f"  native pairs (total)     : {len(native)}")
    print(f"  -> eval examples (frozen): {n_written}")
    print(f"  -> train examples        : {n_train} "
          f"(natives up-weighted {config.NATIVE_UPWEIGHT}x)")
    print(f"  wrote {config.TRAIN_OUT.name} and {config.EVAL_OUT.name}")


def print_stats():
    tr = sum(1 for _ in utils.read_jsonl(config.TRAIN_OUT))
    ev = sum(1 for _ in utils.read_jsonl(config.EVAL_OUT))
    print(f"train examples: {tr}\neval examples: {ev}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    print_stats() if args.stats else run()
