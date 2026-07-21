"""
diagnostics.py — Stage 4: compute the style SPEC for each pair.

For every kept pair this measures the human TARGET's style and extracts its
protected content, producing the <SPEC> block the model learns to emit before
rewriting. Two roles:

  * TARGET spec  -> conditions the rewrite (register, rhythm, contractions).
    Putting the target's measured style into the input turns the one-to-many
    rewrite task into one-to-one, which is what prevents mode-collapse to the
    bland mean.
  * SOURCE diagnosis -> the AI problems detected in the ai_source (cliches,
    hedging) that the rewrite must remove. Also drives the diff UI.

Also carries protected keywords (noun-chunks shared by both sides) so compile
and eval can verify terminology survival.

Input : data/03_judged.jsonl
Output: data/04_stamped.jsonl   (adds "spec": {...})

Usage:
    python diagnostics.py
    python -m spacy download en_core_web_sm   # one-time model download
"""

import argparse
import re
import statistics
import sys

import config
import utils

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
CONTRACTION = re.compile(r"\b\w+'(s|re|ve|ll|d|t|m)\b", re.I)
PASSIVE_HINT = re.compile(
    r"\b(is|are|was|were|be|been|being)\b\s+\w+(ed|en)\b", re.I)

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load(config.SPACY_MODEL)
        except Exception as e:
            print(f"[warn] spaCy unavailable ({e}); keyword extraction falls "
                  "back to a heuristic. `python -m spacy download "
                  f"{config.SPACY_MODEL}` to enable.", file=sys.stderr)
            _nlp = False
    return _nlp or None


# ------------------------------------------------------------- measures ----
def sentence_lengths(text):
    sents = [s for s in SENT_SPLIT.split(text) if utils.word_count(s) > 0]
    return [utils.word_count(s) for s in sents]


def register_metrics(text):
    lens = sentence_lengths(text)
    wc = max(utils.word_count(text), 1)
    return {
        "sent_len_mean": round(statistics.mean(lens), 1) if lens else 0,
        "sent_len_stdev": round(statistics.pstdev(lens), 1) if len(lens) > 1
        else 0,
        "contractions_per_100w": round(
            len(CONTRACTION.findall(text)) / wc * 100, 2),
        "passive_hints_per_100w": round(
            len(PASSIVE_HINT.findall(text)) / wc * 100, 2),
    }


def count_phrases(text, phrases):
    """Word-boundary matching: 'tends to' must NOT match inside 'intends to'."""
    low = text.lower()
    hits = []
    for p in phrases:
        if re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", low):
            hits.append(p)
    return hits


def extract_keywords(text, k):
    """Protected noun-chunks / named entities the rewrite must keep."""
    nlp = get_nlp()
    if nlp is None:
        # heuristic fallback: capitalized multiword spans + long nouns
        caps = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text)
        longs = [w for w in re.findall(r"\b[a-z]{7,}\b", text.lower())]
        seen, out = set(), []
        for w in caps + longs:
            wl = w.lower()
            if wl not in seen:
                seen.add(wl)
                out.append(w)
        return out[:k]
    doc = nlp(text)
    cand = []
    for ent in doc.ents:
        cand.append(ent.text)
    for chunk in doc.noun_chunks:
        # keep multiword or clearly technical single nouns
        t = chunk.text.strip()
        if len(t.split()) >= 2 or (len(t) >= 7 and chunk.root.pos_ == "NOUN"):
            cand.append(t)
    seen, out = set(), []
    for c in cand:
        cl = c.lower()
        if cl not in seen and len(cl) > 2:
            seen.add(cl)
            out.append(c)
    return out[:k]


# ---------------------------------------------------------------- driver ----
def run():
    blacklist = utils.load_phrase_list(config.BLACKLIST_FILE)
    hedges = utils.load_phrase_list(config.HEDGES_FILE)
    done = utils.existing_ids(config.STAMPED, key="pair_id")

    stamped = 0
    for pair in utils.read_jsonl(config.JUDGED):
        if pair["pair_id"] in done:
            continue
        target, source = pair["human_target"], pair["ai_source"]

        spec = {
            "topic": pair.get("domain", "general"),
            "keywords_to_keep": extract_keywords(
                target, config.KEYWORDS_PER_EXAMPLE),
            # problems detected in the AI source -> what the rewrite removes
            "ai_cliches_found": count_phrases(source, blacklist),
            "hedging_found": count_phrases(source, hedges),
            # measured style of the human target -> what the rewrite matches
            "target_style": register_metrics(target),
            "source_style": register_metrics(source),
        }
        utils.append_jsonl(config.STAMPED, {**pair, "spec": spec})
        stamped += 1

    print(f"\n=== diagnostics.py: stamped {stamped} pairs ===")


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()
