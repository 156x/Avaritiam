"""
filter.py — Stage 1: automated quality screen for human TARGET passages.

Input : data/00_raw_human.jsonl   {"text": ..., "source": ..., "license": ...,
                                   "domain": ..., "url": ...(optional)}
Output: data/01_filtered.jsonl    (adds id + filter_scores)
        data/rejects/filter_rejects.jsonl  (adds reject_reason)

Checks, in order (cheap -> expensive):
  1. word count window
  2. non-ASCII / mojibake density (OCR junk screen)
  3. formatting junk (HTML tags, markdown artifacts, list-dump shape)
  4. internal repetition (repeated 3-grams)
  5. exact + near duplicate against everything already accepted
  6. language check                (optional dep: langdetect)
  7. grammar-error density         (optional dep: language_tool_python)
  8. sentence-length variance floor — metronomic text is rejected even if
     clean, because the model cannot learn rhythm it never sees.

Automated filters catch BROKEN text. Clean-but-mediocre text still gets
through — that is Cofounder A's manual QA gate, by design.

Usage:
    python filter.py                # process 00_raw_human.jsonl
    python filter.py --stats        # print pass/reject breakdown and exit
"""

import argparse
import re
import statistics
import time
import sys
from collections import Counter

import config
import utils

# ------------------------------------------------------ optional imports ----
try:
    from langdetect import detect as _detect_lang
except ImportError:
    _detect_lang = None
    print("[info] langdetect not installed — language check skipped "
          "(pip install langdetect)", file=sys.stderr)

_lang_tool = None


def _get_lang_tool():
    """Lazy-load LanguageTool (slow to start, needs Java)."""
    global _lang_tool
    if _lang_tool is None:
        try:
            import language_tool_python
            _lang_tool = language_tool_python.LanguageTool("en-US")
        except Exception as e:
            _lang_tool = False
            print(f"[info] LanguageTool unavailable ({e}) — grammar check "
                  "skipped (pip install language_tool_python; needs Java)",
                  file=sys.stderr)
    return _lang_tool or None


# ------------------------------------------------------------ the checks ----
HTML_TAG = re.compile(r"<[^>]+>")
MD_ARTIFACT = re.compile(r"(\*\*|__|^#{1,6}\s|^\s*[-*]\s|\|.*\|)", re.M)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def check_length(text):
    wc = utils.word_count(text)
    if wc < config.MIN_WORDS:
        return f"too_short({wc}w)"
    if wc > config.MAX_WORDS:
        return f"too_long({wc}w)"
    return None


def check_encoding(text):
    if not text:
        return "empty"
    bad = sum(1 for c in text if ord(c) > 127 and c not in "’‘“”—–…áéíóúñü")
    ratio = bad / len(text)
    if ratio > config.MAX_NONASCII_RATIO:
        return f"mojibake({ratio:.2f})"
    return None


def check_formatting(text):
    if HTML_TAG.search(text):
        return "html_tags"
    md_hits = len(MD_ARTIFACT.findall(text))
    if md_hits >= 3:
        return f"markdown_artifacts({md_hits})"
    lines = [l for l in text.splitlines() if l.strip()]
    if lines:
        shorties = sum(1 for l in lines if utils.word_count(l) <= 6)
        if len(lines) >= 5 and shorties / len(lines) > 0.6:
            return "list_dump_shape"
    return None


def check_repetition(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 20:
        return None
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    ratio = repeated / max(len(grams), 1)
    if ratio > config.MAX_REPEAT_3GRAM_RATIO:
        return f"repetitive({ratio:.2f})"
    return None


def _shingles(text, n=8):
    words = re.findall(r"[a-z']+", text.lower())
    return {tuple(words[i:i + n]) for i in range(max(len(words) - n + 1, 0))}


class DupIndex:
    """Exact hash + shingle-overlap near-duplicate detection."""

    def __init__(self):
        self.hashes = set()
        self.shingle_sets = []          # fine for a few thousand docs

    def check(self, text):
        h = utils.stable_id(text)
        if h in self.hashes:
            return "exact_duplicate"
        sh = _shingles(text)
        if sh:
            for other in self.shingle_sets:
                inter = len(sh & other)
                if inter / max(min(len(sh), len(other)), 1) > 0.5:
                    return "near_duplicate"
        self.hashes.add(h)
        self.shingle_sets.append(sh)
        return None


def check_language(text):
    if _detect_lang is None:
        return None
    try:
        lang = _detect_lang(text[:1000])
    except Exception:
        return "lang_detect_error"
    if lang != config.ALLOWED_LANG:
        return f"lang({lang})"
    return None


def _check_grammar_languagetool(text):
    tool = _get_lang_tool()
    if tool is None:
        return None, None
    try:
        matches = tool.check(text)
    except Exception as e:
        print(f"[warn] grammar check error: {e}", file=sys.stderr)
        return None, None
    # spelling of proper nouns etc. is noisy; count grammar/style rule hits
    errs = [m for m in matches if m.ruleIssueType in ("grammar", "misspelling")]
    per_100 = len(errs) / max(utils.word_count(text), 1) * 100
    if per_100 > config.MAX_GRAMMAR_ERRORS_PER_100W:
        return f"grammar_density({per_100:.1f}/100w)", per_100
    return None, per_100


_grammarly_dead = False  # circuit breaker: stop hammering the API after auth failure


def _check_grammar_grammarly(text):
    """
    Quality gate via Grammarly's enterprise Writing Score API.

    Requires an OAuth access token from a Grammarly Enterprise/Education org
    (env GRAMMARLY_TOKEN). Grammarly's ecosystem endpoints are asynchronous:
    submit the document, then poll a score_request_id until COMPLETED — the
    same submit/poll shape their documented AI Detection API uses.

    NOTE: endpoint path and response fields below follow that documented
    pattern but MUST be verified against developer.grammarly.com's Writing
    Score docs once you actually hold a token — we could not exercise this
    without enterprise credentials. Any failure degrades gracefully to
    "check skipped" rather than rejecting the passage.
    """
    global _grammarly_dead
    if _grammarly_dead:
        return None, None
    if not config.GRAMMARLY_TOKEN:
        print("[info] GRAMMAR_BACKEND=grammarly but GRAMMARLY_TOKEN unset — "
              "grammar check skipped", file=sys.stderr)
        _grammarly_dead = True
        return None, None
    try:
        import requests
    except ImportError:
        sys.exit("pip install requests")

    headers = {"Authorization": f"Bearer {config.GRAMMARLY_TOKEN}",
               "Accept": "application/json"}
    base = f"{config.GRAMMARLY_API_BASE}/writing-score"
    try:
        sub = requests.post(base, headers=headers, json={"text": text},
                            timeout=30)
        if sub.status_code in (401, 403):
            print(f"[warn] Grammarly auth rejected ({sub.status_code}) — "
                  "disabling backend for this run; falling back to no "
                  "grammar check. Use GRAMMAR_BACKEND=languagetool instead.",
                  file=sys.stderr)
            _grammarly_dead = True
            return None, None
        sub.raise_for_status()
        req_id = sub.json().get("score_request_id") or sub.json().get("id")
        score = None
        for _ in range(config.GRAMMARLY_POLL_MAX):
            time.sleep(config.GRAMMARLY_POLL_SECONDS)
            got = requests.get(f"{base}/{req_id}", headers=headers, timeout=30)
            got.raise_for_status()
            body = got.json()
            if body.get("status") == "COMPLETED":
                score = (body.get("score") or {}).get("overall") \
                    or body.get("overall_score")
                break
        if score is None:
            print("[warn] Grammarly score timed out — check skipped",
                  file=sys.stderr)
            return None, None
        if score < config.MIN_GRAMMARLY_SCORE:
            return f"grammarly_score({score})", score
        return None, score
    except Exception as e:
        print(f"[warn] Grammarly backend error ({e}) — check skipped",
              file=sys.stderr)
        return None, None


def check_grammar(text):
    """Dispatch on config.GRAMMAR_BACKEND; every backend degrades gracefully."""
    if config.GRAMMAR_BACKEND == "grammarly":
        return _check_grammar_grammarly(text)
    if config.GRAMMAR_BACKEND == "languagetool":
        return _check_grammar_languagetool(text)
    return None, None


def check_rhythm(text):
    sents = [s for s in SENT_SPLIT.split(text) if utils.word_count(s) > 0]
    if len(sents) < 3:
        return None, None
    lengths = [utils.word_count(s) for s in sents]
    stdev = statistics.pstdev(lengths)
    # metronome screen: many sentences, nearly identical lengths
    if len(sents) >= 5 and stdev < 2.0:
        return f"metronomic(stdev={stdev:.1f})", stdev
    return None, stdev


# ---------------------------------------------------------------- driver ----
def run():
    done = utils.existing_ids(config.FILTERED)
    dup = DupIndex()
    # rebuild dup index from already-accepted docs so resume stays correct
    for r in utils.read_jsonl(config.FILTERED):
        dup.check(r["text"])

    stats = Counter()
    for raw in utils.read_jsonl(config.RAW_HUMAN):
        text = utils.normalize_ws(raw.get("text", ""))
        rid = utils.stable_id(text, "h_")
        if rid in done:
            stats["already_done"] += 1
            continue
        record = {**raw, "id": rid, "text": text}

        reason = (check_length(text) or check_encoding(text)
                  or check_formatting(text) or check_repetition(text)
                  or dup.check(text) or check_language(text))
        grammar_reason, grammar_score = (None, None)
        rhythm_reason, rhythm_stdev = (None, None)
        if reason is None:
            grammar_reason, grammar_score = check_grammar(text)
            reason = grammar_reason
        if reason is None:
            rhythm_reason, rhythm_stdev = check_rhythm(text)
            reason = rhythm_reason

        if reason:
            stats[f"reject:{reason.split('(')[0]}"] += 1
            utils.log_reject("filter", record, reason)
            continue

        record["filter_scores"] = {
            "words": utils.word_count(text),
            "grammar_per_100w": grammar_score,
            "sent_len_stdev": rhythm_stdev,
        }
        record["qa_status"] = "pending"   # A flips to approved/rejected
        utils.append_jsonl(config.FILTERED, record)
        stats["accepted"] += 1

    print("\n=== filter.py summary ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:32s} {v}")
    total = sum(v for k, v in stats.items() if k != "already_done")
    if total:
        print(f"  pass rate: {stats['accepted'] / total:.0%}")


def print_stats():
    accepted = sum(1 for _ in utils.read_jsonl(config.FILTERED))
    rejects = Counter(
        r.get("reject_reason", "?").split("(")[0]
        for r in utils.read_jsonl(config.REJECTS_DIR / "filter_rejects.jsonl"))
    print(f"accepted: {accepted}")
    for k, v in rejects.most_common():
        print(f"  reject:{k:28s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    print_stats() if args.stats else run()
