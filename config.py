"""
config.py — Shared configuration for the inverted-pair data pipeline.

Data flows through numbered JSONL stages in DATA_DIR:

  00_raw_human.jsonl      <- B's sourced human passages (one per line)
  01_filtered.jsonl       <- filter.py output (quality-screened targets)
  02_pairs.jsonl          <- aiify.py output (target + AI-flavored sources)
  03_judged.jsonl         <- judge.py output (meaning-preserved pairs only)
  04_stamped.jsonl        <- diagnostics.py output (pairs + style spec)
  native_pairs.jsonl      <- hand-written native gold pairs (founders)
  train.jsonl / eval.jsonl<- compile.py output (SFT-ready)

Every stage is resumable: rerunning skips ids already present in its output.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths ----
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PIPELINE_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_HUMAN = DATA_DIR / "00_raw_human.jsonl"
FILTERED = DATA_DIR / "01_filtered.jsonl"
PAIRS = DATA_DIR / "02_pairs.jsonl"
JUDGED = DATA_DIR / "03_judged.jsonl"
STAMPED = DATA_DIR / "04_stamped.jsonl"
NATIVE_PAIRS = DATA_DIR / "native_pairs.jsonl"
TRAIN_OUT = DATA_DIR / "train.jsonl"
EVAL_OUT = DATA_DIR / "eval.jsonl"
REJECTS_DIR = DATA_DIR / "rejects"  # every stage logs what it dropped + why
REJECTS_DIR.mkdir(parents=True, exist_ok=True)

BLACKLIST_FILE = ROOT / "blacklist.txt"      # B maintains (one phrase per line)
HEDGES_FILE = ROOT / "hedges.txt"            # hedging phrases
PERSONAS_FILE = ROOT / "prompts" / "personas.json"  # B maintains

# --------------------------------------------------------------- filter ----
MIN_WORDS = 40
MAX_WORDS = 600
MAX_GRAMMAR_ERRORS_PER_100W = 1.5   # human targets must be CLEAN writing

# Grammar/quality backend for filter.py: "languagetool" | "grammarly" | "none"
#
# ACCESS REALITY (verified July 2026): Grammarly has NO public grammar-check
# API. Their 2026 developer APIs (developer.grammarly.com) are enterprise/
# education-org surfaces behind OAuth — the relevant one here is the Writing
# Score API, which returns document-quality scores. You can only use it if
# your university's Grammarly for Education org admin issues API credentials.
# Default is LanguageTool: free, local, no auth. The Grammarly adapter below
# is wired so switching is one env var IF credentials ever materialize:
#     export GRAMMAR_BACKEND=grammarly GRAMMARLY_TOKEN=<oauth access token>
GRAMMAR_BACKEND = os.environ.get("GRAMMAR_BACKEND", "languagetool")
GRAMMARLY_TOKEN = os.environ.get("GRAMMARLY_TOKEN", "")
GRAMMARLY_API_BASE = "https://api.grammarly.com/ecosystem/api/v1"
MIN_GRAMMARLY_SCORE = 85            # min overall Writing Score to accept
GRAMMARLY_POLL_SECONDS = 2          # their scoring endpoints are async
GRAMMARLY_POLL_MAX = 15             # polls before giving up on one doc
MAX_NONASCII_RATIO = 0.05           # OCR junk / mojibake screen
MAX_REPEAT_3GRAM_RATIO = 0.10       # internal repetition screen
ALLOWED_LANG = "en"

# ---------------------------------------------------------------- aiify ----
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
VARIANTS_PER_TARGET = 2             # AI-ified sources generated per human target
REQUESTS_PER_MINUTE = 10            # stay under free-tier RPM; tune to your quota
MAX_RETRIES = 4

# ---------------------------------------------------------------- judge ----
JUDGE_TEMPERATURE = 0.0             # deterministic-ish judging

# ---------------------------------------------------------- diagnostics ----
KEYWORDS_PER_EXAMPLE = 5            # protected noun-chunks kept in the spec
SPACY_MODEL = "en_core_web_sm"

# -------------------------------------------------------------- compile ----
SYSTEM_PROMPT = (
    "You are a two-stage rewriting engine. First output a <SPEC> block: the "
    "topic, the technical keywords that must survive, the AI-style problems "
    "found, and the target style parameters. Then output a <REWRITE> block: "
    "the passage rewritten to match the spec exactly — same meaning, same "
    "technical vocabulary, none of the flagged problems, natural varied "
    "rhythm, no added wordiness."
)
NATIVE_UPWEIGHT = 3                 # native gold pairs repeated this many times
EVAL_FRACTION_NATIVE = 0.5          # half the native pairs frozen as eval set
RANDOM_SEED = 7
