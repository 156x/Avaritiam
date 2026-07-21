"""
utils.py — Shared helpers: JSONL IO, stable ids, resumability, Gemini client.
"""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import config


# ------------------------------------------------------------- JSONL IO ----
def read_jsonl(path: Path):
    """Yield dicts from a JSONL file; tolerate blank lines."""
    if not Path(path).exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[warn] {path}:{line_no} bad JSON skipped ({e})",
                      file=sys.stderr)


def append_jsonl(path: Path, record: dict):
    """Append one record; flush immediately so crashes lose nothing."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def existing_ids(path: Path, key: str = "id") -> set:
    """Ids already present in an output file — enables resumable stages."""
    return {r[key] for r in read_jsonl(path) if key in r}


def stable_id(text: str, prefix: str = "") -> str:
    """Deterministic short id from content, so reruns dedupe naturally."""
    h = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12]
    return f"{prefix}{h}"


def log_reject(stage: str, record: dict, reason: str):
    """Every dropped record is logged with a reason — A reviews these files."""
    out = config.REJECTS_DIR / f"{stage}_rejects.jsonl"
    append_jsonl(out, {**record, "reject_reason": reason, "reject_stage": stage})


def normalize_ws(text: str) -> str:
    """Collapse whitespace, strip zero-width chars, normalize quotes/dashes."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def load_phrase_list(path: Path) -> list:
    """One phrase per line; '#' comments and blanks ignored. Lowercased."""
    phrases = []
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            line = line.strip().lower()
            if line and not line.startswith("#"):
                phrases.append(line)
    return phrases


# --------------------------------------------------------- Gemini client ----
class Gemini:
    """
    Thin wrapper: throttled, retried, one method. Requires:
        pip install google-generativeai
        export GEMINI_API_KEY=...
    """

    def __init__(self, model: str = None, rpm: int = None):
        try:
            import google.generativeai as genai
        except ImportError:
            sys.exit("Missing dependency: pip install google-generativeai")
        api_key = os.environ.get(config.GEMINI_API_KEY_ENV)
        if not api_key:
            sys.exit(f"Set {config.GEMINI_API_KEY_ENV} in your environment.")
        genai.configure(api_key=api_key)
        self._genai = genai
        self.model_name = model or config.GEMINI_MODEL
        self.min_interval = 60.0 / (rpm or config.REQUESTS_PER_MINUTE)
        self._last_call = 0.0

    def _throttle(self):
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def generate(self, prompt: str, temperature: float = 0.9,
                 max_output_tokens: int = 1024) -> str:
        model = self._genai.GenerativeModel(self.model_name)
        gen_cfg = {"temperature": temperature,
                   "max_output_tokens": max_output_tokens}
        last_err = None
        for attempt in range(config.MAX_RETRIES):
            self._throttle()
            try:
                resp = model.generate_content(prompt,
                                              generation_config=gen_cfg)
                text = (resp.text or "").strip()
                if text:
                    return text
                last_err = RuntimeError("empty response")
            except Exception as e:  # rate limits, 5xx, safety blocks
                last_err = e
            backoff = 2 ** attempt * 5
            print(f"[warn] Gemini attempt {attempt + 1} failed "
                  f"({last_err}); sleeping {backoff}s", file=sys.stderr)
            time.sleep(backoff)
        raise RuntimeError(f"Gemini failed after {config.MAX_RETRIES} "
                           f"attempts: {last_err}")


def extract_json(text: str):
    """
    Pull the first JSON object out of a model response that may be wrapped
    in ``` fences or prose. Returns dict or None.
    """
    text = re.sub(r"```(?:json)?", "", text).strip("` \n")
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
