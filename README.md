# Style Engine — Data Pipeline

Inverted-pair data pipeline for the AI-draft de-genericizer. Turns clean human
prose into training pairs by degrading it into AI-flavored text, then trains a
model to reverse the degradation. Direction of learning: **AI source → human
target.**

```
00_raw_human ──filter──▶ 01_filtered ──[A's QA]──▶ aiify ──▶ 02_pairs
   (B sources)          (auto quality screen)    (AI-ify)
        │                                                        │
        └──────────────────── judge ◀───────────────────────────┘
                          (meaning gate)
                                │
                        03_judged ──diagnostics──▶ 04_stamped ──compile──▶ train.jsonl
                                     (style spec)                 (+ native)  eval.jsonl
```

## Who owns what

- **You (Tech Lead):** all scripts, training, eval, serving.
- **Cofounder A (Quality):** flips `qa_status` on `01_filtered.jsonl` from
  `pending` to `approved`/`rejected`; samples `03_judged` and the reject logs;
  runs the blind human panel; hand-writes + 100%-QAs native pairs.
- **Cofounder B (Sourcing/Growth):** produces `00_raw_human.jsonl`; maintains
  `blacklist.txt`, `hedges.txt`, and `prompts/personas.json`.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm        # better keyword extraction
export GEMINI_API_KEY=...                        # free tier is fine
```

All optional deps (spaCy, langdetect, language_tool_python) degrade to
heuristic fallbacks if absent, so the pipeline runs without them — just less
precisely.

## Run it

```bash
# full run, respecting A's QA approvals on filtered targets
python run_pipeline.py

# bootstrap mode (skip QA gate) for the pre-Day-1 test on a few passages
python run_pipeline.py --bootstrap --limit 20

# or stage by stage
python filter.py            # then A approves rows in 01_filtered.jsonl
python aiify.py             # --all to ignore QA; --limit N to cap
python judge.py             # --threshold 4
python diagnostics.py
python compile.py           # writes train.jsonl + eval.jsonl
```

Every stage is **resumable** — rerun after a crash or after adding data and it
skips work already done. Every dropped record is logged with a reason under
`data/rejects/` for A to review.

## Input formats

`data/00_raw_human.jsonl` (B produces):
```json
{"text": "...", "source": "gutenberg", "license": "PD", "domain": "creative", "url": "..."}
```
`domain` ∈ academic | professional | seo | creative. `license` gates commercial
use — keep it accurate.

`data/native_pairs.jsonl` (founders hand-write — real AI draft → your rewrite):
```json
{"ai_source": "...", "human_target": "...", "domain": "professional",
 "keywords_to_keep": ["...", "..."]}
```

## Train + evaluate

```bash
# on Kaggle (T4x2/P100). Qwen is ungated -> no waiting on Meta's license.
BASE_MODEL=unsloth/Qwen2.5-7B-Instruct-bnb-4bit \
HF_REPO=yourorg/style-engine-lora \
python train_kaggle.py

# score a checkpoint at PRODUCTION sampling settings (never temp 0)
python eval_harness.py --backend openai_compat \
  --base-url http://localhost:8000/v1 --model style-lora --temp 0.85 --min-p 0.07

# no GPU yet? exercise the eval loop with few-shot Gemini:
python eval_harness.py --backend gemini --limit 10
```

## Tuning knobs (config.py)

Quality thresholds (`MAX_GRAMMAR_ERRORS_PER_100W`, rhythm floor), personas per
target (`VARIANTS_PER_TARGET`), native up-weighting (`NATIVE_UPWEIGHT`), eval
split (`EVAL_FRACTION_NATIVE`), and the system prompt all live in `config.py`.

## Notes

- `eval.jsonl` is drawn **only** from native pairs and is frozen — the model
  never trains on it, so scores mean something.
- The judge compares the model's rewrite to the **AI source** (not the gold
  human target), so valid alternative rewrites aren't penalized for wording.
- Keep detector tools out of this pipeline entirely. Quality is the target.

## Grammar backend & the Grammarly question

`filter.py` screens human targets for grammatical cleanliness via a pluggable
backend (`GRAMMAR_BACKEND` env var): `languagetool` (default, free, local),
`grammarly` (requires a Grammarly **Enterprise/Education OAuth token** — there
is no public Grammarly grammar API; the Writing Score adapter is included in
case your university's org grants credentials), or `none`. Every backend
degrades to "check skipped" rather than rejecting text on API failure.

`judge.py` (the meaning-preservation gate) is deliberately **not** a grammar
checker: it compares two texts for semantic equivalence, which only an LLM
judge can do. Grammar quality is a property of one text and lives in filter.py.
