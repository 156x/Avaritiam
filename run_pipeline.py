"""
run_pipeline.py — run the data stages end to end and print gate stats.

    python run_pipeline.py                 # full run (needs GEMINI_API_KEY)
    python run_pipeline.py --bootstrap      # aiify --all (skip QA gate)
    python run_pipeline.py --from judge      # resume from a given stage
    python run_pipeline.py --limit 20        # cap targets (quick test)

Stages: filter -> aiify -> judge -> diagnostics -> compile
Each stage is resumable, so re-running is safe.
"""

import argparse
import subprocess
import sys

STAGES = ["filter", "aiify", "judge", "diagnostics", "compile"]


def sh(cmd):
    print(f"\n$ {' '.join(cmd)}")
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"[stop] {cmd[0]} exited {r.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default="filter")
    ap.add_argument("--bootstrap", action="store_true",
                    help="aiify processes all filtered targets (ignores QA)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    start = STAGES.index(args.start)
    for stage in STAGES[start:]:
        cmd = [f"{stage}.py"]
        if stage == "aiify":
            if args.bootstrap:
                cmd.append("--all")
            if args.limit:
                cmd += ["--limit", str(args.limit)]
        sh(cmd)

    print("\n[done] pipeline complete. Next: train_kaggle.py on data/train.jsonl")


if __name__ == "__main__":
    main()
