from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(script: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(ROOT / "scripts" / script), *extra_args]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full CareerMatch offline pipeline.")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--num-students", type=int, default=None)
    args = parser.parse_args()
    prepare_args: list[str] = []
    if args.sample_size is not None:
        prepare_args += ["--sample-size", str(args.sample_size)]
    if args.num_students is not None:
        prepare_args += ["--num-students", str(args.num_students)]
    run("prepare_data.py", prepare_args)
    run("train_retriever.py", [])
    run("train_ranker.py", [])
    run("evaluate.py", [])
    run("recommend_sample.py", ["--top-k", "5"])


if __name__ == "__main__":
    main()
