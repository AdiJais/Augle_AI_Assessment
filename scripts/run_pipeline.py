"""Run all three phases on the real (scraped) dataset, one command.

    python scripts/run_pipeline.py --backend anthropic

Each stage is a normal CLI of this repo; this wrapper only chains them with the
current interpreter and stops at the first failure.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> None:
    print("\n$ " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-name", default="armnet")
    parser.add_argument("--target", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--backend", default="anthropic", choices=["anthropic", "openai", "mock"]
    )
    parser.add_argument(
        "--tracker", default="tensorboard", choices=["tensorboard", "wandb", "none"]
    )
    parser.add_argument("--skip-scrape", action="store_true")
    parser.add_argument("--skip-annotate", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    data = args.data_dir
    if not args.skip_scrape:
        run(
            "collect_and_annotate.py",
            "scrape",
            "--out-dir",
            data,
            "--target",
            str(args.target),
        )
    if not args.skip_annotate:
        run("collect_and_annotate.py", "annotate", "--out-dir", data)
    if not args.skip_train:
        run(
            "train.py",
            "--ann",
            f"{data}/annotations.json",
            "--image-dir",
            f"{data}/images",
            "--run-dir",
            args.runs_dir,
            "--run-name",
            args.run_name,
            "--epochs",
            str(args.epochs),
            "--tracker",
            args.tracker,
        )
    run(
        "llm_auditor.py",
        "--coco",
        f"{data}/annotations.json",
        "--metrics",
        f"{args.runs_dir}/{args.run_name}/metrics.jsonl",
        "--backend",
        args.backend,
        "--demo",
    )
    print(
        f"\nDone. See {data}/annotation_report.json, "
        f"{args.runs_dir}/{args.run_name}/summary.json, outputs/auditor_demo.md"
    )


if __name__ == "__main__":
    main()
