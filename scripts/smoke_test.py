"""Offline end-to-end smoke test (cross-platform): no network, no API key.

    python scripts/smoke_test.py [--out-dir smoke_run]

Synthetic data -> real annotation/COCO-validation code -> training -> RAG audit
with the mock backend. Takes about 1-2 minutes on CPU.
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
    parser.add_argument("--out-dir", default="smoke_run")
    out = parser.parse_args().out_dir
    run(
        "scripts/make_synthetic_dataset.py",
        "--out-dir",
        f"{out}/data",
        "--count",
        "60",
        "--seed",
        "1",
    )
    run(
        "train.py",
        "--ann",
        f"{out}/data/annotations.json",
        "--image-dir",
        f"{out}/data/images",
        "--run-dir",
        f"{out}/runs",
        "--run-name",
        "armnet",
        "--epochs",
        "40",
        "--patience",
        "40",
        "--input-size",
        "128",
        "--base-width",
        "16",
        "--batch-size",
        "8",
    )
    run(
        "llm_auditor.py",
        "--coco",
        f"{out}/data/annotations.json",
        "--metrics",
        f"{out}/runs/armnet/metrics.jsonl",
        "--backend",
        "mock",
        "--embedder",
        "tfidf",
        "--out-dir",
        f"{out}/outputs",
        "--demo",
    )
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
