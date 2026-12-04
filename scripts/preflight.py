"""Check that this machine is ready to run the pipeline.

Run this first. It verifies Python, pinned packages, the Playwright browser,
network access to the services each phase needs, API keys and disk space, and
can pre-download the Hugging Face models so the first real run does not stall.

    python scripts/preflight.py                  # check only
    python scripts/preflight.py --download-models
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "IDEA-Research/grounding-dino-tiny",
    "facebook/sam-vit-base",
    "sentence-transformers/all-MiniLM-L6-v2",
)
# import name -> (pip distribution name, required?)
PACKAGES = {
    "numpy": ("numpy", True),
    "cv2": ("opencv-python-headless", True),
    "torch": ("torch", True),
    "torchvision": ("torchvision", True),
    "transformers": ("transformers", True),
    "playwright": ("playwright", True),
    "tensorboard": ("tensorboard", True),
    "sentence_transformers": ("sentence-transformers", False),
    "sklearn": ("scikit-learn", True),
    "anthropic": ("anthropic", False),
    "openai": ("openai", False),
    "wandb": ("wandb", False),
}
RESULTS: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    print(f"[{status:^4}] {name}" + (f" - {detail}" if detail else ""))


def pinned_versions() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)", line.strip())
        if match:
            pins[match.group(1).lower().replace("_", "-")] = match.group(2)
    return pins


def check_python() -> None:
    ver = sys.version_info
    ok = ver >= (3, 12)
    detail = f"{ver.major}.{ver.minor}.{ver.micro} (pinned numpy/scipy need 3.12+)"
    record("PASS" if ok else "FAIL", "Python >= 3.12", detail)


def check_packages() -> None:
    pins = pinned_versions()
    for module, (dist, required) in PACKAGES.items():
        try:
            importlib.import_module(module)
            installed = metadata.version(dist)
        except Exception as exc:  # noqa: BLE001
            record(
                "FAIL" if required else "WARN",
                f"package {dist}",
                f"not importable ({type(exc).__name__}); "
                "run: pip install -r requirements.txt",
            )
            continue
        want = pins.get(dist.lower())
        if want and want != installed:
            record("WARN", f"package {dist}", f"installed {installed}, pinned {want}")
        else:
            record("PASS", f"package {dist}", installed)


def check_playwright() -> None:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            version = browser.version
            browser.close()
        record("PASS", "Playwright Chromium", version)
    except Exception as exc:  # noqa: BLE001
        record(
            "FAIL",
            "Playwright Chromium",
            f"{str(exc).splitlines()[0][:90]} -> run: playwright install chromium"
            " (Linux: playwright install --with-deps chromium)",
        )


def check_device() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            record("PASS", "Compute device", f"CUDA: {torch.cuda.get_device_name(0)}")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            record("PASS", "Compute device", "Apple MPS (train.py: --device mps)")
        else:
            record("WARN", "Compute device", "CPU only - works, but annotation is slow")
    except Exception as exc:  # noqa: BLE001
        record("WARN", "Compute device", str(exc))


def reachable(url: str) -> bool:
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": "preflight/1.0"}
    )
    try:
        urllib.request.urlopen(request, timeout=8)
        return True
    except urllib.error.HTTPError:
        return True  # server answered
    except Exception:  # noqa: BLE001
        return False


def check_network() -> None:
    sites = {
        "Wikimedia Commons (Phase 1 scraping)": "https://commons.wikimedia.org",
        "Hugging Face Hub (model download)": "https://huggingface.co",
        "Anthropic API (Phase 3)": "https://api.anthropic.com",
        "OpenAI API (Phase 3, optional)": "https://api.openai.com",
    }
    for label, url in sites.items():
        ok = reachable(url)
        optional = "optional" in label
        record(
            "PASS" if ok else ("WARN" if optional else "FAIL"),
            label,
            "reachable" if ok else "UNREACHABLE (proxy/firewall/offline?)",
        )


def check_keys() -> None:
    have = [k for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY") if os.environ.get(k)]
    if have:
        record("PASS", "LLM API key", ", ".join(have) + " set")
    else:
        record(
            "WARN",
            "LLM API key",
            "none set - use --backend mock, or export ANTHROPIC_API_KEY",
        )


def check_disk() -> None:
    free = shutil.disk_usage(ROOT).free / 1e9
    record(
        "PASS" if free >= 8 else "WARN",
        "Free disk space",
        f"{free:.1f} GB (>= 8 GB recommended: models + images + runs)",
    )


def download_models() -> None:
    from huggingface_hub import snapshot_download

    for repo in MODELS:
        try:
            snapshot_download(repo)
            record("PASS", f"model {repo}", "cached")
        except Exception as exc:  # noqa: BLE001
            record("FAIL", f"model {repo}", f"{type(exc).__name__}: {str(exc)[:80]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="pre-download the Hugging Face models (~1.5 GB)",
    )
    args = parser.parse_args()
    check_python()
    check_packages()
    check_playwright()
    check_device()
    check_network()
    check_keys()
    check_disk()
    if args.download_models:
        download_models()
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    warns = [r for r in RESULTS if r[0] == "WARN"]
    print(
        f"\n{len(RESULTS) - len(fails) - len(warns)} passed, "
        f"{len(warns)} warnings, {len(fails)} failures"
    )
    if fails:
        print("Fix the FAIL items above, then re-run this script.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
