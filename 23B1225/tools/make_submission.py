#!/usr/bin/env python3
"""Freeze the current recipe into a submission folder.

    python tools/make_submission.py --roll 23B0001 --week 1 --track 1 \
        --target 40 --submission 1 --config configs/w4g128_e8.json

Vendors recipe/ as _recipe/ inside the submission dir so the folder is
self-contained, stamps the git SHA, and copies the harness entry points.
Run this only when you are ready to freeze; never edit a frozen folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roll", required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--track", type=int, required=True, choices=[1, 2])
    ap.add_argument("--target", type=int, required=True, choices=[10, 20, 40])
    ap.add_argument("--submission", type=int, default=1)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=None)
    args = ap.parse_args()

    dest = (ROOT / args.roll / f"Week{args.week:02d}"
            / f"Track{args.track}_{args.target}"
            / f"Submission{args.submission:02d}")
    if dest.exists():
        raise SystemExit(f"{dest} already exists; frozen submissions are never edited")
    dest.mkdir(parents=True)

    shutil.copytree(ROOT / "recipe", dest / "_recipe")
    for f in ("code.py", "convert_from_hf_checkpoint.py", "dequantize_to_bf16.py"):
        shutil.copy(ROOT / f, dest / f)
    shutil.copy(args.config, dest / "config.json")
    shutil.copy(ROOT / "pyproject.toml", dest / "pyproject.toml")
    if args.results and args.results.exists():
        shutil.copy(args.results, dest / "results.json")

    # Pin the target inside the frozen copy.
    code = (dest / "code.py").read_text()
    code = code.replace("TARGET_PCT = 40.0", f"TARGET_PCT = {float(args.target)}")
    (dest / "code.py").write_text(code)

    (dest / "PROVENANCE.json").write_text(json.dumps({
        "git_sha": git_sha(),
        "config": args.config.name,
        "track": args.track,
        "target_pct": args.target,
        "week": args.week,
    }, indent=2))

    print(f"frozen -> {dest}")


if __name__ == "__main__":
    main()
