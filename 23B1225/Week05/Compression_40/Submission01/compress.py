#!/usr/bin/env python3
"""CS6013 compression entry point.

    python compress.py --model_name <model_name> \
                       --checkpoint_path <checkpoint_path> \
                       --output_path <output_path>

Argument parsing only: all logic lives in `compression/`. Nothing is
hard-coded - the recipe defaults to `compression/configs/w4g128.json`, which
is resolved relative to THIS file so the folder works from any cwd.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from compression.calibration import default_path  # noqa: E402
from compression.pipeline import compress, load_recipe  # noqa: E402

DEFAULT_RECIPE = _HERE / "compression" / "configs" / "w4g128.json"
TARGET_PCT = 40.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Compress a Qwen3.5-4B checkpoint.")
    ap.add_argument("--model_name", required=True,
                    help="HF model id, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--checkpoint_path", required=True,
                    help="local path to the base checkpoint; falls back to "
                         "--model_name if the path does not exist")
    ap.add_argument("--output_path", required=True,
                    help="directory to write the compressed checkpoint into")
    ap.add_argument("--recipe", default=str(DEFAULT_RECIPE),
                    help="quantisation recipe JSON")
    ap.add_argument("--device", default=None,
                    help="cuda | cpu (default: cuda when available)")
    ap.add_argument("--calibration", default=None,
                    help="JSONL of calibration traces; enables GPTQ. Defaults "
                         "to the set shipped in compression/calibration_data/ "
                         "when present, so the pipeline reproduces our "
                         "artifact with no manual step. Pass 'none' to force "
                         "plain RTN.")
    ap.add_argument("--calib_samples", type=int, default=128)
    ap.add_argument("--calib_seqlen", type=int, default=4096,
                    help="Qwen3.5 carries recurrent state across 24 "
                         "Gated-DeltaNet layers, so short calibration measures "
                         "a regime we do not fail in. Longer is better.")
    ap.add_argument("--target_pct", type=float, default=TARGET_PCT,
                    help="abort before saving if the artifact exceeds this "
                         "percentage of the fp16 language-only baseline; "
                         "pass 0 to disable (used for small-model smoke tests)")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.calibration is None:
        shipped = default_path(_HERE / "compression")
        calibration = str(shipped) if shipped else None
        if calibration:
            print(f"[compress] using shipped calibration set: {calibration}")
        else:
            print("[compress] no calibration set found; using RTN")
    elif args.calibration.lower() == "none":
        calibration = None
    else:
        calibration = args.calibration

    compress(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
        config=load_recipe(args.recipe),
        device=device,
        target_pct=args.target_pct if args.target_pct > 0 else None,
        calibration=calibration,
        calib_samples=args.calib_samples,
        calib_seqlen=args.calib_seqlen,
    )


if __name__ == "__main__":
    main()
