#!/usr/bin/env python3
"""CS6013 compression entry point.

    python compress.py --model_name <model_name> \
                       --checkpoint_path <checkpoint_path> \
                       --output_path <output_path>

Builds a CompressConfig and hands it to the pipeline. Nothing else lives here.
The defaults reproduce the submitted checkpoint with no extra flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from compression.pipeline import Pipeline  # noqa: E402
from compression.utils.config import CompressConfig  # noqa: E402

TECHNIQUES_DIR = _HERE / "compression" / "techniques"
# The submitted artifact was produced by this technique. The spec requires
# that the DEFAULTS reproduce it with no extra flags, so this must name
# whatever actually shipped.
DEFAULT_TECHNIQUE = "gptqv2"
TARGET_PCT = 10.0
# Track 1 submission: the integer codes are rANS entropy-coded after the
# technique (compression/codecs/rans.py). Part of what shipped, so on by default.
ENTROPY_CODE = True
# Hesitation penalty in the head weights (pipeline step 6b; TAs allow head edits
# for it, 2026-11-15). Part of what ships, so on by default.
HEAD_PENALTY = _HERE / "compression" / "head_penalty.json"


def default_config_path(technique: str) -> Path:
    return TECHNIQUES_DIR / technique / "default_config.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compress a Qwen3.5-4B checkpoint.")
    ap.add_argument("--model_name", required=True, help="HF model id, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--checkpoint_path", required=True,
                    help="local base checkpoint; falls back to --model_name if absent")
    ap.add_argument("--output_path", required=True,
                    help="directory to write the compressed checkpoint into")
    ap.add_argument("--technique", default=DEFAULT_TECHNIQUE,
                    help=f"registered technique name (default {DEFAULT_TECHNIQUE})")
    ap.add_argument("--technique_config", default=None,
                    help="technique config JSON (default: the technique's default_config.json)")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda when available)")
    ap.add_argument("--target_pct", type=float, default=TARGET_PCT,
                    help="abort before saving if over this percent of the graders' "
                         "text baseline; 0 disables (small-model smoke tests)")
    ap.add_argument("--size_margin_pct", type=float, default=0.25)
    ap.add_argument("--allow_fallback", action="store_true",
                    help="if the technique fails, reload and run the fallback technique")
    ap.add_argument("--fallback_technique", default="rtn")
    ap.add_argument("--no_entropy_code", action="store_true",
                    help="skip rANS entropy coding of the integer codes (on by default)")
    ap.add_argument("--head_penalty", default=str(HEAD_PENALTY),
                    help="head penalty config JSON (default: compression/head_penalty.json)")
    ap.add_argument("--no_head_penalty", action="store_true",
                    help="ship the head tied and unedited (penalty on by default)")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    config = CompressConfig(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
        technique=args.technique,
        technique_config_path=str(args.technique_config or default_config_path(args.technique)),
        device=device,
        target_pct=args.target_pct if args.target_pct > 0 else None,
        size_margin_pct=args.size_margin_pct,
        allow_fallback=args.allow_fallback,
        fallback_technique=args.fallback_technique,
        fallback_config_path=str(default_config_path(args.fallback_technique)),
        entropy_code=ENTROPY_CODE and not args.no_entropy_code,
        head_penalty_path=None if args.no_head_penalty else args.head_penalty,
    )
    Pipeline(config).flow()


if __name__ == "__main__":
    main()
