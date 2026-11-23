#!/usr/bin/env python3
"""CS6013 compression entry point.

    python compress.py --model_name <model_name> \
                       --checkpoint_path <checkpoint_path> \
                       --output_path <output_path>

With no extra flags this runs the whole pipeline that built the submitted checkpoint, from the
base model (compression/recipe.json, compression/training/stages.py):

    A2 adapter -> merge into the base -> compress -> zero-byte recovery -> head penalty

The A2 adapter (LoRA r32 SFT on concise correct traces) is fetched from our public HF dataset
at a pinned commit; --train_a2 trains it here instead, from the published SFT set (hours on one
GPU). Intermediate results go to --work_dir; a rerun skips the stages that finished.

--no_training compresses --checkpoint_path as given: one call of the compression pipeline,
the step the stages above run on the merged A2 model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

TECHNIQUES_DIR = _HERE / "compression" / "techniques"
# The submitted artifact was produced by this technique (rot_ecsq is a codec inside its recipe).
DEFAULT_TECHNIQUE = "gptqv2"
TARGET_PCT = 10.0
# Track 1 submission: the integer codes are rANS entropy-coded after the
# technique (compression/codecs/rans.py). Part of what shipped, so on by default.
ENTROPY_CODE = True
# Hesitation penalty in the head weights (TAs allow head edits for it, 2026-11-15). In the full
# pipeline the 10% fits it after recovery (compression/training/recovery.py `penalty`).
HEAD_PENALTY = _HERE / "compression" / "head_penalty.json"
RECIPE = _HERE / "compression" / "recipe.json"


def default_config_path(technique: str) -> Path:
    return TECHNIQUES_DIR / technique / "default_config.json"


def compress_once(args) -> None:
    """One pass of the compression pipeline over --checkpoint_path."""
    import torch

    from compression.pipeline import Pipeline
    from compression.utils.config import CompressConfig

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


def main() -> None:
    ap = argparse.ArgumentParser(description="Compress a Qwen3.5-4B checkpoint.")
    ap.add_argument("--model_name", required=True, help="HF model id, e.g. Qwen/Qwen3.5-4B")
    ap.add_argument("--checkpoint_path", required=True,
                    help="local base checkpoint (--model_name is only a placeholder)")
    ap.add_argument("--output_path", required=True,
                    help="directory to write the compressed checkpoint into")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda when available)")
    ap.add_argument("--target_pct", type=float, default=TARGET_PCT,
                    help="abort before saving if over this percent of the graders' "
                         "text baseline; 0 disables (small-model smoke tests)")
    ap.add_argument("--size_margin_pct", type=float, default=0.25)
    # the full pipeline (default)
    ap.add_argument("--recipe", default=str(RECIPE), help="stage recipe (default compression/recipe.json)")
    ap.add_argument("--work_dir", default=None,
                    help="intermediate results (default: <output_path>.work); reruns resume here")
    ap.add_argument("--train_a2", action="store_true",
                    help="train the A2 adapter from the published SFT set instead of fetching it")
    # one compression pass (--no_training)
    ap.add_argument("--no_training", action="store_true",
                    help="compress --checkpoint_path as given, without the training stages")
    ap.add_argument("--technique", default=DEFAULT_TECHNIQUE,
                    help=f"registered technique name (default {DEFAULT_TECHNIQUE})")
    ap.add_argument("--technique_config", default=None,
                    help="technique config JSON (default: the technique's default_config.json)")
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

    if args.no_training:
        compress_once(args)
        return
    single = {"--technique": args.technique != DEFAULT_TECHNIQUE, "--technique_config": args.technique_config,
              "--allow_fallback": args.allow_fallback, "--no_entropy_code": args.no_entropy_code,
              "--head_penalty": args.head_penalty != str(HEAD_PENALTY), "--no_head_penalty": args.no_head_penalty}
    used = [k for k, v in single.items() if v]
    if used:
        ap.error(f"{', '.join(used)} only apply with --no_training; the full pipeline takes its "
                 f"settings from --recipe")

    from compression.training import stages

    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    passthrough = ["--target_pct", str(args.target_pct), "--size_margin_pct", str(args.size_margin_pct)]
    if args.device:
        passthrough += ["--device", args.device]
    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    out = stages.build(recipe, args.model_name, args.checkpoint_path, args.output_path,
                       args.work_dir or f"{Path(args.output_path).resolve()}.work", args.train_a2,
                       device, passthrough)
    print(f"[compress] done -> {out}")


if __name__ == "__main__":
    main()
