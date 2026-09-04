#!/usr/bin/env python3
"""CS6013 decompression entry point.

    python decompress.py --model_name <model_name> \
                         --checkpoint_path <checkpoint_path> \
                         --output_path <output_path>

`--checkpoint_path` is the compressed checkpoint directory produced by
`compress.py` (or downloaded from the submitted Hugging Face repo).
`--output_path` receives a full bf16 HF checkpoint, ready to serve with vLLM.
bf16 matches the base model's native dtype; the harness serves with `--dtype auto`.

No original weights are downloaded here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from decompression.dequantize import restore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reconstruct a bf16 HF checkpoint from a compressed one.")
    ap.add_argument("--model_name", required=True,
                    help="HF model id, used for config/tokenizer assets only")
    ap.add_argument("--checkpoint_path", required=True,
                    help="compressed checkpoint directory")
    ap.add_argument("--output_path", required=True,
                    help="directory to write the bf16 checkpoint into")
    args = ap.parse_args()

    restore(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
