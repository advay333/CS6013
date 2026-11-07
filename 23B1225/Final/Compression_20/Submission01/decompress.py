#!/usr/bin/env python3
"""CS6013 decompression entry point.

    python decompress.py --model_name <model_name> \
                         --checkpoint_path <checkpoint_path> \
                         --output_path <output_path>

`--checkpoint_path` is the compressed checkpoint directory produced by
`compress.py` (or downloaded from the submitted Hugging Face repo).
`--output_path` receives a full HF checkpoint in bf16, with the Gated-DeltaNet
decay parameters A_log in fp32 as in the base model, ready to serve with vLLM.

Nothing is downloaded. `--model_name` is accepted for interface compatibility
and only logged: config, tokenizer and processor all come from the compressed
checkpoint itself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from decompression.restore import Restorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reconstruct a bf16 HF checkpoint from a compressed one.")
    ap.add_argument("--model_name", required=True,
                    help="accepted for interface compatibility; only logged")
    ap.add_argument("--checkpoint_path", required=True,
                    help="compressed checkpoint directory")
    ap.add_argument("--output_path", required=True,
                    help="directory to write the restored checkpoint into")
    args = ap.parse_args()

    Restorer(args.model_name, args.checkpoint_path, args.output_path).flow()


if __name__ == "__main__":
    main()
