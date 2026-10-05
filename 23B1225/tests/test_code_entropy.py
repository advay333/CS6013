"""tools/code_entropy.py: entropy of known distributions, and a real tiny artifact.

    python tests/test_code_entropy.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SUB = ROOT / "Week08" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from decompression.codecs.packing import unpack_bits  # noqa: E402
from test_pipeline_tiny import TinyPipeline, make_config  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

spec = importlib.util.spec_from_file_location("code_entropy", ROOT / "tools" / "code_entropy.py")
CE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CE)

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def test_known() -> None:
    print("entropy of known distributions:")
    check(CE.entropy_bits(torch.zeros(1000, dtype=torch.int16), 8) == 0, "constant codes: 0 bits")
    u = torch.arange(8).repeat(125)
    check(abs(CE.entropy_bits(u, 8) / 1000 - 3.0) < 1e-9, "uniform over 8 levels: 3 bits/code")
    p = torch.tensor([0] * 500 + [1] * 250 + [2] * 250)
    check(abs(CE.entropy_bits(p, 4) / 1000 - 1.5) < 1e-9, "(1/2, 1/4, 1/4): 1.5 bits/code")


def test_artifact() -> None:
    print("\na real tiny artifact:")
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")
        cfg = make_config(work, base, "out")
        TinyPipeline(cfg).flow()
        r = CE.analyse(Path(cfg.output_path), unpack_bits)
        meta = json.loads((Path(cfg.output_path) / "compression_config.json").read_text())
        n_int = sum(e["codec"] == "affine_int" for e in meta["entries"].values())
        check(len(r["per_tensor"]) == n_int and n_int > 0, f"every affine_int tensor analysed ({n_int})")
        ok = all(t["code_entropy_per_code"] <= t["bits"] + 1e-9 for t in r["per_tensor"].values())
        check(ok, "entropy per code never exceeds the stored bit width")
        check(0 <= r["saved_bytes"] and r["size_frac_entropy_coded"] <= r["size_frac"],
              f"savings non-negative ({r['saved_bytes']} bytes on a tiny model, tables included)")


if __name__ == "__main__":
    test_known()
    test_artifact()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
