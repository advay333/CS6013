"""The RTN technique: recipe planning and per-tensor encoding.

Claims:
  1. Recipe planning assigns the same format to every one of the 738 real
     Qwen3.5-4B tensors as the pre-refactor plan.py did. The old assignments
     were snapshotted into fixtures/w4g64_mixed_assignment.json before plan.py
     was deleted in M4.
  2. On one real layer of each type, the technique stores exactly what the
     codec produces for each tensor, and kept tensors follow the dtype rule
     (A_log fp32, everything else bf16), bit-exact.

(Byte-identity with the pre-refactor quantiser held until M4 and was tested
then; the M4 codec fix intentionally changes some groups. test_codecs_roundtrip
checks the new codec is never worse than the old math.)

    python tests/test_rtn_equivalence.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# The submission under test. Week01-Week06 are frozen and already submitted;
# the suite follows the tree being developed. The w4g64_mixed recipe the
# size and recipe tests pin against lives in tests/fixtures.
_SUB = Path(__file__).resolve().parents[1] / "Week07" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))
FIX = Path(__file__).resolve().parent / "fixtures"

import torch  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.techniques.common import recipe  # noqa: E402
from compression.techniques.rtn.apply import RTNTechnique  # noqa: E402
from compression.techniques.rtn.config import RTNConfig  # noqa: E402

FAIL = 0
RECIPE = FIX / "w4g64_mixed.json"


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


class FakeModel:
    def __init__(self, sd):
        self.sd = sd

    def state_dict(self):
        return self.sd


def test_assignment_identical() -> None:
    print("recipe planning matches the pre-refactor plan.py on all real tensors:")
    rec = json.loads(RECIPE.read_text(encoding="utf-8"))
    manifest = json.loads((FIX / "qwen35_4b_tensors.json").read_text(encoding="utf-8"))["tensors"]
    snapshot = json.loads((FIX / "w4g64_mixed_assignment.json").read_text(encoding="utf-8"))["assignments"]
    diff = []
    for n, m in manifest.items():
        s = recipe.assign(n, tuple(m["shape"]), rec)
        if {"kind": s.kind, "bits": s.bits, "group_size": s.group_size} != snapshot[n]:
            diff.append(n)
    check(len(snapshot) == len(manifest) and not diff,
          f"{len(manifest)} tensors, {len(diff)} differences {diff[:3]}")
    # The fixture must stay the recipe that shipped; read-only use of a locked folder.
    shipped = (Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
               / "compression" / "techniques")
    check(all((shipped / t / "recipes" / "w4g64_mixed.json").read_bytes() == RECIPE.read_bytes()
              for t in ("rtn", "gptq", "gptqv2")),
          "fixture recipe is byte-identical to the shipped Week06 rtn/gptq/gptqv2 recipes")


def test_encoding() -> None:
    print("\nRTN technique output, on one real layer of each type:")
    rec = json.loads(RECIPE.read_text(encoding="utf-8"))
    manifest = json.loads((FIX / "qwen35_4b_tensors.json").read_text(encoding="utf-8"))["tensors"]
    picked = {n: m for n, m in manifest.items()
              if n.startswith(("model.language_model.layers.0.", "model.language_model.layers.3."))
              or n == "model.language_model.norm.weight"}

    g = torch.Generator().manual_seed(0)
    sd = {n: (torch.randn(*m["shape"], generator=g) * 0.02).to(
        torch.float32 if m["dtype"] == "F32" else torch.bfloat16) for n, m in picked.items()}

    with tempfile.TemporaryDirectory() as d:
        cfg_path = Path(d) / "c.json"
        cfg_path.write_text(json.dumps({"name": "rtn", "recipe": str(RECIPE)}), encoding="utf-8")
        cfg = RTNConfig.from_json(cfg_path)
        cfg.validate()
        out = RTNTechnique().run(FakeModel(sd), tuple(sd), cfg, "cpu")

    int_same = int_total = keep_ok = keep_total = 0
    for n, t in sd.items():
        e = out.entries[n]
        scheme = recipe.assign(n, tuple(t.shape), rec)
        if scheme.kind == recipe.KEEP:
            keep_total += 1
            want = torch.float32 if n.endswith("linear_attn.A_log") else torch.bfloat16
            keep_ok += int(e.codec == "raw" and e.tensors["w"].dtype == want
                           and torch.equal(e.tensors["w"], t.to(want)))
        else:
            int_total += 1
            ref_t, ref_p = affine_int.encode_rtn(t.float(), scheme.bits, scheme.group_size)
            int_same += int(e.codec == "affine_int" and e.params == ref_p
                            and all(torch.equal(ref_t[k], e.tensors[k]) for k in ref_t))
    check(int_same == int_total and int_total > 0,
          f"{int_same}/{int_total} quantised tensors identical to the codec's encode_rtn")
    check(keep_ok == keep_total and keep_total > 0,
          f"{keep_ok}/{keep_total} kept tensors exact, A_log fp32 and the rest bf16")


if __name__ == "__main__":
    test_assignment_identical()
    test_encoding()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
