"""Our size check against the graders' own measurement script.

size_frac decides whether a submission is valid, so ours must agree with theirs
byte for byte. The graders' measure_checkpoint_bits.py is vendored verbatim in
fixtures/grader/.

    python tests/test_size_check_matches_grader.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

# The submission under test. Week05 and Week06/Submission01 are frozen and
# already submitted; the suite follows the tree being developed. Compression_40 is the target that still
# carries w4g64_mixed, which test_rtn_equivalence pins against.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))
FIX = Path(__file__).resolve().parent / "fixtures"

import torch  # noqa: E402

from compression.codecs import affine_int, raw  # noqa: E402
from compression.pipeline_helpers import artifact  # noqa: E402
from compression.utils import size_check  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def grader_module():
    spec = importlib.util.spec_from_file_location("grader_measure", FIX / "grader" / "measure_checkpoint_bits.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_tensors() -> dict:
    g = torch.Generator().manual_seed(0)
    tensors = {}
    for name, shape, bits in [
        ("model.language_model.layers.0.mlp.down_proj.weight", (64, 256), 8),
        ("model.language_model.layers.0.mlp.up_proj.weight", (256, 64), 4),
        ("model.language_model.layers.1.self_attn.q_proj.weight", (100, 64), 3),
    ]:
        t, _ = affine_int.encode_rtn(torch.randn(*shape, generator=g), bits, 32)
        tensors.update({f"{name}::{k}": v for k, v in t.items()})
    for name, shape, dtype in [
        ("model.language_model.layers.0.linear_attn.A_log", (32,), torch.float32),
        ("model.language_model.norm.weight", (64,), torch.bfloat16),
        ("model.visual.blocks.0.attn.qkv.weight", (96, 32), torch.bfloat16),
        ("model.visual.merger.linear_fc1.weight", (64, 128), torch.bfloat16),
    ]:
        t, _ = raw.encode(torch.randn(*shape, generator=g), dtype)
        tensors[f"{name}::w"] = t["w"]
    return tensors


def test_matches_grader_script() -> None:
    print("on a saved synthetic artifact, our numbers equal the graders' script:")
    grader = grader_module()
    tensors = synthetic_tensors()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        artifact.save(out, tensors, {"format": artifact.FORMAT})
        theirs = grader.measure_bits(out)
        ours_dir = size_check.measure_dir(out)
        ours_mem = size_check.measure_tensors(tensors)

    check(ours_dir["text_bytes"] == theirs["text_bytes"],
          f"text bytes from disk: ours {ours_dir['text_bytes']:,} = theirs {int(theirs['text_bytes']):,}")
    check(ours_dir["vision_bytes"] == theirs["visual_bytes"],
          f"vision bytes from disk: ours {ours_dir['vision_bytes']:,} = theirs {int(theirs['visual_bytes']):,}")
    check(ours_mem["text_bytes"] == ours_dir["text_bytes"],
          "in-memory measurement equals on-disk measurement")

    their_frac = (theirs["other"]["bits"] / 8.0 / (1024 ** 3)) / 8.0585   # eval.sh formula
    check(abs(ours_dir["size_frac"] - their_frac) < 1e-15,
          f"size_frac identical to eval.sh: {their_frac:.9f}")


def test_classifier_identical() -> None:
    print("\nvisual classifier is the graders' function, on every real key:")
    grader = grader_module()
    names = json.loads((FIX / "qwen35_4b_tensors.json").read_text(encoding="utf-8"))["tensors"]
    keys = []
    for n in names:
        keys += [n, f"{n}::w", f"{n}::qweight", f"{n}::scales"]
    diff = [k for k in keys if size_check.is_visual_param(k) != grader.is_visual_param(k)]
    check(not diff, f"{len(keys)} keys, {len(diff)} disagreements {diff[:3]}")


def test_denominator_is_base_text() -> None:
    print("\nthe graders' 8.0585 GiB is the base checkpoint's text tensors, mtp included:")
    manifest = json.loads((FIX / "qwen35_4b_tensors.json").read_text(encoding="utf-8"))["tensors"]
    width = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1}
    text = mtp = 0
    for n, m in manifest.items():
        if size_check.is_visual_param(n):
            continue
        numel = 1
        for d in m["shape"]:
            numel *= d
        b = numel * width[m["dtype"]]
        text += b
        mtp += b if n.startswith("mtp.") else 0
    gib = text / 1024 ** 3
    check(round(gib, 4) == size_check.ORIGINAL_TEXT_GIB,
          f"base text {gib:.6f} GiB rounds to {size_check.ORIGINAL_TEXT_GIB}")
    check(mtp == 241_199_104, f"of which mtp head {mtp:,} bytes, which we never ship")


def test_assert_under() -> None:
    print("\nassert_under:")
    ok = True
    try:
        size_check.assert_under(0.3970, 40.0, 0.25)
    except RuntimeError:
        ok = False
    check(ok, "39.70% passes a 40% target with 0.25 margin")
    try:
        size_check.assert_under(0.3980, 40.0, 0.25)
        check(False, "39.80% should fail a 40% target with 0.25 margin")
    except RuntimeError as exc:
        check("Aborting before save" in str(exc), "39.80% fails before save")


if __name__ == "__main__":
    test_matches_grader_script()
    test_classifier_identical()
    test_denominator_is_base_text()
    test_assert_under()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
