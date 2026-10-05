"""tools/predict_budget.py against the artifact we actually shipped.

The tool is how a recipe is priced before any GPU time is spent, so a wrong
number here sends a whole run down the wrong path. It also broke silently once:
the Week05 refactor removed compression/budget.py, compression/plan.py and
compression/vision.py, and the tool went on importing them until someone ran it.
This test imports it the same way the CLI does, so that cannot happen again.

Ground truth: the submitted Week05 40% artifact, which the graders' own
measure_checkpoint_bits.py reported as size_frac 0.368006.

    python tests/test_predict_budget.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
# The submission under test. Week01-Week06 are frozen and already submitted;
# the suite follows the tree being developed. The w4g64_mixed recipe the
# size and recipe tests pin against lives in tests/fixtures.
_SUB = _ROOT / "Week08" / "Compression_20" / "Submission01"
_TOOL = _ROOT / "tools" / "predict_budget.py"
FIX = Path(__file__).resolve().parent / "fixtures"

SHIPPED_RECIPE = FIX / "w4g64_mixed.json"     # the recipe of the Week05 40% artifact
GRADER_SIZE_FRAC = 0.368006      # measured by the graders on the real checkpoint
TOLERANCE = 5e-6

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def load_tool():
    """Import predict_budget the way the CLI runs it: by path, registered in
    sys.modules BEFORE exec (bug 9 in CLAUDE_CONTEXT)."""
    spec = importlib.util.spec_from_file_location("predict_budget", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["predict_budget"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_imports_resolve():
    pb = load_tool()
    mod = pb._import_from(_SUB)
    for key in ("assign", "KEEP", "packed_numel", "raw_dtype_for",
                "is_visual_param", "denominator_gib"):
        check(key in mod, f"_import_from resolves '{key}' from the submission code")
    check(mod["denominator_gib"] == 8.0585,
          "denominator is the graders' fixed 8.0585 GiB, not our own baseline")


def test_matches_shipped_artifact():
    pb = load_tool()
    mod = pb._import_from(_SUB)
    shapes = pb.shapes_from_manifest(FIX / "qwen35_4b_tensors.json")
    check(len(shapes) == 738, f"manifest has 738 tensors, got {len(shapes)}")

    recipe = json.loads(SHIPPED_RECIPE.read_text(encoding="utf-8"))
    res = pb.price(recipe, shapes, mod)

    delta = abs(res["size_frac"] - GRADER_SIZE_FRAC)
    check(delta < TOLERANCE,
          f"predicted size_frac {res['size_frac']:.6f} vs graders' "
          f"{GRADER_SIZE_FRAC} (delta {delta:.2e})")
    check(res["text_params"] == 4_205_751_296,
          f"text params {res['text_params']:,}, expected 4,205,751,296")
    check(len(res["skipped"]) == 15,
          f"{len(res['skipped'])} mtp.* tensors excluded from the numerator, expected 15")
    check(all(n.startswith("mtp.") for n in res["skipped"]),
          "only mtp.* is excluded")
    check(res["vision_bytes"] > 0, "vision bytes are reported separately, not counted")


def test_label_split_matches_recipe():
    """The recipe's intent must show up in the split, or the rules are not firing."""
    pb = load_tool()
    mod = pb._import_from(_SUB)
    shapes = pb.shapes_from_manifest(FIX / "qwen35_4b_tensors.json")
    recipe = json.loads(SHIPPED_RECIPE.read_text(encoding="utf-8"))
    by = pb.price(recipe, shapes, mod)["by_label"]

    check(set(by) == {"int4_g64", "int8_g128", "int8_g256", "keep"},
          f"labels {sorted(by)}")
    check(by["int8_g256"]["n"] == 1 and by["int8_g256"]["params"] == 635_699_200,
          "embed_tokens is the single int8_g256 tensor")
    check(by["int8_g128"]["n"] == 56,
          f"56 int8_g128 tensors (32 down_proj + 24 in_proj_qkv), got {by['int8_g128']['n']}")
    check(by["keep"]["n"] == 225, f"225 kept tensors, got {by['keep']['n']}")


def test_bits_per_param_sane():
    pb = load_tool()
    mod = pb._import_from(_SUB)
    shapes = pb.shapes_from_manifest(FIX / "qwen35_4b_tensors.json")
    recipe = json.loads(SHIPPED_RECIPE.read_text(encoding="utf-8"))
    res = pb.price(recipe, shapes, mod)
    bp = res["bits_per_param"]
    check(5.9 < bp < 6.2, f"bits/param {bp:.3f} in the expected range for this recipe")
    # A 4-bit g64 tensor stores 4 + (16 + 4)/64 = 4.3125 bits per weight.
    check(abs(8 * res["by_label"]["int4_g64"]["bytes"]
              / res["by_label"]["int4_g64"]["params"] - 4.3125) < 0.01,
          "int4_g64 costs 4.3125 b/p: 4 code bits + fp16 scale + packed zero per 64")


def test_week07_20_recipes_fit():
    """Both Run 3 candidates for the 20% build (C1 allocated, C2 flat int3),
    pruned embedding included and every AWQ pre-scale charged (an upper bound),
    must fit under 20% minus the pipeline's 0.25 margin - or the run aborts in
    the size check after the full GPU pass."""
    pb = load_tool()
    mod = pb._import_from(_SUB)
    shapes = pb.shapes_from_manifest(FIX / "qwen35_4b_tensors.json")
    recipes = _SUB / "compression" / "techniques" / "gptqv2" / "recipes"
    for name, expected in (("a20_sweep.json", 0.19527), ("a20_flat3_emb4.json", 0.17344)):
        res = pb.price(mod["load_recipe"](recipes / name), shapes, mod, awq=True)
        check(res["size_frac"] < 0.1975 and abs(res["size_frac"] - expected) < 5e-5,
              f"{name}: {100 * res['size_frac']:.3f}% with AWQ pre-scales (limit 19.75%)")
        check("int4_g64_rows" in res["by_label"] and res["by_label"]["int4_g64_rows"]["n"] == 1,
              f"{name}: the tied embedding is the one pruned int4 g64 tensor")


if __name__ == "__main__":
    test_imports_resolve()
    test_matches_shipped_artifact()
    test_label_split_matches_recipe()
    test_bits_per_param_sane()
    test_week07_20_recipes_fit()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
