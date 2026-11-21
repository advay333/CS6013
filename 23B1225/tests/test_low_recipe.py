"""tools/make_low_recipe.py (10% rot_ecsq recipes) and the low-rate path through the 10% folder.

Checks:
  * assign(): flat / scale / shift hit the numel-weighted mean, respect the clamps, keep the
    base order (scale, shift) and the base differences (shift, unclamped tensors); an
    unreachable mean raises;
  * build() on the real a20_ecsq_eq + the real tensor manifest: 200 linears re-targeted, every
    non-ecsq rule and the default unchanged, target_pct 10, the recipe parses with the
    submission's own loader and keep_rows resolves next to it;
  * the GPTQv2 technique + pipeline + Restorer of Final/Compression_10 on a tiny Qwen3.5 with an
    ecsq recipe at 1.6 bpw: validation passes (relative-error ceiling) and the rate lands near
    the target.

    python tests/test_low_recipe.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB10 = ROOT / "Final" / "Compression_10" / "Submission01"
for p in (str(ROOT / "tools"), str(SUB10), str(Path(__file__).resolve().parent)):
    sys.path.insert(0, p)

import make_low_recipe as M  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def test_assign():
    print("assign():")
    base = {"a": 2.7, "b": 3.8, "c": 2.7, "d": 3.8}
    numel = {"a": 100, "b": 300, "c": 50, "d": 50}
    for mode in M.MODES:
        out = M.assign(base, numel, mode, 1.6, 1.2, 4.0)
        m = M.mean_bpw(out, numel)
        check(abs(m - 1.6) < 1e-6 and all(1.2 - 1e-9 <= v <= 4.0 + 1e-9 for v in out.values()),
              f"{mode}: mean {m:.6f}, range {min(out.values()):.3f}-{max(out.values()):.3f}")
        if mode != "flat":
            check(out["b"] >= out["a"] and out["d"] >= out["c"], f"{mode}: base order kept")
    sh = M.assign(base, numel, "shift", 2.0, 1.2, 4.0)
    check(abs((sh["b"] - sh["a"]) - 1.1) < 1e-6, f"shift (unclamped): difference kept ({sh['b'] - sh['a']:.4f})")
    sh = M.assign(base, numel, "shift", 1.3, 1.2, 4.0)
    check(abs(sh["a"] - 1.2) < 1e-9 and sh["b"] > 1.2, f"shift: low tensors clamp at the floor ({sh})")
    sc = M.assign(base, numel, "scale", 2.0, 1.2, 4.0)
    check(abs(sc["b"] / sc["a"] - 3.8 / 2.7) < 1e-6, "scale (unclamped): ratio kept")
    try:
        M.assign(base, numel, "shift", 1.1, 1.2, 4.0)
        check(False, "mean below the floor raises")
    except ValueError:
        check(True, "mean below the floor raises")


def test_build_real():
    print("\nbuild() on a20_ecsq_eq + the real manifest:")
    rec_dir = SUB10 / "compression/techniques/gptqv2/recipes"
    base = json.loads((rec_dir / "a20_ecsq_eq.json").read_text(encoding="utf-8"))
    shapes = json.loads((ROOT / "tests/fixtures/qwen35_4b_tensors.json").read_text(encoding="utf-8"))["tensors"]
    for mode in M.MODES:
        r = M.build(base, shapes, mode, 1.67)
        ecsq = [x for x in r["rules"] if x["scheme"]["kind"] == "ecsq"]
        n = {x["match"]: prod(shapes[x["match"]]["shape"]) for x in ecsq}
        m = sum(x["scheme"]["bpw"] * n[x["match"]] for x in ecsq) / sum(n.values())
        rest_new = [x for x in r["rules"] if x["scheme"]["kind"] != "ecsq"]
        rest_old = [x for x in base["rules"] if x["scheme"]["kind"] != "ecsq"]
        check(len(ecsq) == 200 and abs(m - 1.67) < 2e-4, f"{mode}: 200 linears, mean {m:.5f}")
        check(rest_new == rest_old and r["default"] == base["default"] and r["target_pct"] == 10.0
              and r["keep_below"] == base["keep_below"],
              f"{mode}: other rules, default, keep_below unchanged; target_pct 10")
        check([x["match"] for x in ecsq] == [x["match"] for x in base["rules"][:200]],
              f"{mode}: same tensors, same order (exact-name rules first)")
    # parses with the submission's own loader; keep_rows resolves next to the recipe file
    from compression.techniques.common.recipe import load_recipe  # noqa: E402
    with tempfile.TemporaryDirectory(dir=rec_dir) as d:
        p = Path(d).parent / f"_test_low_{Path(d).name}.json"
        try:
            p.write_text(json.dumps(M.build(base, shapes, "shift", 1.52)), encoding="utf-8")
            loaded = load_recipe(str(p))
            kr = [s["scheme"].get("keep_rows") for s in loaded["rules"] if s["scheme"].get("keep_rows")]
            check(len(kr) == 2 and all(Path(k).exists() for k in kr),
                  f"submission loader parses it; keep_rows resolve ({Path(kr[0]).name})")
        finally:
            p.unlink(missing_ok=True)


def test_tiny_low_rate(work: Path):
    print("\nFinal/Compression_10 tiny Qwen3.5, ecsq at 1.6 bpw: technique -> pipeline -> Restorer:")
    import torch
    import transformers

    from compression.techniques import TECHNIQUES
    from decompression.restore import Restorer
    from test_gptqv2_technique import TinyGPTQv2
    from test_pipeline_tiny import TinyPipeline, make_config
    from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint

    base = build_tiny_checkpoint(work / "base")
    rec = {**TINY_RECIPE, "name": "tiny_ecsq_low", "default": {"kind": "ecsq", "bpw": 1.6},
           "rules": [r for r in TINY_RECIPE["rules"] if "down_proj" not in r["match"] and "embed" not in r["match"]]}
    (work / "recipe_low.json").write_text(json.dumps(rec), encoding="utf-8")
    (work / "calib.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    cfgp = work / "gptqv2_low.json"
    cfgp.write_text(json.dumps({"name": "gptqv2", "recipe": "recipe_low.json", "calibration": "calib.jsonl",
                                "calib_seqlen": 64, "calib_min_len": 8, "blocksize": 16}), encoding="utf-8")
    saved = TECHNIQUES.get("gptqv2")
    TECHNIQUES["gptqv2"] = TinyGPTQv2
    try:
        cfg = replace(make_config(work, base, "out_low"), technique="gptqv2",
                      technique_config_path=str(cfgp), entropy_code=True)
        TinyPipeline(cfg).flow()
    finally:
        TECHNIQUES["gptqv2"] = saved
    meta = json.loads((work / "out_low" / "compression_config.json").read_text(encoding="utf-8"))
    per = meta["diagnostics"]["per_tensor"] if "per_tensor" in meta.get("diagnostics", {}) else {}
    bpw = [d["ecsq"]["bpw"] for d in per.values() if "ecsq" in d]
    rel = meta["validation"]["rel_error_by_label"].get("ecsq", {})
    check(len(bpw) > 0 and all(abs(b - 1.6) < 0.05 for b in bpw),
          f"rate near 1.6 bpw: {min(bpw):.3f}-{max(bpw):.3f} ({len(bpw)} tensors)" if bpw else "no ecsq diagnostics")
    check(bool(rel) and rel.get("max", 9) <= 1.20, f"validation passed; ecsq rel error {rel}")
    check("head_penalty" not in meta, "no penalty requested -> no head_penalty block in the metadata")
    Restorer("tiny", str(work / "out_low"), str(work / "restored")).flow()
    m1 = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(work / "restored"), dtype=torch.float32)
    with torch.no_grad():
        l1 = m1(torch.tensor([[3, 17, 99, 250, 7, 42]])).logits
    check(bool(torch.isfinite(l1).all()), "restored low-rate model loads, finite logits")


if __name__ == "__main__":
    test_assign()
    test_build_real()
    with tempfile.TemporaryDirectory() as d:
        test_tiny_low_rate(Path(d))
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
