"""Ternary codec + GPTQv2 on the ternary grid (Final/Compression_10/Submission01).

  1. codec: registries mirror; encode -> DECOMPRESSION decode exact (padded
     axis, 3-D, all-zero groups); corrupt bytes and bad geometry raise;
  2. RTN is EXACTLY the quantiser the Run 2A sweep measured
     (evaluation/sensitivity_sweep.ternary_qdq), so the allocation's losses
     describe what a tensor left at RTN actually loses;
  3. the GPTQv2 kernel on grid="ternary": codes on the grid, decoding matches
     what it scores, beats ternary RTN on its objective on correlated data,
     alpha=0 equals dXXT=None, the integer grid is untouched (bit-identical
     to the 20% kernel), and the group scale sees the error-updated weights;
  4. tiny pipeline: gptqv2 with a ternary + int2 + pruned-int2-embedding
     recipe -> validation -> graders' size script == predict_budget's price
     -> the real decompress.py restores exactly what was encoded;
  5. the shipped 10% recipe prices under 9.75% and is the default.

    python tests/test_ternary.py
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SUB = ROOT / "Final" / "Compression_10" / "Submission01"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FIX = Path(__file__).resolve().parent / "fixtures"

import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors import safe_open  # noqa: E402

from compression.codecs import ENCODERS, affine_int, ternary  # noqa: E402
from compression.pipeline import Pipeline  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from compression.techniques.gptqv2.apply import GPTQv2Input, GPTQv2Technique  # noqa: E402
from compression.techniques.gptqv2.config import GPTQv2Config  # noqa: E402
from compression.techniques.gptqv2.gptqv2 import asymmetric_score, gptqv2_quantize  # noqa: E402
from compression.utils.config import CompressConfig  # noqa: E402
from decompression.codecs import DECODERS  # noqa: E402
from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - wrong exception type is a failure
        return False
    return False


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_codec() -> None:
    print("codec:")
    e, d = ENCODERS["ternary"], DECODERS["ternary"]
    check(e.FIELDS == d.FIELDS and e.REQUIRED_PARAMS == d.REQUIRED_PARAMS
          and e.ALLOWED_DTYPES == d.ALLOWED_DTYPES, "registries mirror")
    check(set(ENCODERS) == set(DECODERS), f"same codec names: {sorted(ENCODERS)}")
    g = torch.Generator().manual_seed(0)
    cases = {"2-D": torch.randn(64, 256, generator=g), "padded axis": torch.randn(33, 200, generator=g),
             "3-D": torch.randn(4, 8, 128, generator=g)}
    z = torch.randn(16, 256, generator=g)
    z[:, :128] = 0
    cases["an all-zero group"] = z
    for why, w in cases.items():
        t, p = ternary.encode_rtn(w, 128)
        a = ternary.dequantize(t, p)
        b = DECODERS["ternary"].decode(t, p)
        check(torch.equal(a, b) and list(b.shape) == list(w.shape),
              f"{why}: compression and decompression decode agree, shape kept")
        vals = (b.reshape(-1, b.shape[-1])[:, :128] /
                t["scales"].float()[:, :1]).unique() if b.numel() else torch.tensor([])
        check(set(vals.round().tolist()) <= {-1.0, 0.0, 1.0}, f"{why}: values on {{-s, 0, +s}}")
    t, p = ternary.encode_rtn(torch.randn(10, 128, generator=g), 128)
    check(t["qweight"].numel() == -(-1280 // 5), "5 codes per byte (1.6 bits/weight)")
    bad = dict(t, qweight=t["qweight"].clone())
    bad["qweight"][0] = 250                       # > 3**5 - 1: not a valid trit byte
    check(raises(lambda: DECODERS["ternary"].decode(bad, p)), "an invalid trit byte raises")
    check(raises(lambda: DECODERS["ternary"].decode(dict(t, qweight=t["qweight"][:-1]), p)),
          "a truncated payload raises")
    check(raises(lambda: DECODERS["ternary"].decode(t, dict(p, pad=3))), "bad geometry raises")
    check(raises(lambda: ternary.encode_codes(torch.full((1280,), 3), t["scales"], shape=[10, 128],
                                              group_size=128, pad=0)), "codes > 2 rejected")


def test_matches_sweep() -> None:
    print("\nRTN is exactly the quantiser the sweep measured:")
    sweep = load("sensitivity_sweep", ROOT / "evaluation" / "sensitivity_sweep.py")
    g = torch.Generator().manual_seed(1)
    for shape in ((64, 256), (33, 200), (9216 // 8, 2560 // 4)):
        w = (torch.randn(*shape, generator=g) * 0.03).to(torch.bfloat16).to(torch.float32)
        t, p = ternary.encode_rtn(w, 128)
        check(torch.equal(ternary.dequantize(t, p), sweep.ternary_qdq(w, 128)),
              f"{shape}: bit-identical to sensitivity_sweep.ternary_qdq")


def correlated(rows=96, cols=256, n=2048, seed=2):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols ** 0.5 + torch.eye(cols)
    x = torch.randn(n, cols, generator=g) @ mix
    w = torch.randn(rows, cols, generator=g) * 0.05
    return w, 2 * x.T @ x / n, x


def test_kernel() -> None:
    print("\nGPTQv2 kernel on the ternary grid:")
    w, H, x = correlated()
    t, p = gptqv2_quantize(w, H, None, 2, 128, grid="ternary")
    q = ternary.dequantize(t, p)
    rt, rp = ternary.encode_rtn(w, 128)
    r = ternary.dequantize(rt, rp)
    e_g, e_r = asymmetric_score(w, q, H, None), asymmetric_score(w, r, H, None)
    check(e_g < 0.8 * e_r, f"GPTQ beats ternary RTN on output error: {e_g:.2f} vs {e_r:.2f} "
                           f"({e_g / e_r:.2f}x)")
    t0, _ = gptqv2_quantize(w, H, torch.randn_like(H) * 0.01, 2, 128, alpha=0.0, grid="ternary")
    check(torch.equal(t0["qweight"], t["qweight"]) and torch.equal(t0["scales"], t["scales"]),
          "alpha = 0 is exactly dXXT = None (plain GPTQ)")
    check(set(torch.unique(DECODERS["ternary"].decode(t, p) / t["scales"].float()
                           .repeat_interleave(128, 1)).round().tolist()) <= {-1.0, 0.0, 1.0},
          "every decoded weight is on its group's {-s, 0, +s}")
    # The integer grid must be untouched by the change: same codes as the
    # 20% folder's kernel, which the gptq reference tests pin.
    a = gptqv2_quantize(w, H, None, 3, 128)
    ref = _kernel_from_20(w, H)
    check(torch.equal(a[0]["qweight"], ref[0]["qweight"]) and torch.equal(a[0]["scales"], ref[0]["scales"]),
          "int3 (affine grid) codes bit-identical to the 20% folder's kernel")
    # Blocksize smaller than the group: the scale must see the error-updated
    # columns of the current block (W1), not stale ones.
    tb, _ = gptqv2_quantize(w, H, None, 2, 128, blocksize=32, grid="ternary")
    qb = ternary.dequantize(tb, p)
    e_b = asymmetric_score(w, qb, H, None)
    check(abs(e_b - e_g) / e_g < 0.02,
          f"blocksize 32 < group 128 gives the same quality ({e_b:.2f} vs {e_g:.2f})")


def _kernel_from_20(w, H):
    """Run the 20% folder's (unchanged) kernel in a subprocess: both folders
    are packages named `compression`, so they cannot share one interpreter."""
    import pickle
    code = ("import sys, pickle, torch; sys.path.insert(0, sys.argv[1]);"
            "from compression.techniques.gptqv2.gptqv2 import gptqv2_quantize;"
            "w, H = pickle.load(sys.stdin.buffer);"
            "pickle.dump(gptqv2_quantize(w, H, None, 3, 128), sys.stdout.buffer)")
    out = subprocess.run([sys.executable, "-c", code,
                          str(ROOT / "Final" / "Compression_20" / "Submission01")],
                         input=pickle.dumps((w, H)), capture_output=True)
    if out.returncode:
        raise RuntimeError(out.stderr.decode()[-500:])
    return pickle.loads(out.stdout)


def batches(n=4, length=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 500, (1, length), generator=g) for _ in range(n)]


class TinyGPTQv2(GPTQv2Technique):
    """Random token batches instead of tokenised traces (no tokenizer)."""

    def build_input(self, model, eligible, config, device):
        return GPTQv2Input(model=model, eligible=eligible, device=device,
                           recipe=config.load_recipe(), recipe_path=config.recipe,
                           batches=batches(), alpha=config.alpha,
                           percdamp=config.percdamp, blocksize=config.blocksize,
                           compare_v1=config.compare_v1,
                           use_awq=config.use_awq, awq_grid=config.awq_grid,
                           awq_exclude=tuple(config.awq_exclude),
                           calibration=config.calibration)


def test_pipeline(work: Path) -> None:
    print("\ntiny pipeline: gptqv2 + ternary + int2 + pruned int2 embedding -> decompress.py:")
    base = build_tiny_checkpoint(work / "base")
    keep = sorted(set(range(0, 512, 3)) | {1, 500, 501, 502, 503})
    (work / "keep.json").write_text(json.dumps({"ids": keep}), encoding="utf-8")
    rec = json.loads(json.dumps(TINY_RECIPE))
    rec["default"] = {"kind": "ternary", "group_size": 16}
    rec["rules"] = [r for r in rec["rules"] if r["scheme"].get("kind") == "keep"] + [
        {"match": "*mlp.down_proj.weight", "scheme": {"kind": "int", "bits": 2, "group_size": 16}},
        {"match": "*embed_tokens.weight", "scheme": {"kind": "int", "bits": 2, "group_size": 16,
                                                     "keep_rows": str(work / "keep.json")}}]
    (work / "recipe.json").write_text(json.dumps(rec), encoding="utf-8")
    (work / "calib.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    (work / "v2.json").write_text(json.dumps(
        {"name": "gptqv2", "recipe": "recipe.json", "calibration": "calib.jsonl",
         "calib_seqlen": 64, "calib_min_len": 8, "blocksize": 16, "use_awq": True,
         "compare_v1": True}), encoding="utf-8")
    cfg = CompressConfig(model_name="tiny", checkpoint_path=str(base),
                         output_path=str(work / "out"), technique="gptqv2",
                         technique_config_path=str(work / "v2.json"), device="cpu",
                         target_pct=None)
    saved = TECHNIQUES["gptqv2"]
    TECHNIQUES["gptqv2"] = TinyGPTQv2
    try:
        on_disk = Pipeline(cfg).flow()
    finally:
        TECHNIQUES["gptqv2"] = saved
    meta = json.loads((work / "out" / "compression_config.json").read_text(encoding="utf-8"))
    by_codec = {}
    for e in meta["entries"].values():
        by_codec[e["codec"]] = by_codec.get(e["codec"], 0) + 1
    check(by_codec.get("ternary", 0) > 0 and by_codec.get("affine_int_rows") == 1
          and by_codec.get("affine_int", 0) + by_codec.get("affine_int_awq", 0) == 4,
          f"codecs as the recipe says: {by_codec}")
    chosen = {d["chosen"] for k, d in meta["diagnostics"]["per_tensor"].items()
              if meta["entries"][k]["codec"] == "ternary"}
    check(chosen <= {"rtn", "gptqv2"} and "gptqv2" in chosen,
          f"ternary tensors: GPTQv2 chosen where it wins, never an AWQ candidate ({chosen})")

    mcb = load("mcb", FIX / "grader" / "measure_checkpoint_bits.py")
    theirs = mcb.measure_bits(work / "out")["text_bytes"]
    pb = load("predict_budget_10", ROOT / "tools" / "predict_budget.py")
    mod = pb._import_from(_SUB)
    with safe_open(str(base / "model.safetensors"), "pt") as h:
        shapes = {k: tuple(h.get_slice(k).get_shape()) for k in h.keys() if k != "lm_head.weight"}
    priced = pb.price(mod["load_recipe"](work / "recipe.json"), shapes, mod)
    awq_bytes = sum(2 * meta["entries"][k]["params"]["shape"][-1] for k in meta["entries"]
                    if meta["entries"][k]["codec"] == "affine_int_awq")
    check(theirs == on_disk["text_bytes"] == priced["text_bytes"] + awq_bytes,
          f"graders' size {theirs:,} == ours {on_disk['text_bytes']:,} == predict_budget "
          f"{priced['text_bytes']:,} + AWQ pre-scales actually stored {awq_bytes:,}")

    proc = subprocess.run([sys.executable, str(_SUB / "decompress.py"), "--model_name",
                           "Qwen-3.5-4B", "--checkpoint_path", str(work / "out"),
                           "--output_path", str(work / "restored")], capture_output=True, text=True)
    check(proc.returncode == 0, "decompress.py exits 0" + ("" if not proc.returncode
                                                          else f": {proc.stderr[-400:]}"))
    if proc.returncode:
        return
    restored = {}
    for f in (work / "restored").glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            restored.update({k: h.get_tensor(k) for k in h.keys()})
    ok, n = True, 0
    with safe_open(str(work / "out" / "model.safetensors"), "pt") as h:
        for name, e in meta["entries"].items():
            if e["codec"] != "ternary":
                continue
            payload = {f: h.get_tensor(f"{name}::{f}") for f in ENCODERS["ternary"].FIELDS}
            want = ternary.dequantize(payload, e["params"]).to(torch.bfloat16)
            ok &= torch.equal(restored[name], want)
            n += 1
    check(ok and n > 0, f"all {n} ternary tensors restored exactly as encoded (bf16)")


def test_shipped_recipe() -> None:
    print("\nthe shipped 10% recipe:")
    pb = load("predict_budget_10b", ROOT / "tools" / "predict_budget.py")
    mod = pb._import_from(_SUB)
    shapes = pb.shapes_from_manifest(FIX / "qwen35_4b_tensors.json")
    tech = _SUB / "compression" / "techniques" / "gptqv2"
    # The Final 10% ships rot_ecsq flat 1.65 (tests/test_compress_training.py checks the defaults
    # against the submitted artifact); the Week08 ternary recipe stays in the folder and is priced here.
    cfg = json.loads((tech / "default_config.json").read_text(encoding="utf-8"))
    check(cfg["recipe"] == "recipes/a10_q2_flat_1p65.json", f"default recipe {cfg['recipe']}")
    res = pb.price(mod["load_recipe"](tech / "recipes" / "a10_tern.json"), shapes, mod, awq=True)
    check(res["size_frac"] < 0.0975 and abs(res["size_frac"] - 0.09635) < 5e-5,
          f"a10_tern: {100 * res['size_frac']:.3f}% with AWQ pre-scales on the int2 tensors "
          f"(limit 9.75%)")
    check(res["by_label"].get("tern_g128", {}).get("n") == 182,
          f"182 ternary tensors ({res['by_label'].get('tern_g128')})")
    src = (_SUB / "compress.py").read_text(encoding="utf-8")
    check("TARGET_PCT = 10.0" in src and 'DEFAULT_TECHNIQUE = "gptqv2"' in src,
          "compress.py: 10% target, gptqv2")


if __name__ == "__main__":
    test_codec()
    test_matches_sweep()
    test_kernel()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        test_pipeline(Path(d))
    test_shipped_recipe()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
