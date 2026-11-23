"""rANS entropy coding (Track 1): coder, codecs, pipeline step, decompress.py.

Final/Compression_20/Submission01 rANS-codes the integer codes after the
technique (compression/codecs/rans.py, rans_affine_int*.py; pipeline step 4b).
Lossless by construction - the rans_* decoders rebuild the exact packed
`qweight` bytes and call the unchanged inner decoder - and this file checks
that claim instead of trusting it:

  1. coder: compression encode -> DECOMPRESSION decode is exact on edge cases
     (1-8 bits, one symbol, n = 1, partial last step, one lane per symbol, the
     widest table) and on skewed distributions;
  2. size: within 1% of order-0 entropy + per-lane states + table;
  3. corruption: flipped / truncated words, a bad table, wrong lanes all raise;
  4. the decompression copy of pack_bits is byte-identical to the compressor's;
  5. codecs: registries mirror; every rans_X entry decodes bit-for-bit like
     the X entry it wraps (affine_int, affine_int_awq, affine_int_rows);
     tampered params / missing fields raise;
  6. decode speed on a real-size tensor (9216 x 2560, int3);
  7. tiny pipeline with and without entropy coding: same restored weights
     through the real decompress.py, smaller artifact, graders' size script
     agrees with ours; compress.py turns it on by default.

    python tests/test_rans.py
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

_SUB = Path(__file__).resolve().parents[1] / "Final" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FIX = Path(__file__).resolve().parent / "fixtures"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from compression.codecs import ENCODERS, RANS_OF  # noqa: E402
from compression.codecs import affine_int, affine_int_awq, affine_int_rows  # noqa: E402
from compression.codecs import packing as enc_pack  # noqa: E402
from compression.codecs import rans as enc_rans  # noqa: E402
from compression.pipeline import Pipeline  # noqa: E402
from compression.utils.config import CompressConfig  # noqa: E402
from decompression.codecs import DECODERS  # noqa: E402
from decompression.codecs import packing as dec_pack  # noqa: E402
from decompression.codecs import rans as dec_rans  # noqa: E402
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


def roundtrip(sym, n_symbols, **kw):
    arrays, p = enc_rans.encode(sym, n_symbols, **kw)
    out = dec_rans.decode(arrays["words"], arrays["states"], arrays["freq"], p["n"],
                          p["lanes"], p["prob_bits"])
    return arrays, p, out


def gaussian_codes(rng, n, bits):
    q = (1 << bits) - 1
    return np.clip(np.round(rng.normal(q / 2, q / 4.2, n)), 0, q).astype(np.int64)


def test_coder() -> None:
    print("coder: compression encode -> decompression decode, exact:")
    rng = np.random.default_rng(0)
    for bits in range(1, 9):
        sym = gaussian_codes(rng, 50_001, bits)
        _, p, out = roundtrip(sym, 1 << bits)
        check(np.array_equal(out, sym), f"{bits}-bit, 50,001 codes, {p['lanes']} lanes")
    cases = {
        "one symbol only": (np.full(10_000, 5), 8, {}),
        "n = 1": (np.array([3]), 8, {}),
        "partial last step (4097 codes, 2 lanes)": (rng.integers(0, 8, 4097), 8, {}),
        "exact multiple (8192 = 2 x 4096)": (rng.integers(0, 8, 8192), 8, {}),
        "one step, a lane per symbol": (rng.integers(0, 16, 1000), 16, {"steps": 1}),
        "all steps, one lane": (rng.integers(0, 16, 1000), 16, {"steps": 1000}),
        "two symbols, 99.9% skew": ((rng.random(100_000) < 0.001).astype(np.int64), 2, {}),
        "256 symbols, prob_bits 16": (rng.integers(0, 256, 30_000), 256, {"prob_bits": 16}),
        "absent symbols in the alphabet": (rng.choice([0, 7], 20_000), 8, {}),
    }
    for why, (sym, ns, kw) in cases.items():
        _, _, out = roundtrip(sym, ns, **kw)
        check(np.array_equal(out, sym), why)
    arrays, p = enc_rans.encode(rng.integers(0, 8, 9000), 8)
    a = enc_rans.decode(arrays["words"], arrays["states"], arrays["freq"], p["n"], p["lanes"],
                        p["prob_bits"])
    b = dec_rans.decode(arrays["words"], arrays["states"], arrays["freq"], p["n"], p["lanes"],
                        p["prob_bits"])
    check(np.array_equal(a, b), "the compression-side decoder and the decompression copy agree")
    check(raises(lambda: enc_rans.encode(np.array([0, 8]), 8)), "encode rejects out-of-range symbols")
    f = enc_rans.quantise_freq(np.array([1, 0, 10 ** 9, 5]))
    check(int(f.sum()) == 4096 and f[0] >= 1 and f[1] == 0 and f[3] >= 1,
          f"frequency table: sums to M, rare symbols kept at >= 1, absent at 0 ({f.tolist()})")


def test_size() -> None:
    print("\nsize within 1% of entropy + states + table:")
    rng = np.random.default_rng(1)
    for bits in (2, 3, 4):
        sym = gaussian_codes(rng, 4_000_000, bits)
        arrays, p = enc_rans.encode(sym, 1 << bits)
        pr = np.bincount(sym) / sym.size
        pr = pr[pr > 0]
        ideal = float(-(pr * np.log2(pr)).sum()) * sym.size + 32 * p["lanes"] + 32 * (1 << bits)
        got = 8 * sum(a.nbytes for a in arrays.values())
        check(got <= 1.01 * ideal and got < bits * sym.size,
              f"int{bits}: {got / sym.size:.4f} b/code vs ideal {ideal / sym.size:.4f} "
              f"(packed {bits})")


def test_pricing() -> None:
    """tools/predict_budget.py's rANS cost model (code_bytes, --entropy) against
    what the coder actually stores, given the true entropy. The Track 1
    allocation is only as safe as this model."""
    print("\npredict_budget's entropy pricing matches the coder:")
    spec = importlib.util.spec_from_file_location("predict_budget_t1", _SUB.parents[2] / "tools"
                                                  / "predict_budget.py")
    pb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb)
    check(pb.RANS_STEPS == enc_rans.DEFAULT_STEPS, "same steps per tensor as the codec")
    rng = np.random.default_rng(6)
    for bits, n in ((3, 3_000_000), (4, 3_000_000), (4, 70_001)):
        sym = gaussian_codes(rng, n, bits)
        arrays, _ = enc_rans.encode(sym, 1 << bits)
        pr = np.bincount(sym) / n
        pr = pr[pr > 0]
        h = float(-(pr * np.log2(pr)).sum())
        priced = pb.code_bytes(n, bits, enc_pack.packed_numel, {bits: h})
        actual = sum(a.nbytes for a in arrays.values())
        check(abs(priced - actual) / actual < 0.005,
              f"int{bits}, {n:,} codes: priced {priced:,} vs stored {actual:,} bytes")
    check(pb.code_bytes(1000, 3, enc_pack.packed_numel, None) == enc_pack.packed_numel(1000, 3)
          and pb.code_bytes(1000, 3, enc_pack.packed_numel, {4: 3.6}) == 375,
          "without an entropy figure for the width, codes are priced bit-packed")
    check(pb.parse_entropy("3=2.61,4=3.65") == {3: 2.61, 4: 3.65}, "--entropy parses")

    # The shipped Track 1 recipe. Run 3B measured GPTQv2+AWQ code entropy at
    # int3 2.58 / int4 3.62 on decoder tensors (embedding int4 3.75); the
    # recipe was allocated at 2.60 / 3.65 under 19.5%.
    mod = pb._import_from(_SUB)
    shapes = pb.shapes_from_manifest(FIX / "qwen35_4b_tensors.json")
    recipe = mod["load_recipe"](_SUB / "compression" / "techniques" / "gptqv2" / "recipes"
                                / "a20t1_rans.json")
    frac = {e: pb.price(recipe, shapes, mod, awq=True, entropy=pb.parse_entropy(e))["size_frac"]
            for e in ("3=2.60,4=3.65", "3=2.65,4=3.72")}
    packed = pb.price(recipe, shapes, mod, awq=True)["size_frac"]
    check(frac["3=2.60,4=3.65"] < 0.195,
          f"a20t1_rans: {100 * frac['3=2.60,4=3.65']:.3f}% at the allocation's entropy (< 19.5%)")
    check(frac["3=2.65,4=3.72"] < 0.1975,
          f"a20t1_rans: {100 * frac['3=2.65,4=3.72']:.3f}% even at pessimistic entropy "
          f"(< the pipeline's 19.75%)")
    check(packed > 0.20, f"a20t1_rans bit-packed would be {100 * packed:.3f}%: it is Track 1 only")


def test_corruption() -> None:
    print("\ncorruption is detected:")
    rng = np.random.default_rng(2)
    arrays, p = enc_rans.encode(gaussian_codes(rng, 200_000, 3), 8)

    def dec(words=None, states=None, freq=None, **over):
        q = {**p, **over}
        return dec_rans.decode(arrays["words"] if words is None else words,
                               arrays["states"] if states is None else states,
                               arrays["freq"] if freq is None else freq,
                               q["n"], q["lanes"], q["prob_bits"])

    w = arrays["words"].copy()
    w[w.size // 2] ^= 0x10
    check(raises(lambda: dec(words=w)), "a flipped bit in the word stream")
    check(raises(lambda: dec(words=arrays["words"][:-2])), "a truncated word stream")
    check(raises(lambda: dec(words=arrays["words"][:-1])), "an odd number of word bytes")
    fq = arrays["freq"].copy()
    fq[0] += 1
    check(raises(lambda: dec(freq=fq)), "a frequency table not summing to M")
    st = arrays["states"].copy()
    st[0] ^= 1
    check(raises(lambda: dec(states=st)), "a corrupted final state")
    check(raises(lambda: dec(lanes=p["lanes"] + 1)), "the wrong lane count")
    check(raises(lambda: dec(n=p["n"] - 1)), "the wrong symbol count")


def test_pack_copy() -> None:
    print("\nthe decompression copy of pack_bits is byte-identical:")
    g = torch.Generator().manual_seed(3)
    for bits in range(1, 9):
        for n in (1, 7, 10_007, 4_194_311):
            codes = torch.randint(0, 1 << bits, (n,), generator=g)
            if not torch.equal(enc_pack.pack_bits(codes, bits), dec_pack.pack_bits(codes, bits)):
                check(False, f"{bits}-bit, {n} codes")
                break
        else:
            check(True, f"{bits}-bit, n in (1, 7, 10007, 4194311)")


def _inner_payloads():
    g = torch.Generator().manual_seed(4)
    w = torch.randn(300, 256, generator=g) * 0.05
    s = torch.rand(256, generator=g) + 0.5
    yield "affine_int", *affine_int.encode_rtn(w, 3, 128)
    yield "affine_int (int4, padded axis)", *affine_int.encode_rtn(w[:, :200], 4, 128)
    yield "affine_int_awq", *affine_int_awq.encode_rtn(w, s, 4, 64)
    keep = sorted(set(range(0, 300, 3)) | {1, 299})
    yield "affine_int_rows", *affine_int_rows.encode_rtn_rows(w, 4, 64, keep)


def test_codecs() -> None:
    print("\ncodecs:")
    check(set(ENCODERS) == set(DECODERS), f"same codec names: {sorted(ENCODERS)}")
    for name in ENCODERS:
        e, d = ENCODERS[name], DECODERS[name]
        check(e.FIELDS == d.FIELDS and e.REQUIRED_PARAMS == d.REQUIRED_PARAMS
              and e.ALLOWED_DTYPES == d.ALLOWED_DTYPES, f"{name}: layouts mirror")
    check(set(RANS_OF) == {"affine_int", "affine_int_awq", "affine_int_rows"},
          f"every integer codec has a rans wrapper: {sorted(RANS_OF)}")
    for label, t, p in _inner_payloads():
        inner = label.split(" ")[0]
        wrapper = RANS_OF[inner]
        wt, wp = wrapper.wrap(t, p, steps=64)
        check("qweight" not in wt and all(wt[f] is t[f] for f in t if f != "qweight"),
              f"{label}: qweight replaced, every other field passed through untouched")
        a = DECODERS[inner].decode(t, p)
        b = DECODERS[wrapper.NAME].decode(wt, wp)
        check(torch.equal(a, b), f"{label}: {wrapper.NAME} decodes bit-for-bit like {inner}")
        check(torch.equal(dec_rans.unpack_qweight(wt, wp), t["qweight"]),
              f"{label}: the exact packed qweight bytes are rebuilt")
        bad = dict(wp, rans_n=wp["rans_n"] + 1)
        check(raises(lambda: DECODERS[wrapper.NAME].decode(wt, bad)), f"{label}: wrong rans_n raises")
        missing = {k: v for k, v in wt.items() if k != "rans_states"}
        check(raises(lambda: DECODERS[wrapper.NAME].decode(missing, wp)),
              f"{label}: a missing field raises")


def test_speed() -> None:
    print("\ndecode speed on a real-size tensor:")
    g = torch.Generator().manual_seed(5)
    w = torch.randn(9216, 2560, generator=g) * 0.02
    t, p = affine_int.encode_rtn(w, 3, 128)
    t0 = time.time()
    wt, wp = RANS_OF["affine_int"].wrap(t, p)
    enc_s = time.time() - t0
    t0 = time.time()
    b = DECODERS["rans_affine_int"].decode(wt, wp)
    dec_s = time.time() - t0
    t0 = time.time()
    a = DECODERS["affine_int"].decode(t, p)
    plain_s = time.time() - t0
    coded = sum(wt[f].numel() * wt[f].element_size() for f in dec_rans.RANS_FIELDS)
    check(torch.equal(a, b), "9216 x 2560 int3: exact")
    check(dec_s < 30, f"decode {dec_s:.1f} s (plain affine_int {plain_s:.1f} s, encode "
                      f"{enc_s:.1f} s); {8 * coded / wp['rans_n']:.3f} b/code vs 3 packed")


def _config(work: Path, base: Path, out: str, recipe: dict, entropy: bool) -> CompressConfig:
    r = work / f"recipe_{out}.json"
    r.write_text(json.dumps(recipe), encoding="utf-8")
    c = work / f"rtn_{out}.json"
    c.write_text(json.dumps({"name": "rtn", "recipe": str(r)}), encoding="utf-8")
    return CompressConfig(model_name="tiny", checkpoint_path=str(base),
                          output_path=str(work / out), technique="rtn",
                          technique_config_path=str(c), device="cpu", target_pct=40.0,
                          entropy_code=entropy)


def _restore(ckpt: Path, out: Path) -> dict:
    proc = subprocess.run([sys.executable, str(_SUB / "decompress.py"), "--model_name",
                           "Qwen-3.5-4B", "--checkpoint_path", str(ckpt), "--output_path",
                           str(out)], capture_output=True, text=True)
    if proc.returncode:
        print(proc.stdout[-800:], proc.stderr[-800:])
        return {}
    tensors = {}
    for f in out.glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            tensors.update({k: h.get_tensor(k) for k in h.keys()})
    return tensors


def test_pipeline(work: Path) -> None:
    print("\ntiny pipeline, with and without entropy coding, through decompress.py:")
    base = build_tiny_checkpoint(work / "base")
    keep = sorted(set(range(0, 512, 3)) | {1, 500, 501, 502, 503})
    (work / "keep.json").write_text(json.dumps({"ids": keep}), encoding="utf-8")
    rec = json.loads(json.dumps(TINY_RECIPE))
    rec["default"] = {"kind": "int", "bits": 3, "group_size": 16}
    for rule in rec["rules"]:
        if rule["match"] == "*embed_tokens.weight":
            rule["scheme"] = {"kind": "int", "bits": 4, "group_size": 16,
                              "keep_rows": str(work / "keep.json")}
    plain = _config(work, base, "plain", rec, entropy=False)
    coded = _config(work, base, "coded", rec, entropy=True)
    size_plain = Pipeline(plain).flow()
    size_coded = Pipeline(coded).flow()
    meta = json.loads((work / "coded" / "compression_config.json").read_text(encoding="utf-8"))
    codecs = {e["codec"] for e in meta["entries"].values()}
    ec = meta["diagnostics"].get("entropy_coding", {})
    check({"rans_affine_int", "rans_affine_int_rows"} <= codecs,
          f"entropy-coded entries present: {sorted(codecs)}")
    check(ec.get("bytes_saved", 0) > 0 and size_coded["text_bytes"] < size_plain["text_bytes"],
          f"smaller: {size_coded['text_bytes']:,} < {size_plain['text_bytes']:,} bytes "
          f"(saved {ec.get('bytes_saved')}; by label {ec.get('by_label')})")
    spec = importlib.util.spec_from_file_location("mcb", FIX / "grader" / "measure_checkpoint_bits.py")
    mcb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mcb)
    check(mcb.measure_bits(work / "coded")["text_bytes"] == size_coded["text_bytes"],
          "graders' size script agrees with ours on the entropy-coded artifact")
    a = _restore(work / "plain", work / "restored_plain")
    b = _restore(work / "coded", work / "restored_coded")
    check(bool(a) and bool(b), "decompress.py exits 0 on both")
    if a and b:
        check(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
              f"restored checkpoints identical, all {len(a)} tensors bit-for-bit")


def test_defaults() -> None:
    print("\ncompress.py defaults:")
    spec = importlib.util.spec_from_file_location("compress_s02", _SUB / "compress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = (_SUB / "compress.py").read_text(encoding="utf-8")
    check(mod.ENTROPY_CODE is True and "entropy_code=ENTROPY_CODE and not args.no_entropy_code"
          in src, "Submission02 entropy-codes by default (it is what ships)")
    # Final 20% (2026-11-16): the defaults ARE the B2 build's config (rot_ecsq at W08 S02's
    # per-tensor bytes, no AWQ), so a default compress.py reproduces what was evaluated.
    d1 = json.loads((_SUB / "compression" / "techniques" / "gptqv2"
                     / "ecsq_eq_config.json").read_text(encoding="utf-8"))
    d2 = json.loads((_SUB / "compression" / "techniques" / "gptqv2"
                     / "default_config.json").read_text(encoding="utf-8"))
    # The submitted 20% (A2) calibrated GPTQ on A2's own traces; everything else is the B2 config.
    a2_calib = ("hf://advay333/23B1225-cs6013-traces@2b876efb90772b41ad46f7fb075296252ebc14f2/"
                "final_a2/calib/a2_calib_f153_c24k.jsonl")
    check(d2 == {**d1, "calibration": a2_calib} and d2["recipe"] == "recipes/a20_ecsq_eq.json"
          and d2["use_awq"] is False,
          "defaults = ecsq_eq_config.json with the A2 calibration (rot_ecsq recipe, AWQ off)")
    check(mod.HEAD_PENALTY.is_file() and "head_penalty_path=None if args.no_head_penalty" in src,
          "the head penalty is on by default (compression/head_penalty.json)")
    check(CompressConfig(model_name="m", checkpoint_path=None, output_path="o",
                         technique="rtn", technique_config_path="c").entropy_code is False,
          "CompressConfig defaults to off: only compress.py turns it on")


if __name__ == "__main__":
    test_coder()
    test_size()
    test_pricing()
    test_corruption()
    test_pack_copy()
    test_codecs()
    test_speed()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        test_pipeline(Path(d))
    test_defaults()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
