"""AWQ in Submission02: the codec, the scale search, and the technique end to end.

Four claims have to hold before this goes near a GPU:

1. THE CODEC ROUND-TRIPS. `affine_int_awq` is a new storage layout, so by the
   rule in CLAUDE_CONTEXT section 5 it ships in both registries with a
   round-trip test: the compression-side decode and the real decompression
   decoder agree bit for bit, and the decode is exactly affine_int / pre_scale.

2. THE SEARCH IS MEASURING WHAT WE STORE. It runs on a packing-free RTN for
   speed; that shortcut must be bit-identical to the codec, or the search picks
   a winner we then do not store.

3. AWQ CANNOT MAKE A TENSOR WORSE. alpha = 0 is s = 1 exactly, so the search
   is never worse than plain RTN, and the referee keeps plain GPTQv2 - exactly
   what Submission01 would have produced - as a candidate. On the objective,
   every tensor is at least as good as without AWQ, by construction.

4. IT HELPS WHERE AWQ SHOULD. With a few salient input channels, the search
   must beat plain RTN on the real output error, not only on its own score.

    python tests/test_awq.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

# The submission under test. Week01-Week06 are frozen and already submitted;
# the suite follows the tree being developed. The w4g64_mixed recipe the
# size and recipe tests pin against lives in tests/fixtures.
_SUB = Path(__file__).resolve().parents[1] / "Week08" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from compression.codecs import ENCODERS, affine_int, affine_int_awq  # noqa: E402
from compression.techniques.gptqv2 import awq  # noqa: E402
from compression.techniques.gptqv2.gptqv2 import (  # noqa: E402
    AsymmetricHessian, asymmetric_score, default_percdamp, gptqv2_quantize)
from decompression.codecs import DECODERS  # noqa: E402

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
    except Exception:  # noqa: BLE001 - the wrong exception type is a failure
        return False
    return False


def salient_problem(seed=0, rows=128, cols=256, n_batch=8, tokens=64, n_salient=4,
                    boost=20.0):
    """Activations where a few input channels are much larger than the rest -
    the structure AWQ exists for - and a quantised stream that differs from the
    full-precision one by a small systematic distortion, as in a real run."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols ** 0.5
    gain = torch.ones(cols)
    gain[torch.randperm(cols, generator=g)[:n_salient]] = boost
    distort = torch.randn(cols, cols, generator=g) / cols ** 0.5
    x_q = [(torch.randn(tokens, cols, generator=g) @ mix) * gain for _ in range(n_batch)]
    x_fp = [x + 0.05 * (x @ distort) for x in x_q]
    W = torch.randn(rows, cols, generator=g) * 0.02
    acc = AsymmetricHessian(cols, device="cpu")
    for a, b in zip(x_q, x_fp):
        acc.add(a, b)
    return W, x_q, x_fp, acc


def empirical(W_ref, W_q, x_q, x_fp):
    """Ground truth: mean squared distance from the original model's output."""
    total = count = 0
    for a, b in zip(x_q, x_fp):
        total += float((a @ W_q.t() - b @ W_ref.t()).pow(2).sum())
        count += a.shape[0]
    return total / count


# ---------------------------------------------------------------- 1. the codec
def test_codec_registered_and_mirrored():
    print("codec registration:")
    check("affine_int_awq" in ENCODERS and "affine_int_awq" in DECODERS,
          "affine_int_awq is in BOTH registries (section 5 rule)")
    e, d = ENCODERS["affine_int_awq"], DECODERS["affine_int_awq"]
    check(e.FIELDS == d.FIELDS and e.REQUIRED_PARAMS == d.REQUIRED_PARAMS
          and e.ALLOWED_DTYPES == d.ALLOWED_DTYPES,
          f"FIELDS, REQUIRED_PARAMS and ALLOWED_DTYPES mirror: {e.FIELDS}")


def test_codec_roundtrip():
    print("\ncodec round trip, encoder decode vs the real decoder:")
    torch.manual_seed(0)
    dec = DECODERS["affine_int_awq"]
    for bits, gs, cols in ((2, 64, 256), (3, 128, 256), (4, 64, 256), (8, 128, 256),
                           (4, 64, 200)):          # 200: exercises group padding
        W = torch.randn(64, cols) * 0.02
        s = affine_int_awq.as_stored(torch.rand(cols) * 3 + 0.25)
        t, p = affine_int_awq.encode_rtn(W, s, bits, gs)
        a = affine_int_awq.dequantize(t, p)
        b = dec.decode(t, p)
        base = affine_int.dequantize({k: t[k] for k in affine_int.FIELDS}, p)
        check(torch.equal(a, b) and torch.equal(b, base / s),
              f"int{bits} g{gs} cols {cols}: encoder == decoder == affine_int / pre_scale")

    # GPTQ output wrapped as an AWQ payload decodes the same way.
    W = torch.randn(64, 256) * 0.02
    s = affine_int_awq.as_stored(torch.rand(256) * 2 + 0.5)
    H = torch.eye(256) * 2
    t0, p0 = gptqv2_quantize(W * s, H, None, 4, 64)
    t, p = affine_int_awq.wrap(t0, p0, s)
    check(torch.equal(dec.decode(t, p), affine_int.dequantize(t0, p0) / s),
          "wrap() turns a GPTQ payload for W*s into one that decodes to W-space")


def test_codec_rejects():
    print("\ncodec rejects malformed payloads:")
    W = torch.randn(32, 128) * 0.02
    s = affine_int_awq.as_stored(torch.rand(128) + 0.5)
    t, p = affine_int_awq.encode_rtn(W, s, 4, 64)
    dec = DECODERS["affine_int_awq"]
    check(raises(lambda: dec.decode({**t, "pre_scale": t["pre_scale"][:-1]}, p)),
          "wrong-length pre_scale is rejected")
    check(raises(lambda: dec.decode({**t, "pre_scale": -t["pre_scale"]}, p)),
          "non-positive pre_scale is rejected")
    check(raises(lambda: dec.decode({k: v for k, v in t.items() if k != "pre_scale"}, p)),
          "missing pre_scale is rejected")
    check(raises(lambda: dec.decode({**t, "pre_scale": t["pre_scale"].float()}, p)),
          "pre_scale in the wrong dtype is rejected")
    t0, p0 = affine_int.encode_rtn(W, 4, 64)
    check(raises(lambda: affine_int_awq.wrap(t0, p0, torch.full((128,), 1.0001))),
          "wrap() refuses a pre_scale that float16 cannot hold exactly")


def test_as_stored():
    print("\nthe pre-scale is stored exactly as it was used:")
    s = torch.tensor([1e-6, 0.5, 1.2345678, 7.0, 1e6])
    st = affine_int_awq.as_stored(s)
    check(torch.equal(st, st.to(torch.float16).to(torch.float32)),
          "as_stored returns exactly float16-representable values")
    check(float(st.min()) >= affine_int_awq.PRE_SCALE_MIN * 0.999
          and float(st.max()) <= affine_int_awq.PRE_SCALE_MAX * 1.001,
          f"clamped into [{affine_int_awq.PRE_SCALE_MIN}, {affine_int_awq.PRE_SCALE_MAX}]")


# ---------------------------------------------------------------- 2. search = storage
def test_rtn_qdq_matches_codec():
    print("\nthe search's packing-free RTN is bit-identical to the codec:")
    torch.manual_seed(1)
    for bits, gs, cols in ((2, 64, 256), (3, 128, 256), (3, 64, 200), (4, 64, 256),
                           (8, 256, 512)):
        W = torch.randn(48, cols) * 0.02
        fast = awq.rtn_qdq(W, bits, gs)
        t, p = affine_int.encode_rtn(W, bits, gs)
        check(torch.equal(fast, affine_int.dequantize(t, p)),
              f"int{bits} g{gs} cols {cols}")


def test_search_winner_is_what_we_store():
    W, x_q, x_fp, acc = salient_problem()
    found = awq.search(W, acc.H, acc.dXXT, acc.absmean, 4, 64)
    t, p = affine_int_awq.encode_rtn(W, found["s"], 4, 64)
    stored = asymmetric_score(W, affine_int_awq.dequantize(t, p), acc.H, acc.dXXT)
    check(abs(stored - found["score"]) <= 1e-6 * max(abs(stored), 1.0),
          f"the search's best score {found['score']:.6f} is the score of the payload "
          f"actually stored ({stored:.6f})")


# ---------------------------------------------------------------- 3. never worse
def test_alpha_zero_is_identity():
    print("\nalpha = 0 is exactly no scaling:")
    a = torch.rand(256) * 5
    check(torch.equal(awq.scales_for(a, 0.0), torch.ones(256)), "s(0) == 1 exactly")
    W = torch.randn(32, 256) * 0.02
    t, p = affine_int_awq.encode_rtn(W, torch.ones(256), 4, 64)
    t0, p0 = affine_int.encode_rtn(W, 4, 64)
    check(torch.equal(affine_int_awq.dequantize(t, p), affine_int.dequantize(t0, p0)),
          "encoding with s = 1 reproduces plain affine_int bit for bit")


def test_search_never_worse_than_plain():
    for seed in range(4):
        W, _, _, acc = salient_problem(seed=seed, boost=1.0 if seed % 2 else 20.0)
        found = awq.search(W, acc.H, acc.dXXT, acc.absmean, 4, 64)
        check(found["score"] <= found["score_alpha0"],
              f"seed {seed} (salient {'no' if seed % 2 else 'yes'}): search "
              f"{found['score']:.5f} <= plain RTN {found['score_alpha0']:.5f}, "
              f"alpha {found['alpha']:.2f}")


def test_dead_channel():
    W, x_q, x_fp, acc = salient_problem()
    absmean = acc.absmean.clone()
    absmean[:5] = 0.0                      # never activated
    found = awq.search(W, acc.H, acc.dXXT, absmean, 4, 64)
    check(torch.isfinite(found["s"]).all() and bool((found["s"] > 0).all()),
          "dead channels (mean |x| = 0) give a finite, positive pre-scale")
    t, p = affine_int_awq.encode_rtn(W, found["s"], 4, 64)
    check(torch.isfinite(DECODERS["affine_int_awq"].decode(t, p)).all(),
          "and decode stays finite")


def test_transform_invariance():
    print("\nthe change of variables leaves the objective unchanged:")
    W, _, _, acc = salient_problem()
    s = awq.scales_for(acc.absmean, 0.5)
    Q = awq.rtn_qdq(W * s, 4, 64) / s
    Hs, Ds = awq.transform(acc.H, acc.dXXT, s)
    a = asymmetric_score(W, Q, acc.H, acc.dXXT)
    b = asymmetric_score(W * s, Q * s, Hs, Ds)
    check(abs(a - b) <= 1e-4 * max(abs(a), 1.0),
          f"score in W-space {a:.6f} == score in scaled space {b:.6f}")


# ---------------------------------------------------------------- 4. it helps
def test_awq_helps_on_salient_channels():
    print("\nAWQ where it should help - a few input channels 20x larger:")
    print(f"  {'bits':>5}{'gs':>5}{'alpha':>7}{'plain RTN':>12}{'RTN+AWQ':>12}"
          f"{'plain v2':>12}{'v2+AWQ':>12}")
    for bits, gs in ((3, 128), (4, 64)):
        W, x_q, x_fp, acc = salient_problem(seed=7)
        found = awq.search(W, acc.H, acc.dXXT, acc.absmean, bits, gs)
        s = found["s"]
        plain_rtn = awq.rtn_qdq(W, bits, gs)
        awq_rtn = awq.rtn_qdq(W * s, bits, gs) / s
        damp = default_percdamp(bits)
        t, p = gptqv2_quantize(W, acc.H, acc.dXXT, bits, gs, percdamp=damp)
        plain_v2 = affine_int.dequantize(t, p)
        Hs, Ds = awq.transform(acc.H, acc.dXXT, s)
        t, p = gptqv2_quantize(W * s, Hs, Ds, bits, gs, percdamp=damp)
        awq_v2 = affine_int.dequantize(t, p) / s
        e = {k: empirical(W, Q, x_q, x_fp) for k, Q in
             (("pr", plain_rtn), ("ar", awq_rtn), ("pv", plain_v2), ("av", awq_v2))}
        print(f"  {bits:>5}{gs:>5}{found['alpha']:>7.2f}{e['pr']:>12.6f}{e['ar']:>12.6f}"
              f"{e['pv']:>12.6f}{e['av']:>12.6f}")
        check(found["alpha"] > 0, f"int{bits} g{gs}: the search chooses a non-trivial scale")
        check(e["ar"] < e["pr"],
              f"int{bits} g{gs}: RTN+AWQ beats plain RTN on the REAL output error "
              f"({e['ar'] / e['pr']:.3f}x)")


def test_input_fields_forwarded():
    """Every GPTQv2Input field must be set by the real build_input AND by the
    tiny-model harness that overrides it. The harness once hand-listed the
    fields and silently dropped use_awq: an AWQ-configured test ran without AWQ
    and would have passed. Parsing both call sites makes a new field that is
    not forwarded a test failure instead."""
    import ast
    import dataclasses
    from compression.techniques.gptqv2.apply import GPTQv2Input

    print("\nevery GPTQv2Input field reaches the technique:")
    fields = {f.name for f in dataclasses.fields(GPTQv2Input)} - {"model", "eligible", "device"}
    for path in (_SUB / "compression" / "techniques" / "gptqv2" / "apply.py",
                 Path(__file__).resolve().parent / "test_gptqv2_technique.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        kws = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "GPTQv2Input":
                kws |= {k.arg for k in n.keywords}
        missing = sorted(fields - kws)
        check(not missing, f"{path.name}: forwards all {len(fields)} fields"
                           + (f"; MISSING {missing}" if missing else ""))


def test_validation_guard():
    """AWQ can win on the output while losing in weight space, and validation's
    tripwire is in weight space. The guard makes an AWQ candidate above
    AWQ_GUARD_FRACTION of its ceiling ineligible, so a 4B run cannot abort in
    validation because of AWQ. Checked both ways: with the real fraction every
    chosen AWQ tensor is under it, and with the guard shut AWQ is never chosen."""
    print("\nthe validation-safety guard:")
    import transformers
    from compression.utils.config import DEFAULT_ERROR_CEILINGS
    from compression.techniques.gptqv2.config import GPTQv2Config
    from compression.techniques.gptqv2.sequential import gptqv2_targets
    from test_gptqv2_technique import TinyGPTQv2, write_config
    from tiny_qwen import build_tiny_checkpoint

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")
        cfg = GPTQv2Config.from_json(write_config(work, use_awq=True, compare_v1=False,
                                                  tag="_guard"))

        def run():
            m = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
                str(base), dtype=torch.bfloat16)
            ref = {k: v.float().clone() for k, v in m.state_dict().items()}
            elig = tuple(k for k in ref if "visual" not in k and k != "lm_head.weight")
            tg = gptqv2_targets(m, cfg.load_recipe(), elig)
            return TinyGPTQv2().run(m, elig, cfg, "cpu"), tg, ref

        out, targets, ref = run()
        worst = 0.0
        for k in targets:
            e = out.entries[k]
            if e.codec != "affine_int_awq":
                continue
            w = ENCODERS[e.codec].dequantize(e.tensors, e.params)
            rel = float((w - ref[k]).norm() / ref[k].norm())
            worst = max(worst, rel / DEFAULT_ERROR_CEILINGS[f"int{e.params['bits']}"])
        check(worst <= awq.AWQ_GUARD_FRACTION + 1e-6,
              f"every tensor that took AWQ is within {awq.AWQ_GUARD_FRACTION:.0%} of its "
              f"ceiling (closest: {100 * worst:.1f}%)")

        saved = awq.AWQ_GUARD_FRACTION
        awq.AWQ_GUARD_FRACTION = 0.0            # nothing can pass
        try:
            out0, targets0, _ = run()
        finally:
            awq.AWQ_GUARD_FRACTION = saved
        diag = out0.diagnostics["per_tensor"]
        chosen = {diag[k]["chosen"] for k in targets0}
        check(not any(c.endswith("+awq") for c in chosen),
              f"guard shut: AWQ is never chosen ({sorted(chosen)})")
        rej = out0.diagnostics["summary"]["awq"]["guard_rejected_tensors"]
        check(rej > 0, f"guard shut: rejections are recorded ({rej} tensors)")


# ---------------------------------------------------------------- the technique
def test_technique_end_to_end():
    print("\nthe gptqv2 technique with use_awq on, tiny Qwen3.5, through the pipeline:")
    import transformers
    from compression.techniques import TECHNIQUES
    from compression.techniques.gptqv2.config import GPTQv2Config
    from compression.techniques.gptqv2.sequential import gptqv2_targets
    from decompression.restore import Restorer
    from test_gptqv2_technique import TinyGPTQv2, write_config
    from test_pipeline_tiny import TinyPipeline, make_config
    from tiny_qwen import build_tiny_checkpoint

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")

        # technique level
        cfg = GPTQv2Config.from_json(write_config(work, use_awq=True, compare_v1=False,
                                                  tag="_awq"))
        cfg.validate()
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            str(base), dtype=torch.bfloat16)
        eligible = tuple(k for k in model.state_dict()
                         if "visual" not in k and k != "lm_head.weight")
        targets = gptqv2_targets(model, cfg.load_recipe(), eligible)
        out = TinyGPTQv2().run(model, eligible, cfg, "cpu")
        diag = out.diagnostics["per_tensor"]

        check(set(out.entries) == set(eligible), f"{len(out.entries)} entries, one per name")
        chosen = {diag[k]["chosen"] for k in targets}
        check(chosen <= {"rtn", "gptqv2", "rtn+awq", "gptqv2+awq"},
              f"chosen candidates {sorted(chosen)}")
        worse = [k for k in targets
                 if "gptqv2" in diag[k]["scores"]
                 and diag[k]["scores"][diag[k]["chosen"]] > diag[k]["scores"]["gptqv2"]]
        check(not worse, f"no tensor is worse on the objective than plain GPTQv2 "
                         f"(the Submission01 answer): {len(worse)} regressions")
        codecs = {out.entries[k].codec for k in targets}
        awq_used = [k for k in targets if out.entries[k].codec == "affine_int_awq"]
        check(all(diag[k]["chosen"].endswith("+awq") for k in awq_used)
              and all(out.entries[k].codec == "affine_int" for k in targets
                      if not diag[k]["chosen"].endswith("+awq")),
              f"codec follows the choice: {len(awq_used)} affine_int_awq, "
              f"{len(targets) - len(awq_used)} affine_int ({sorted(codecs)})")
        sd = model.state_dict()
        mism = [k for k in targets
                if not torch.equal(sd[k], ENCODERS[out.entries[k].codec]
                                   .dequantize(out.entries[k].tensors, out.entries[k].params)
                                   .to(sd[k].dtype))]
        check(not mism, "live weights equal the decoded entries, so later layers "
                        "calibrate on what we ship")
        s = out.diagnostics["summary"]
        check("awq" in s and s["awq"]["tensors_with_awq_candidate"] >= 0,
              f"summary records what AWQ bought: {s.get('awq')}")

        # pipeline + decompress
        saved = TECHNIQUES["gptqv2"]
        TECHNIQUES["gptqv2"] = TinyGPTQv2
        try:
            pcfg = replace(make_config(work, base, "out_awq"), technique="gptqv2",
                           technique_config_path=str(write_config(
                               work, use_awq=True, compare_v1=False, tag="_awqp")))
            on_disk = TinyPipeline(pcfg).flow()
        finally:
            TECHNIQUES["gptqv2"] = saved
        meta = json.loads((work / "out_awq" / "compression_config.json")
                          .read_text(encoding="utf-8"))
        check(meta["technique"]["config"]["use_awq"] is True,
              "artifact metadata records use_awq true")
        check(meta["validation"]["compared_to_reference"] > 0 and on_disk["size_frac"] > 0,
              "validation passed against the BASE weights - no reference transform "
              "needed, because an AWQ tensor decodes to an approximation of W itself")

        Restorer("Qwen-3.5-4B", str(work / "out_awq"), str(work / "restored")).flow()
        from safetensors import safe_open
        restored = {}
        for f in sorted((work / "restored").glob("*.safetensors")):
            with safe_open(str(f), framework="pt", device="cpu") as h:
                for k in h.keys():
                    restored[k] = h.get_tensor(k)
        bad = []
        for name, e in meta["entries"].items():
            if e["codec"] != "affine_int_awq" or name not in restored:
                continue
            with safe_open(str(work / "out_awq" / "model.safetensors"), framework="pt",
                           device="cpu") as h:
                t = {f: h.get_tensor(f"{name}::{f}") for f in DECODERS[e["codec"]].FIELDS}
            want = DECODERS[e["codec"]].decode(t, e["params"]).to(restored[name].dtype)
            if not torch.equal(want, restored[name]):
                bad.append(name)
        n_awq = sum(e["codec"] == "affine_int_awq" for e in meta["entries"].values())
        check(not bad, f"decompress.py restores all {n_awq} affine_int_awq tensors to "
                       f"exactly W' / s, cast to the output dtype")


if __name__ == "__main__":
    test_codec_registered_and_mirrored()
    test_codec_roundtrip()
    test_codec_rejects()
    test_as_stored()
    test_rtn_qdq_matches_codec()
    test_search_winner_is_what_we_store()
    test_alpha_zero_is_identity()
    test_search_never_worse_than_plain()
    test_dead_channel()
    test_transform_invariance()
    test_awq_helps_on_salient_channels()
    test_input_fields_forwarded()
    test_validation_guard()
    test_technique_end_to_end()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
