"""rot_ecsq (Phase 2 step 2: rotation + per-row ECSQ on rANS), on CPU.

Checks:
  * the rotation is orthogonal, and the decoder's unrotate inverts it;
  * encode -> decode: the decoder rebuilds unrotate(codes x step) exactly, and the
    compressor's dequantize IS the decoder (bit-for-bit);
  * the GPTQv2 ECSQ kernel with dXXT=None equals tools/rd_codes.quantize(ECSQ) - the
    code E3 measured - plain and rate-aware;
  * real rANS bytes vs order-0 entropy on a long-tailed code alphabet (PROB_BITS);
  * choose_mult hits a target entropy; the side-bit estimate covers the real side data;
  * the GPTQv2 technique on a tiny Qwen3.5 with an ecsq recipe: every target is
    rot_ecsq, the live model holds exactly the decoded weights (what GPTQ's
    propagation pass used), the rate lands near the target;
  * full pipeline -> decompress.py's Restorer -> transformers load: finite logits
    close to the base model's.

    python tests/test_rot_ecsq.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SUB = ROOT / "Final" / "Compression_20" / "Submission01"
for p in (str(ROOT / "tools"), str(_SUB), str(Path(__file__).resolve().parent)):
    sys.path.insert(0, p)

import torch  # noqa: E402
import transformers  # noqa: E402

import rd_codes as R  # noqa: E402
from compression.codecs import ENCODERS, rot_ecsq as E  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from compression.techniques.gptqv2.config import GPTQv2Config  # noqa: E402
from compression.techniques.gptqv2.gptqv2 import gptqv2_ecsq  # noqa: E402
from decompression.codecs import DECODERS, rot_ecsq as D  # noqa: E402
from decompression.restore import Restorer  # noqa: E402
from test_gptqv2_technique import TinyGPTQv2  # noqa: E402
from test_pipeline_tiny import TinyPipeline, make_config  # noqa: E402
from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def correlated(rows, cols, seed=0, n=4096):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, cols, generator=g) * 0.02
    W[:, :3] *= 8                                            # a few outlier channels
    A = torch.randn(cols, cols, generator=g) / math.sqrt(cols)
    X = torch.randn(n, cols, generator=g) @ (torch.eye(cols) + 0.5 * A)
    X[:, :3] *= 5
    return W, 2 * X.T @ X / n


def test_rotation_and_roundtrip():
    print("rotation + codec round trip:")
    rot = E.Rotation(384, seed=3)                             # block 128 (384 = 3 x 128)
    I = torch.eye(384)
    Qt = rot.right(I)                                         # I Q^T
    check(rot.block == 128 and torch.allclose(Qt @ Qt.T, I, atol=1e-5), "Q orthogonal, block 128")
    W = torch.randn(40, 384)
    signs = D.unpack_signs(rot.packed_signs(), 384)
    check(torch.equal(signs, rot.signs), "signs survive bit packing")
    check(torch.allclose(D.unrotate(rot.weight(W), signs, rot.block), W, atol=1e-5),
          "decoder unrotate inverts the compressor's rotation")

    g = torch.Generator().manual_seed(1)
    codes = torch.distributions.Laplace(0.0, 2.0).sample((40, 384)).round().clamp(-30, 30)
    steps = E.steps_for(torch.randn(40, 384, generator=g), 0.3)
    t, p = E.encode_codes(codes, steps, rot, shape=(40, 384))
    want = D.unrotate(codes * steps, signs, rot.block)
    got = DECODERS[E.NAME].decode(t, p)
    check(torch.equal(got, want), "decode == unrotate(codes x fp16 step), exactly")
    check(torch.equal(ENCODERS[E.NAME].dequantize(t, p), got), "compressor dequantize == decoder")
    bad = dict(p, rans_n=p["rans_n"] - 1)
    try:
        DECODERS[E.NAME].decode(t, bad)
        check(False, "inconsistent metadata is rejected")
    except ValueError:
        check(True, "inconsistent metadata is rejected")


def test_kernel_matches_rd_codes():
    print("\nGPTQv2 ECSQ kernel vs tools/rd_codes (E3's code):")
    W, H = correlated(64, 256)
    rot = E.Rotation(256, seed=0)
    Wr, Hr = rot.weight(W), rot.square(H)
    for a in (0.3, 0.7):
        ref = R.quantize(Wr, Hr, R.ECSQ(a), percdamp=0.05)
        codes, steps = gptqv2_ecsq(Wr, Hr, None, a, alpha=0.0, percdamp=0.05)
        same = float((codes == ref["codes"].reshape(codes.shape).float()).float().mean())
        e_ref = R.rel_error(Wr, ref["Q"], Hr)
        e_new = R.rel_error(Wr, codes * steps, Hr)
        check(same > 0.995 and abs(e_new / e_ref - 1) < 0.01,
              f"alpha {a}: {same:.4f} of codes equal, rel error {e_new:.5f} vs {e_ref:.5f}")
    ref0 = R.quantize(Wr, Hr, R.ECSQ(0.5), percdamp=0.05)
    rate = R.rate_table(ref0["codes"])
    ref = R.quantize(Wr, Hr, R.ECSQ(0.5, 0.15, rate), percdamp=0.05)
    codes, steps = gptqv2_ecsq(Wr, Hr, None, 0.5, alpha=0.0, lam=0.15, rate=rate)
    same = float((codes == ref["codes"].reshape(codes.shape).float()).float().mean())
    check(same > 0.995 and E.entropy_bits(codes) < R.entropy_bits(ref0["codes"]),
          f"rate-aware: {same:.4f} of codes equal; entropy {E.entropy_bits(codes):.3f} < "
          f"plain {R.entropy_bits(ref0['codes']):.3f}")
    # Rotation leaves the loss unchanged: error in the rotated basis == original basis.
    Q = D.unrotate(codes * steps, rot.signs, rot.block)
    check(abs(R.rel_error(W, Q, H) / R.rel_error(Wr, codes * steps, Hr) - 1) < 1e-3,
          "error measured in the original basis == rotated basis")


def test_asymmetry_under_rotation():
    print("\nGPTQv2 asymmetry term on the rotated problem (drifted streams):")
    import test_gptqv2 as G
    for strength in (0.15, 0.30):
        W, x_q, x_fp = G.streams(3, "systematic", strength)
        acc = G.accumulate(x_q, x_fp)
        rot = E.Rotation(W.shape[1], seed=1)
        Wr, Hr, Dr = rot.weight(W), rot.square(acc.H), rot.square(acc.dXXT)
        mult, _ = E.mult_for_bpw(Wr, 3.0)
        err = {}
        for a in (0.0, 0.25):
            c, s = gptqv2_ecsq(Wr, Hr, Dr, mult, alpha=a)
            Q = D.unrotate(c * s, rot.signs, rot.block)
            err[a] = G.empirical_error(W, Q, x_q, x_fp)
        check(err[0.25] < err[0.0], f"strength {strength}: true error to the original model "
                                    f"{err[0.25]:.5f} (alpha 0.25) < {err[0.0]:.5f} (alpha 0), "
                                    f"{err[0.25] / err[0.0]:.4f}x")


def test_rate():
    print("\nrate: rANS bytes, step choice, side bits:")
    g = torch.Generator().manual_seed(2)
    Wr = torch.randn(1024, 2048, generator=g) * 0.02
    Wr[:, :8] += torch.randn(1024, 8, generator=g) * 0.2       # long tails
    rot = E.Rotation(2048, seed=0)
    for target in (2.0, 2.75, 3.5):
        mult = E.choose_mult(Wr, target)
        steps = E.steps_for(Wr, mult)
        codes = E.rtn_codes(Wr, steps)
        h = E.entropy_bits(codes)
        t, p = E.encode_codes(codes, steps, rot, shape=Wr.shape)
        code_bits = 8 * t["rans_words"].numel() / codes.numel()
        side = 8 * (E.stored_bytes(t) - t["rans_words"].numel()) / codes.numel()
        check(abs(h - target) < 0.01 and code_bits / h - 1 < 0.004
              and side <= E.side_bits_per_weight(*Wr.shape),
              f"target {target}: entropy {h:.4f}, rANS {code_bits:.4f} b/code "
              f"(+{100 * (code_bits / h - 1):.2f}%), side {side:.4f} <= est "
              f"{E.side_bits_per_weight(*Wr.shape):.4f}, symbols {p['offset']}..")


ECSQ_RECIPE = {**TINY_RECIPE, "name": "tiny_ecsq",
               "default": {"kind": "ecsq", "bpw": 4.0},
               "rules": [r for r in TINY_RECIPE["rules"]
                         if "down_proj" not in r["match"] and "embed" not in r["match"]]}


def tiny_cfg(work: Path, tag: str) -> Path:
    (work / "recipe_ecsq.json").write_text(json.dumps(ECSQ_RECIPE), encoding="utf-8")
    (work / "calib.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    p = work / f"gptqv2_ecsq{tag}.json"
    p.write_text(json.dumps({"name": "gptqv2", "recipe": "recipe_ecsq.json",
                             "calibration": "calib.jsonl", "calib_seqlen": 64,
                             "calib_min_len": 8, "blocksize": 16}), encoding="utf-8")
    return p


def test_technique(base: Path, work: Path, device: str = "cpu"):
    print(f"\nGPTQv2 technique with an ecsq recipe (tiny Qwen3.5, {device}):")
    cfg = GPTQv2Config.from_json(tiny_cfg(work, ""))
    cfg.validate()
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(base), dtype=torch.bfloat16)
    eligible = tuple(k for k in model.state_dict() if "visual" not in k and k != "lm_head.weight")
    out = TinyGPTQv2().run(model, eligible, cfg, device)
    diag = out.diagnostics["per_tensor"]
    ecsq = {k: e for k, e in out.entries.items() if e.codec == E.NAME and k in diag}
    check(len(ecsq) == len(diag) and len(ecsq) > 0,
          f"every GPTQv2 target is rot_ecsq ({len(ecsq)} of {len(diag)})")
    sd = model.state_dict()
    exact = all(torch.equal(DECODERS[E.NAME].decode(e.tensors, e.params).to(torch.bfloat16), sd[k])
                for k, e in ecsq.items())
    check(exact, "live model holds exactly the decoded weights (the propagation pass's input)")
    chosen = {d["chosen"] for d in diag.values()}
    bpw = [d["ecsq"]["bpw"] for d in diag.values()]
    passes = [len(d["ecsq"]["passes"]) for d in diag.values()]
    check(chosen <= {"rtn", "gptqv2"} and "gptqv2" in chosen, f"candidates chosen: {sorted(chosen)}")
    check(all(abs(b - 4.0) < 0.15 for b in bpw),
          f"rate near target 4.0 bpw on tiny tensors: {min(bpw):.3f}-{max(bpw):.3f} "
          f"(passes {min(passes)}-{max(passes)})")
    emb = out.entries["model.language_model.embed_tokens.weight"]
    check(emb.codec == E.NAME and emb.produced_by == "rtn", "non-target tensor: rot_ecsq by RTN")


def test_pipeline_and_restore(base: Path, work: Path):
    print("\npipeline -> Restorer -> transformers load:")
    saved = TECHNIQUES.get("gptqv2")
    TECHNIQUES["gptqv2"] = TinyGPTQv2
    try:
        cfg = replace(make_config(work, base, "out_ecsq"), technique="gptqv2",
                      technique_config_path=str(tiny_cfg(work, "_pipe")), entropy_code=True)
        TinyPipeline(cfg).flow()
    finally:
        TECHNIQUES["gptqv2"] = saved
    meta = json.loads((work / "out_ecsq" / "compression_config.json").read_text(encoding="utf-8"))
    codecs = {e["codec"] for e in meta["entries"].values()}
    check("rot_ecsq" in codecs and "ecsq" in meta["validation"]["rel_error_by_label"],
          f"artifact codecs {sorted(codecs)}; validation reports the ecsq label")
    Restorer("tiny", str(work / "out_ecsq"), str(work / "restored")).flow()
    m0 = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(base), dtype=torch.float32)
    m1 = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(work / "restored"),
                                                                      dtype=torch.float32)
    ids = torch.tensor([[3, 17, 99, 250, 7, 42, 400, 11, 5, 300]])
    with torch.no_grad():
        l0, l1 = m0(ids).logits, m1(ids).logits
    kl = torch.nn.functional.kl_div(l1.log_softmax(-1), l0.log_softmax(-1), log_target=True,
                                    reduction="batchmean").item() / ids.shape[1]
    check(torch.isfinite(l1).all() and kl < 0.05, f"restored model loads; KL to base {kl:.5f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_rotation_and_roundtrip()
    test_kernel_matches_rd_codes()
    test_asymmetry_under_rotation()
    test_rate()
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")
        test_technique(base, work)
        if torch.cuda.is_available():
            test_technique(base, work, "cuda")
        test_pipeline_and_restore(base, work)
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
