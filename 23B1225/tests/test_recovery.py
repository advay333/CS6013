"""10% recovery on a tiny Qwen3.5: train.py --mode recover -> tools/apply_recovery.py -> decompress.

Checks:
  * recover mode at init is the restored model exactly (row scales 1, norms as loaded); only row
    scales and norms (+ the optional LoRA) are trainable; training lowers the loss;
  * `artifact`: the artifact keeps its byte count; rot_ecsq steps = fp16(steps * g), norms replaced;
    Final/Compression_10's own Restorer restores it; the restored linears are g * W (to fp16/bf16
    rounding) and its logits match the trained in-memory model;
  * `artifact` refuses a LoRA (no stored format) and an artifact that already has a penalty;
  * `dense` merges row scale + LoRA: logits match the trained in-memory model;
  * `penalty`: u fitted on the recovered model with the submission's own code; metadata size =
    measured from disk; the Restorer writes the untied, penalised head.

    python tests/test_recovery.py
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB10 = ROOT / "Final" / "Compression_10" / "Submission01"
for p in (str(ROOT / "tools"), str(ROOT / "training"), str(ROOT / "evaluation"), str(SUB10),
          str(Path(__file__).resolve().parent)):
    sys.path.insert(0, p)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

import apply_recovery as AR  # noqa: E402
import train as T  # noqa: E402
import proxy_kl as P  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from compression.utils import size_check  # noqa: E402
from decompression.restore import Restorer  # noqa: E402
from test_gptqv2_technique import TinyGPTQv2  # noqa: E402
from test_pipeline_tiny import TinyPipeline, make_config  # noqa: E402
from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint  # noqa: E402

FAIL = 0
THINK, IM = 498, 499


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def prep(n=4, seed=0) -> dict:
    rng = random.Random(seed)
    seqs = []
    for i in range(n):
        start = rng.randint(5, 12)
        comp = [rng.randrange(0, 497) for _ in range(rng.randint(20, 40))] + [THINK, IM]
        seqs.append({"key": f"q{i}#0", "qid": f"q{i}", "ids": [rng.randrange(0, 497) for _ in range(start)] + comp,
                     "start": start})
    return {"seqs": seqs, "special": {"think_end": THINK, "im_end": IM}}


def args(model, **kw):
    base = ["--model", str(model), "--device", "cpu", "--warmup", "1", "--chunk", "7"]
    for k, v in kw.items():
        base += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return T.parse(base)


def logits(model, ids):
    with torch.no_grad():
        h = P.text_model(model)(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        return (h @ model.lm_head.weight.T).float()


def keys_of(d: Path) -> dict:
    out = {}
    for f in d.glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            out.update({k: h.get_tensor(k) for k in h.keys()})
    return out


def compress(work: Path, base: Path) -> Path:
    rec = {**TINY_RECIPE, "name": "tiny_ecsq_rec", "default": {"kind": "ecsq", "bpw": 3.0},
           "rules": [r for r in TINY_RECIPE["rules"] if "down_proj" not in r["match"] and "embed" not in r["match"]]}
    (work / "recipe_rec.json").write_text(json.dumps(rec), encoding="utf-8")
    (work / "calib.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    (work / "cfg_rec.json").write_text(json.dumps({"name": "gptqv2", "recipe": "recipe_rec.json", "calibration": "calib.jsonl",
                                               "calib_seqlen": 64, "calib_min_len": 8, "blocksize": 16}),
                                   encoding="utf-8")
    saved = TECHNIQUES.get("gptqv2")
    TECHNIQUES["gptqv2"] = TinyGPTQv2
    try:
        cfg = replace(make_config(work, base, "art"), technique="gptqv2",
                      technique_config_path=str(work / "cfg_rec.json"), entropy_code=True)
        TinyPipeline(cfg).flow()
    finally:
        TECHNIQUES["gptqv2"] = saved
    return work / "art"


def main(work: Path) -> None:
    base = build_tiny_checkpoint(work / "base")
    art = compress(work, base)
    Restorer("tiny", str(art), str(work / "R")).flow()
    R = work / "R"
    pp = work / "prep.pt"
    torch.save(prep(), pp)
    ids = prep()["seqs"][0]["ids"]

    print("recover mode:")
    a = args(R, mode="recover", seqs=pp, loss="sft", recover_extra=True)
    m0 = P.load_model(str(R), "cpu")
    l0 = logits(m0, ids)
    m1 = P.load_model(str(R), "cpu")
    tr = T.setup_trainable(m1, a)
    kinds = {"norm" if k.endswith("norm.weight") else "row_scale" if k.endswith(".row_scale") else "extra"
             for k in tr}
    n_extra = sum(1 for k in tr if k.endswith(T.EXTRA_SUFFIXES))
    check(kinds == {"row_scale", "norm", "extra"} and n_extra == 5 * 3,
          f"trainable kinds {sorted(kinds)} ({len(tr)} tensors; {n_extra} raw DeltaNet tensors)")
    n_lin = sum(1 for k in tr if k.endswith(".row_scale"))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        l1 = logits(m1, ids)
    check(torch.allclose(l0, l1, atol=2e-2, rtol=0), f"init == restored model (max |dlogit| {float((l0 - l1).abs().max()):.2e})")

    info = T.run(args(R, mode="recover", seqs=pp, loss="sft", recover_extra=True, lr=3e-2, epochs=5, tokens_per_step=60,
                      save_every=0, out_dir=work / "run", run="rec"))
    h = info["history"]
    check(h[-1]["ce"] < h[0]["ce"] * 0.97, f"recover lowers ce {h[0]['ce']:.4f} -> {h[-1]['ce']:.4f}")
    fin = work / "run" / "final"
    trained = {k: v for k, v in AR.load_trained(fin)[0].items()}
    g_all = torch.cat([v for k, v in trained.items() if k.endswith("row_scale")])
    check(float((g_all - 1).abs().max()) > 1e-3, f"row scales moved (max |g-1| {float((g_all - 1).abs().max()):.4f})")

    # the trained model in memory = restored + trained tensors
    mt = P.load_model(str(R), "cpu")
    params = T.setup_trainable(mt, a)
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(trained[k].to(p.dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lt = logits(mt, ids)

    print("\n`artifact`: steps * g, norms, same bytes, restore:")
    before = AR.nbytes(AR.read_artifact(art)[0])
    rec = AR.apply_artifact(art, fin, work / "art2")
    t2, meta2 = AR.read_artifact(work / "art2")
    check(AR.nbytes(t2) == before and rec["row_scaled"] == n_lin,
          f"bytes unchanged ({before:,}); {rec['row_scaled']} linears rescaled "
          f"({rec['rot_ecsq_entries']} of them rot_ecsq)")
    t1, meta1 = AR.read_artifact(art)
    names = [k[: -len(".row_scale")] + ".weight" for k in trained if k.endswith(".row_scale")]
    name = next(n for n in names if meta1["entries"][n]["codec"] == "rot_ecsq")
    exp = (t1[f"{name}::steps"].float() * trained[name[: -len(".weight")] + ".row_scale"]).half()
    check(torch.equal(t2[f"{name}::steps"], exp), f"{name.split('layers.')[1]}: steps = fp16(steps * g)")
    nname = next(k for k in trained if k.endswith("norm.weight"))
    check(torch.equal(t2[f"{nname}::w"], trained[nname].to(t1[f"{nname}::w"].dtype)), "norm replaced in its stored dtype")
    ename = next(k for k in trained if k.endswith(".linear_attn.A_log"))
    check(torch.equal(t2[f"{ename}::w"], trained[ename].to(t1[f"{ename}::w"].dtype)) and t2[f"{ename}::w"].dtype == torch.float32,
          "raw DeltaNet tensor (A_log) replaced, still fp32")
    check("recovery" in meta2 and size_check.measure_dir(work / "art2")["text_bytes"] == meta2["size"]["text_bytes"],
          "metadata: recovery block; size = measured from disk")
    Restorer("tiny", str(work / "art2"), str(work / "R2")).flow()
    k0, k2 = keys_of(R), keys_of(work / "R2")
    g = trained[name[: -len(".weight")] + ".row_scale"].float()
    rel = float((k2[name].float() - g[:, None] * k0[name].float()).norm() / k0[name].float().norm())
    check(rel < 5e-3, f"restored linear = g * W (rel diff {rel:.2e})")
    m2 = P.load_model(str(work / "R2"), "cpu")
    l2 = logits(m2, ids)
    d2, dt = float((l2 - lt).abs().max()), float((lt - l0).abs().max())
    check(d2 < 0.25 * max(dt, 1e-6) or d2 < 2e-2, f"restored-from-artifact logits = trained model "
          f"(max diff {d2:.2e}; training moved them {dt:.2e})")

    print("\nrefusals:")
    info_l = T.run(args(R, mode="recover", seqs=pp, loss="sft", lr=3e-2, epochs=2, tokens_per_step=60,
                        save_every=0, out_dir=work / "run_l", run="recl", recover_lora_rank=2))
    try:
        AR.apply_artifact(art, work / "run_l" / "final", work / "art_bad")
        check(False, "a LoRA run is refused by `artifact`")
    except SystemExit as e:
        check("LoRA" in str(e), "a LoRA run is refused by `artifact`")
    check(info_l["trainable_params"] > info["trainable_params"], "LoRA run has the adapter's parameters too")

    print("\n`dense` (row scale + LoRA merged):")
    AR.apply_dense(R, work / "run_l" / "final", work / "D")
    al = args(R, mode="recover", seqs=pp, loss="sft", recover_lora_rank=2)
    ml = P.load_model(str(R), "cpu")
    pl = T.setup_trainable(ml, al)
    trl = AR.load_trained(work / "run_l" / "final")[0]
    with torch.no_grad():
        for k, p in pl.items():
            p.copy_(trl[k].to(p.dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ll = logits(ml, ids)
    lD = logits(P.load_model(str(work / "D"), "cpu"), ids)
    dl = float((lD - ll).abs().max())
    check(dl < 0.25 * max(float((ll - l0).abs().max()), 1e-6) or dl < 2e-2, f"dense logits = trained model (max diff {dl:.2e})")

    print("\n`penalty` on the recovered model:")
    hp = work / "hp.json"
    hp.write_text(json.dumps({"tokens": {"17": -3.0, "99": -3.0}, "calibration": "unused", "n_seqs": 4,
                              "seq_len": 128, "max_std": 50.0}), encoding="utf-8")
    gsq = torch.Generator().manual_seed(0)
    seqs = [(torch.randint(2, 497, (120,), generator=gsq).tolist(), 10) for _ in range(4)]
    meta_hp = AR.apply_penalty(work / "art2", work / "R2", hp, SUB10, work / "art3", device="cpu", seqs=seqs)
    m3 = json.loads((work / "art3" / "compression_config.json").read_text(encoding="utf-8"))
    check(m3["head_penalty"]["tokens"] == [17, 99] and "recovery" in m3, "penalty block + recovery block")
    check(size_check.measure_dir(work / "art3")["text_bytes"] == m3["size"]["text_bytes"],
          "metadata size includes u (= measured from disk)")
    Restorer("tiny", str(work / "art3"), str(work / "R3")).flow()
    c3 = json.loads((work / "R3" / "config.json").read_text(encoding="utf-8"))
    k3 = keys_of(work / "R3")
    head = k3.get("lm_head.weight")
    emb = k3.get("model.language_model.embed_tokens.weight")
    diff_rows = sorted(set(torch.nonzero((head.float() - emb.float()).abs().sum(1) > 0).flatten().tolist())) \
        if head is not None else None
    check(c3.get("tie_word_embeddings") is False and diff_rows == [17, 99],
          f"restored head untied, differs from the embedding at exactly {diff_rows}")
    try:
        AR.apply_artifact(work / "art3", fin, work / "art_bad2")
        check(False, "an artifact with a penalty is refused by `artifact`")
    except SystemExit:
        check(True, "an artifact with a penalty is refused by `artifact`")
    del meta_hp


if __name__ == "__main__":
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
