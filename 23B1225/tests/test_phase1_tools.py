"""Phase 1 batch tools on CPU: E8 think_budget, E6 embed_tiers, E7 fisher_alloc,
E3 rate_distortion (runner; the codes themselves are in test_rd_codes.py).

Checks:
  * E8: a sample that closed its thinking inside the budget is left alone; one
    that did not is cut at exactly C tokens (end-of-turn stripped); the report's
    accuracy / forced share / paired delta are right on a hand-made case;
  * E6: the "current" layout rebuilt by embed_tiers equals the shipped
    affine_int_rows codec's decode, and its byte price equals the codec's
    stored bytes; tier / low-rank layouts behave (more bits -> less error,
    rank-d low rank is exact); row order puts the keep set first by frequency;
  * E7: the knapsack matches brute force and respects the budget; tile scores
    shrink with bits; the whole tool runs on a tiny Qwen3.5 (Fisher by
    backprop, allocations at equal bytes, proxy scoring, weights restored);
  * E3: the runner's Hessian capture equals X^T X / n from a manual forward,
    and run_tensor + summarise produce ranked codes per family.

    python tests/test_phase1_tools.py
"""

from __future__ import annotations

import itertools
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("tools", "evaluation", "tests", "Final/Compression_20/Submission01"):
    sys.path.insert(0, str(ROOT / p))

import torch  # noqa: E402

import embed_tiers as E6  # noqa: E402
import fisher_alloc as E7  # noqa: E402
import proxy_kl as P  # noqa: E402
import rate_distortion as E3  # noqa: E402
import rd_codes as R  # noqa: E402
import think_budget as E8  # noqa: E402
from compression.codecs import affine_int, affine_int_rows  # noqa: E402
from compression.techniques.gptqv2.awq import rtn_qdq  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

FAIL = 0
THINK, IM = 500, 501


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


# ------------------------------------------------------------------ E8
def test_think_budget():
    comp = list(range(10)) + [THINK] + [20, 21] + [IM, 198]     # </think> at index 10
    check(E8.plan(comp, THINK, IM, 16) == ("natural", None), "closed inside the budget: untouched")
    check(E8.plan(comp, THINK, IM, 10) == ("forced", list(range(10))),
          "closed exactly AT the budget: forced, cut at 10")
    trunc = list(range(40))
    check(E8.plan(trunc, THINK, IM, 16) == ("forced", list(range(16))), "never closed: cut at 16")
    check(E8.strip_end(comp, IM) == comp[:-2], "end of turn stripped")
    check(E8.think_tokens(comp, THINK) == 10, "think tokens = index of </think>")
    base = {("a", 0): {"correct": True, "truncated": False}, ("a", 1): {"correct": False, "truncated": True},
            ("b", 0): {"correct": False, "truncated": True}, ("b", 1): {"correct": False, "truncated": True}}
    recs = [{"qid": "a", "sample": 0, "cap": 8, "mode": "natural", "correct": True, "think_tokens": 5},
            {"qid": "a", "sample": 1, "cap": 8, "mode": "forced", "correct": True, "think_tokens": 8,
             "answer_tokens": 50, "pred": "1"},
            {"qid": "b", "sample": 0, "cap": 8, "mode": "forced", "correct": True, "think_tokens": 8,
             "answer_tokens": 60, "pred": "2"},
            {"qid": "b", "sample": 1, "cap": 8, "mode": "forced", "correct": False, "think_tokens": 8,
             "answer_tokens": 70, "pred": None}]
    rep = E8.report(recs, base, [8, 16], {"a": {"holdout": True}, "b": {"holdout": False}})
    c = rep["caps"]["8"]
    check(abs(c["accuracy"] - 0.75) < 1e-9 and abs(rep["original_32k"]["accuracy"] - 0.25) < 1e-9,
          "report accuracy 0.75 at cap vs 0.25 original")
    check(abs(c["delta_vs_32k"] - 0.5) < 1e-9, "paired delta = mean over problems (+0.5, +0.5)")
    check(abs(c["forced_share"] - 0.75) < 1e-9 and abs(c["acc_forced"] - 2 / 3) < 1e-9,
          "forced share 0.75, forced accuracy 2/3")
    check(abs(c["forced_parse_rate"] - 2 / 3) < 1e-9 and c["holdout_accuracy"] == 1.0,
          "forced parse rate, holdout split")
    check("incomplete" in rep["caps"]["16"], "a cap with missing records is reported incomplete")


# ------------------------------------------------------------------ E6
def test_embed_tiers():
    g = torch.Generator().manual_seed(0)
    V, d = 300, 128
    W = torch.randn(V, d, generator=g) * 0.02
    keep = sorted(random.Random(0).sample(range(V), 100))
    counts = Counter({i: V - i for i in range(V)})                # lower id = more frequent
    order = E6.row_order(keep, counts, V)
    check(sorted(order[:100]) == keep and order[:3] == keep[:3] and sorted(order) == list(range(V)),
          "row order: keep set first, by frequency; a permutation")
    ot = torch.tensor(order)
    got = E6.build(W, {"kind": "drop", "n": 100}, ot, rtn_qdq)
    t, prm = affine_int_rows.encode_rtn_rows(W, 4, 64, keep)
    ref = t["fill"].float().expand(V, d).clone()
    sub = {k: v for k, v in t.items() if k not in ("row_ids", "fill")}
    ref[t["row_ids"].long()] = affine_int.dequantize(sub, {**prm, "shape": [100, d]})
    check((got - ref).abs().max().item() < 1e-6, "current layout == affine_int_rows decode")
    stored = sum(v.numel() * v.element_size() for v in t.values())
    priced = E6.layout_bytes({"kind": "drop", "n": 100}, V, d)
    check(abs(stored - priced) < 1e-6 * priced + 64, f"price {priced:.0f} B == codec bytes {stored} B")
    errs = [((E6.build(W, {"kind": "tier", "n": 100, "hi": hi, "lo": lo}, ot, rtn_qdq) - W) ** 2).sum()
            for hi, lo in ((6, 1), (8, 2))]
    check(errs[1] < errs[0], "tier: more bits -> less error")
    lr = E6.build(W, {"kind": "lr_res", "r": d, "lo": 1}, ot, rtn_qdq)
    A, B = E6.lowrank(W, d)
    rel = (((A @ B) - W).norm() / W.norm()).item()
    check(rel < 0.01, f"rank-d low rank exact up to int8 A / fp16 B rounding (rel err {rel:.4f})")
    check(((lr - W) ** 2).sum() < errs[0], "low rank + 1-bit residual beats tier 6/1 here")
    check(len({l["name"] for l in E6.default_layouts(62334)}) == len(E6.default_layouts(62334)),
          "layout names unique")


# ------------------------------------------------------------------ E7
def test_knapsack():
    rng = random.Random(0)
    for trial in range(20):
        units = []
        for _ in range(6):
            c = sorted(rng.uniform(1, 10) for _ in range(3))
            l = sorted((rng.uniform(0, 5) for _ in range(3)), reverse=True)
            units.append({"loss": dict(zip((2, 3, 4), l)), "cost": dict(zip((2, 3, 4), c))})
        budget = sum(u["cost"][3] for u in units)
        ch = E7.knapsack(units, budget, (2, 3, 4))
        cost = sum(units[i]["cost"][b] for i, b in ch.items())
        loss = sum(units[i]["loss"][b] for i, b in ch.items())
        best = min(sum(u["loss"][b] for u, b in zip(units, combo))
                   for combo in itertools.product((2, 3, 4), repeat=6)
                   if sum(u["cost"][b] for u, b in zip(units, combo)) <= budget)
        if cost > budget + 1e-9 or loss > best * 1.15 + 1e-9:
            check(False, f"knapsack trial {trial}: cost {cost:.2f}/{budget:.2f}, loss {loss:.3f} vs {best:.3f}")
            return
    check(True, "knapsack within budget and within 15% of brute force on 20 random cases")


def tiny_prep(n=4, seed=0):
    rng = random.Random(seed)
    seqs = []
    for i in range(n):
        start = rng.randint(5, 12)
        comp = [rng.randrange(0, 499) for _ in range(rng.randint(30, 60))]
        comp.insert(rng.randint(10, len(comp) - 2), THINK)
        seqs.append({"key": f"q{i}#0", "qid": f"q{i}",
                     "ids": [rng.randrange(0, 499) for _ in range(start)] + comp + [IM], "start": start})
    return {"seqs": seqs, "special": {"think_end": THINK, "im_end": IM}}


def test_fisher_tool(ck: Path, d: Path):
    model = P.load_model(str(ck), "cpu")
    prep = tiny_prep()
    cache = P.base_pass(model, prep, "cpu", k=16)
    cache["seqs"] = prep
    torch.save(cache, d / "cache.pt")
    names = E7.target_names(model)
    check(len(names) > 0 and all("language_model" in n for n in names),
          f"{len(names)} decoder linear targets, language model only")
    before = {n: p.detach().clone() for n, p in model.named_parameters() if n in names}
    F = E7.fisher(model, names, prep, 4, 64, "cpu")
    check(all(F[n].shape == before[n].shape and F[n].sum() > 0 for n in names), "Fisher non-zero per tensor")
    assign = {n: [3] * -(-before[n].shape[0] // E7.TILE) for n in names}
    saved = E7.apply_assignment(model, assign, rtn_qdq)
    params = dict(model.named_parameters())
    changed = any(not torch.equal(params[n], before[n]) for n in names)
    with torch.no_grad():
        for n, w in saved.items():
            params[n].copy_(w)
    check(changed and all(torch.equal(params[n], before[n]) for n in names),
          "apply_assignment quantises, and the saved copies restore bit-exactly")
    sc = E7.tile_scores(before[names[0]], F[names[0]], rtn_qdq)
    check(sc[2].sum() > sc[3].sum() > sc[4].sum(), "tile scores fall with bits")
    rec = {"default": {"kind": "int", "bits": 3, "group_size": 128},
           "rules": [{"match": "*mlp.down_proj.weight", "scheme": {"kind": "int", "bits": 4, "group_size": 128}}]}
    (d / "recipe.json").write_text(json.dumps(rec))
    out = d / "e7.json"
    sys.argv = ["fisher_alloc", "--model", str(ck), "--cache", str(d / "cache.pt"),
                "--code", str(ROOT / "Final/Compression_20/Submission01"), "--recipe", str(d / "recipe.json"),
                "--fisher_seqs", "4", "--fisher_len", "64", "--traces", "0", "--device", "cpu",
                "--out", str(out)]
    E7.main()
    r = json.loads(out.read_text())
    al = r["allocations"]
    budget = r["meta"]["budget_bytes"]
    check(all(a["bytes"] <= budget + 1e-6 for k, a in al.items()), "every allocation within the budget")
    check(al["fisher_tile_b234"]["pred_fisher_loss"] <= al["fisher_band_b34"]["pred_fisher_loss"] + 1e-12,
          "finer + wider menu never predicts a worse Fisher loss")
    check(al["sweep_band"]["summary"]["kl"] > 0 and al["flat_int3"]["bytes"] < budget,
          "proxy KL measured; flat int3 cheaper than the budget")


# ------------------------------------------------------------------ E3
def test_rd_runner(ck: Path):
    model = P.load_model(str(ck), "cpu")
    prep = tiny_prep()
    name = "layers.0.mlp.gate_proj"
    H = E3.capture_hessians(model, [name], prep, 2, 30, "cpu")[name]
    tm = P.text_model(model)
    xs = []
    h = tm.get_submodule(name).register_forward_pre_hook(lambda m, a: xs.append(a[0].reshape(-1, a[0].shape[-1]).float()))
    with torch.no_grad():
        for s in prep["seqs"][:2]:
            tm(input_ids=torch.tensor([s["ids"][-30:]]), use_cache=False)
    h.remove()
    X = torch.cat(xs)
    check(torch.allclose(H, X.T @ X / X.shape[0], rtol=1e-4, atol=1e-6), "Hessian capture == X^T X / n")
    g = torch.Generator().manual_seed(0)
    X = torch.randn(1024, 256, generator=g)
    Hs = X.T @ X / 1024
    W = torch.randn(64, 256, generator=g) * 0.02
    cfgs = [c for c in E3.configs() if c["name"] in
            ("gptq_int2", "gptq_int3", "gptq_int4", "had_gptq_int3", "ecsq_a1.0", "ecsq_a0.6",
             "had_ecsq_a0.6", "had_ecsq_rd_a0.6", "vq2_k64", "vq2_k256", "nf3", "rtn_int3")]
    out = E3.run_tensor(W, Hs, cfgs, 0.05, seed=0)
    check(all("rel_err" in v for v in out.values()) and "had_ecsq_rd_a0.6" in out,
          f"run_tensor: {len(out)} configs incl. the rate-aware one")
    check(out["gptq_int3"]["rel_err"] < out["rtn_int3"]["rel_err"], "GPTQ beats RTN on a real-ish H")
    res = {"tensors": {"layers.4.mlp.gate_proj": {"configs": out}}}
    summ = E3.summarise(res)
    ranked = summ["mlp.gate_proj"]["bpw_entropy"].get("3.0")
    check(bool(ranked) and ranked == sorted(ranked, key=lambda kv: kv[1]),
          f"summary ranks codes at 3.0 bpw ({[c for c, _ in ranked]})")


def test_embed_main(ck: Path, d: Path):
    """The whole E6 tool on the tiny model (the MoLab crash was in main's in-place head edit)."""
    model = P.load_model(str(ck), "cpu")
    prep = tiny_prep(seed=1)
    cache = P.base_pass(model, prep, "cpu", k=16)
    cache["seqs"] = prep
    torch.save(cache, d / "cache6.pt")
    W0 = model.lm_head.weight.detach().clone()
    V = W0.shape[0]
    (d / "keep.json").write_text(json.dumps({"ids": list(range(0, V, 2))}))
    out = d / "e6.json"
    orig = E6.token_counts
    E6.token_counts = lambda tok, res: Counter({i: V - i for i in range(V)})   # no tokenizer in tiny ck
    try:
        sys.argv = ["embed_tiers", "--model", str(ck), "--cache", str(d / "cache6.pt"),
                    "--code", str(ROOT / "Final/Compression_20/Submission01"), "--keep_ids", str(d / "keep.json"),
                    "--rank_from", "unused", "--traces", "0", "--device", "cpu", "--out", str(out),
                    "--only", "none,current,tier_0k_hi4_lo1,lrfill_r32,lr_r128_res2"]
        E6.main()
    finally:
        E6.token_counts = orig
        torch.set_grad_enabled(True)
    r = json.loads(out.read_text())["layouts"]
    check(set(r) == {"none", "current", "tier_0k_hi4_lo1", "lrfill_r32", "lr_r128_res2"},
          f"E6 main ran {len(r)} layouts on the tiny model")
    check(r["none"]["summary"]["kl"] < 1e-6 < r["current"]["summary"]["kl"],
          f"bf16 head KL ~0 ({r['none']['summary']['kl']:.2e}); current layout > 0")


def test_all():
    test_think_budget()
    test_embed_tiers()
    test_knapsack()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ck = build_tiny_checkpoint(d / "tiny", seed=0)
        test_embed_main(ck, d)
        test_fisher_tool(ck, d)
        test_rd_runner(ck)


if __name__ == "__main__":
    test_all()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
