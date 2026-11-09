#!/usr/bin/env python3
"""E6: how should the tied embedding / output head be stored? Proxy KL vs bytes.

    python evaluation/embed_tiers.py --model <base dir> --cache artifacts/fin_p1_proxy_base.pt \\
        --code Final/Compression_20/Submission01 --keep_ids <keep_ids_usage_v2.json> \\
        --rank_from results/w07t_base_train_t1_s0of2.json ... --traces 24 \\
        --out results/fin_e6_embedding.json [--resume]

FINAL_PLAN.md E6. The head is 248,320 x 2560 = 636M parameters (15% of what the
graders count). W08 S02 keeps 62,334 rows (usage keep set) at int4 g64 and sends
every other row to ONE fill vector (the mean of the dropped rows). Leaders used
tiers instead: common rows at 6-8 bits, the rest at 1-2 bits. This tool changes
ONLY the head (everything else stays bf16, so the KL is the head's alone), scores
each layout with the proxy against the base cache, prices it in bytes, and
restores the head bit-exactly.

Row order for "top N": the keep set first, ordered by token frequency in
--rank_from traces (base completions on the TRAINING pools - never the HMMT
traces the proxy scores, so the ranking does not see the test tokens), then the
rest of the vocabulary by the same frequency.

Layouts (bits, group size; scales fp16 + packed zero points; row ids int32):
  current        top 62,334 int4 g64, rest = fill            (the shipped layout)
  drop_N         top N int4 g64, rest = fill                 (what dropping costs)
  tier_N_hiH_loL top N at H bits g64, the rest at L bits g128 (no fill at all)
  lrfill_r       top 62,334 int4 g64; dropped rows = rank-r SVD approximation
                 (int8 per-row A, fp16 B) instead of one shared fill
  lr_r_resL      rank-r SVD + the residual of EVERY row at L bits g128
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import proxy_kl as P  # noqa: E402
from sensitivity_sweep import load_rtn_qdq, select_traces  # noqa: E402

GRADER_DENOM_BYTES = 8.0585 * 2 ** 30


# ------------------------------------------------------------------ pricing
def int_bytes(rows: int, cols: int, bits: int, group: int) -> float:
    """affine_int: packed codes + fp16 scale + packed zero point per group."""
    groups = rows * -(-cols // group)
    return rows * cols * bits / 8 + groups * (2 + bits / 8)


def layout_bytes(spec: dict, V: int, d: int) -> float:
    k = spec["kind"]
    if k == "none":
        return V * d * 2.0
    if k == "drop":
        return int_bytes(spec["n"], d, 4, 64) + 4 * spec["n"] + 2 * d
    if k == "tier":
        return (int_bytes(spec["n"], d, spec["hi"], 64) + int_bytes(V - spec["n"], d, spec["lo"], 128)
                + 4 * spec["n"])
    if k == "lrfill":
        r, n = spec["r"], spec["n"]
        return int_bytes(n, d, 4, 64) + 4 * n + (V - n) * (r + 2) + r * d * 2
    if k == "lr_res":
        r = spec["r"]
        return V * (r + 2) + r * d * 2 + int_bytes(V, d, spec["lo"], 128)
    raise ValueError(k)


def default_layouts(keep_n: int) -> list[dict]:
    """keep_n = size of the shipped keep set (62,334 for keep_ids_usage_v2)."""
    L = [{"name": "none", "kind": "none"},
         {"name": "current", "kind": "drop", "n": keep_n}]
    for n in (17000, 25000, 50000):
        L.append({"name": f"drop_{n // 1000}k", "kind": "drop", "n": n})
    for n in (17000, 25000, 50000, keep_n):
        for hi in (6, 8):
            for lo in (1, 2):
                L.append({"name": f"tier_{n // 1000}k_hi{hi}_lo{lo}", "kind": "tier", "n": n,
                          "hi": hi, "lo": lo})
    for lo in (1, 2):
        L.append({"name": f"tier_{keep_n // 1000}k_hi4_lo{lo}", "kind": "tier", "n": keep_n,
                  "hi": 4, "lo": lo})
    for r in (32, 128):
        L.append({"name": f"lrfill_r{r}", "kind": "lrfill", "r": r, "n": keep_n})
    for r, lo in ((128, 1), (256, 1), (128, 2)):
        L.append({"name": f"lr_r{r}_res{lo}", "kind": "lr_res", "r": r, "lo": lo})
    return L


# ------------------------------------------------------------------ row order
def row_order(keep_ids: list[int], counts: Counter, V: int) -> list[int]:
    """Keep set by frequency (desc, then id), then the remaining rows the same way."""
    keep = set(keep_ids)
    key = lambda i: (-counts.get(i, 0), i)                      # noqa: E731
    return sorted(keep, key=key) + sorted((i for i in range(V) if i not in keep), key=key)


def token_counts(tokenizer_dir: str, results: list[str]) -> Counter:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    c: Counter = Counter()
    for p in results:
        for r in json.loads(Path(p).read_text(encoding="utf-8"))["records"]:
            if r.get("text"):
                c.update(tok(r["text"], add_special_tokens=False)["input_ids"])
    return c


# ------------------------------------------------------------------ layouts
@torch.no_grad()
def int8_rows(A: torch.Tensor) -> torch.Tensor:
    s = (A.abs().amax(1, keepdim=True) / 127).clamp(min=1e-12).half().float()
    return torch.round(A / s).clamp(-127, 127) * s


@torch.no_grad()
def lowrank(W: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Best rank-r factors (A int8 per row, B fp16) from the eigenvectors of W^T W."""
    evals, evecs = torch.linalg.eigh(W.T @ W)                  # ascending
    Vr = evecs[:, -min(r, W.shape[1]):].flip(1)                                  # [d, r]
    B = Vr.T.half().float()
    A = int8_rows(W @ Vr)
    return A, B


@torch.no_grad()
def build(W0: torch.Tensor, spec: dict, order: torch.Tensor, rtn_qdq) -> torch.Tensor:
    """The head as a decompressor would rebuild it (fp32)."""
    k = spec["kind"]
    W = W0.float()
    if k == "none":
        return W.clone()
    out = torch.empty_like(W)
    if k in ("drop", "lrfill"):
        n = spec["n"]
        top, rest = order[:n], order[n:]
        out[top] = rtn_qdq(W[top], 4, 64)
        if k == "drop":
            out[rest] = W[rest].mean(0).half().float()
        else:
            A, B = lowrank(W, spec["r"])
            out[rest] = A[rest] @ B
        return out
    if k == "tier":
        top, rest = order[:spec["n"]], order[spec["n"]:]
        out[top] = rtn_qdq(W[top], spec["hi"], 64)
        out[rest] = rtn_qdq(W[rest], spec["lo"], 128)
        return out
    if k == "lr_res":
        A, B = lowrank(W, spec["r"])
        L = A @ B
        return L + rtn_qdq(W - L, spec["lo"], 128)
    raise ValueError(k)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--code", required=True, help="submission folder providing awq.rtn_qdq")
    ap.add_argument("--keep_ids", required=True)
    ap.add_argument("--rank_from", nargs="+", required=True)
    ap.add_argument("--traces", type=int, default=24)
    ap.add_argument("--only", default=None, help="comma list of layout names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    # Everything here is inference; in-place edits of the head (a leaf parameter
    # that requires grad) are refused under autograd - that was the E6 crash.
    torch.set_grad_enabled(False)
    rtn_qdq = load_rtn_qdq(Path(a.code).resolve())
    out = Path(a.out)
    res = {"meta": {}, "layouts": {}}
    if a.resume and out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
    cache = torch.load(a.cache, weights_only=False)
    prep = select_traces(cache, a.traces, 0)
    model = P.load_model(a.model, a.device)
    Wp = model.lm_head.weight
    E = P.text_model(model).embed_tokens.weight
    V, d = Wp.shape
    keep = json.loads(Path(a.keep_ids).read_text(encoding="utf-8"))["ids"]
    layouts = default_layouts(len(keep))
    if a.only:
        layouts = [l for l in layouts if l["name"] in set(a.only.split(","))]
    counts = token_counts(a.model, a.rank_from)
    order = torch.tensor(row_order(keep, counts, V), device=a.device)
    W0 = Wp.detach().clone()
    cur = layout_bytes({"kind": "drop", "n": len(keep)}, V, d)
    res["meta"] = {"traces": len(prep["seqs"]), "rank_tokens": sum(counts.values()),
                   "keep_set_rank_coverage": sum(counts.get(i, 0) for i in keep) / max(1, sum(counts.values())),
                   "vocab": V, "hidden": d, "current_bytes": cur,
                   "pricing": "affine int: codes + fp16 scale + packed zero per group; row ids int32; "
                              "low-rank A int8/row + fp16 row scale, B fp16"}
    for j, spec in enumerate(layouts, 1):
        if spec["name"] in res["layouts"]:
            continue
        t0 = time.time()
        try:
            Wn = build(W0, spec, order, rtn_qdq).to(Wp.dtype)
            Wp.copy_(Wn)
            if E.data_ptr() != Wp.data_ptr():
                E.copy_(Wn)
            del Wn
            per = P.cand_pass(model, prep, cache, a.device)
        finally:
            Wp.copy_(W0)
            if E.data_ptr() != Wp.data_ptr():
                E.copy_(W0)
        s = P.summarise(per)
        b = layout_bytes(spec, V, d)
        res["layouts"][spec["name"]] = {
            "spec": spec, "bytes": b, "pct_of_grader_size": 100 * b / GRADER_DENOM_BYTES,
            "delta_pct_vs_current": 100 * (b - cur) / GRADER_DENOM_BYTES,
            "summary": s, "per_trace_kl": {k: v["kl"] for k, v in per.items()},
            "minutes": round((time.time() - t0) / 60, 2)}
        out.write_text(json.dumps(res) + "\n", encoding="utf-8")
        print(f"[e6] {j}/{len(layouts)} {spec['name']:<22} {b / 2 ** 20:8.1f} MiB "
              f"({100 * (b - cur) / GRADER_DENOM_BYTES:+.3f} pts vs current)  KL {s['kl']:.5f}  "
              f"kl_last256 {s['kl_last256']:.5f}  {res['layouts'][spec['name']]['minutes']} min",
              flush=True)
    rows = sorted(res["layouts"].values(), key=lambda r: r["bytes"])
    md = ["# E6 embedding layouts: head-only proxy KL vs bytes", "",
          f"{res['meta']['traces']} HMMT base traces; everything except the head is bf16. "
          f"'pts' = percentage points of the graders' 8.0585 GiB; current layout = "
          f"{cur / 2 ** 20:.1f} MiB.", "",
          "| layout | MiB | pts vs current | KL | kl_last256 | agree | lq(</think>) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["summary"]
        md.append(f"| {r['spec']['name']} | {r['bytes'] / 2 ** 20:.1f} | {r['delta_pct_vs_current']:+.3f} | "
                  f"{s['kl']:.5f} | {s['kl_last256']:.5f} | {s['agree']:.4f} | "
                  f"{(s['lq_think_end'] or 0):+.3f} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
