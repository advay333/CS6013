#!/usr/bin/env python3
"""Figures that explain the 10% path (and the size layout of both targets), from committed results.

    python tools/make_final10_explain_plots.py --headers <dir with hdr_*.json>
        -> results/plots/final_explain/g*.png

  g1  stored bytes per model component: midterm 20% / final 20% / midterm 10% / final 10%
      (from the safetensors headers of the HF submission repos; --headers holds hdr_<key>.json)
  g3  10% recovery ladder on the P1 proxy (KL to the A2 teacher; end-of-turn probability)
  g4  10% penalty strength on hmmt_eval (Q3, 153 problems x 1 sample)
  g5  training traces by source: A1 SFT, A2 SFT, and the three 10% recovery sets (Q2, Q3, Q5),
      plus who generated the A2 traces
  g7  10% scores across every evaluation, midterm -> Q2 -> Q3 -> Q5
Numbers that exist only in EXPERIMENT_LOG.md are copied here with their source.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_final_explain_plots as P  # noqa: E402  (palette, style, save, load)

plt = P.plt
R = P.R


# ------------------------------------------------------------------ g1 sizes
def family(name: str) -> str:
    if "visual" in name:
        return "vision"
    if "__head_penalty__" in name:
        return "penalty"
    if "embed_tokens" in name:
        return "embedding"
    if re.search(r"mlp\.(gate|up|down)_proj", name):
        return "mlp"
    if re.search(r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)", name):
        return "dn_proj"
    if re.search(r"self_attn\.(q|k|v|o)_proj", name):
        return "attn"
    return "kept"                  # norms + DeltaNet control tensors, stored unquantised


def g1(headers: Path) -> None:
    arts = [("mid20", "Midterm 20%\n(W08 S02)"), ("final20", "Final 20%"),
            ("mid10", "Midterm 10%\n(W08 S01)"), ("final10", "Final 10%")]
    fams = [("mlp", "MLP (gate/up/down)", P.BLUE), ("dn_proj", "DeltaNet projections (qkv/z/out)", P.AQUA),
            ("attn", "Full attention (q/k/v/o)", P.VIOLET), ("embedding", "Embedding / output head", P.ORANGE),
            ("kept", "Norms + DeltaNet control (unquantised)", P.YELLOW)]
    den = 8.0585 * 2 ** 30
    data = {}
    for k, _ in arts:
        h = json.loads((headers / f"hdr_{k}.json").read_text())
        h.pop("__metadata__", None)
        c = Counter()
        for t, v in h.items():
            c[family(t.split("::")[0])] += v["data_offsets"][1] - v["data_offsets"][0]
        data[k] = c
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (k, lab) in enumerate(arts):
        left = 0.0
        for f, fl, col in fams:
            v = 100 * data[k][f] / den
            ax.barh(i, v, left=left, color=col, edgecolor=P.SURF, linewidth=2, height=0.6,
                    label=fl if i == 0 else None)
            if v > 0.8:
                ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", color="white", fontsize=8.5,
                        fontweight="bold")
            left += v
        ax.text(left + 0.15, i, f"{left:.3f}%", va="center", fontsize=9.5, fontweight="bold")
    for lim in (10, 20):
        ax.axvline(lim, color=P.INK2, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(arts)), [a for _, a in arts])
    ax.invert_yaxis()
    ax.set_xlim(0, 22.5)
    ax.grid(False)
    ax.set_xlabel("% of the graders' 8.0585 GiB text baseline (vision tower shipped but not counted)")
    ax.set_title("Where the bytes go: stored size per model component")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5)
    P.save(fig, "g1_size_by_component.png")


# ------------------------------------------------------------------ g3 recovery ladder
def g3() -> None:
    q3 = P.load("fin_q3_proxy_rec_deep.json")["models"]["rec_deep"]["summary"]
    # Q1/Q2 values: EXPERIMENT_LOG.md 2026-11-21 (Q1) and 2026-11-22 (Q2 result); Q5: final_q5 DONE.json
    rows = [("No\nrecovery", 0.2496, 0.148, -2.25, P.GRAY),
            ("Q2\nscales+norms\n4M tok", 0.1816, 0.106, -0.13, P.BLUE),
            ("Q2 + LoRA r8\n(not stored:\ncosts bytes)", 0.146, None, -0.01, P.LIGHTGRAY),
            ("Q3\n+DeltaNet ctrl\n12M tok, SHIPPED", q3["kl"], q3["kl_last256"], q3["lq_im_end"], P.BLUE),
            ("Q5 2nd round\n13.9M tok\nnot shipped", 0.14003, 0.08199, -0.01433, P.ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    x = range(len(rows))
    bars = a.bar(x, [r[1] for r in rows], color=[r[4] for r in rows], width=0.62, edgecolor=P.SURF, linewidth=2)
    for bb, r in zip(bars, rows):
        a.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.004, f"{r[1]:.3f}", ha="center", fontsize=9)
        if r[2] is not None:
            a.text(bb.get_x() + bb.get_width() / 2, 0.035, f"last 256:\n{r[2]:.3f}", ha="center", fontsize=7.5,
                   color="white" if r[4] != P.LIGHTGRAY else P.INK)
    a.axhline(0.0177, color=P.INK2, linestyle="--", linewidth=1)
    a.text(-0.45, 0.0177 + 0.003, "shipped 20%: 0.018", ha="left", fontsize=8, color=P.INK2)
    a.set_xticks(list(x), [r[0] for r in rows], fontsize=8)
    a.set_ylabel("proxy KL to the A2 teacher (per token)")
    a.set_title("KL to A2 (lower = closer)")
    a.set_ylim(0, 0.28)
    import math
    probs = [math.exp(r[3]) for r in rows]
    bars = b.bar(x, [100 * p for p in probs], color=[r[4] for r in rows], width=0.62, edgecolor=P.SURF, linewidth=2)
    for bb, p in zip(bars, probs):
        b.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{100 * p:.0f}%", ha="center", fontsize=9)
    b.axhline(100 * math.exp(-0.01712), color=P.INK2, linestyle="--", linewidth=1)
    b.text(4.45, 100 * math.exp(-0.01712) - 6, "A2 itself: 98%", ha="right", fontsize=8, color=P.INK2)
    b.set_xticks(list(x), [r[0] for r in rows], fontsize=8)
    b.set_ylabel("probability of <|im_end|> where A2 ends its turn")
    b.set_ylim(0, 110)
    b.set_title("Can it end its answer? (mean over 32 traces)")
    fig.suptitle("10%: zero-byte recovery, P1 proxy (32 base HMMT solutions, 697K tokens), no penalty",
                 fontsize=12, y=1.02)
    P.save(fig, "g3_10_recovery_ladder.png")


# ------------------------------------------------------------------ g4 penalty sweep
def g4() -> None:
    d = P.load("fin_q3_decl.json")
    m, pr = d["metrics"], d["paired"]
    arms = [("control", "Q2, b=-3\n(shipped then)", P.GRAY), ("b3", "Q3, b=-3", P.BLUE), ("b4", "Q3, b=-4", P.BLUE),
            ("b5", "Q3, b=-5\n(SHIPPED)", P.BLUE)]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    specs = [("accuracy", "Accuracy (%)", 15), ("parse_rate", "Answer rate (%)", 100),
             ("accuracy_given_parsed", "Accuracy on answered (%)", 20)]
    for ax, (key, title, top) in zip(axs, specs):
        vals = [100 * m[k][key] for k, _, _ in arms]
        bars = ax.bar(range(4), vals, color=[c for *_, c in arms], width=0.62, edgecolor=P.SURF, linewidth=2)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + top * 0.015, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_xticks(range(4), [l for _, l, _ in arms], fontsize=8.5)
        ax.set_ylim(0, top * 1.12)
        ax.set_title(title)
    for i, (k, _, _) in enumerate(arms[1:], 1):
        p = pr[k]
        axs[0].text(i, 100 * m[k]["accuracy"] + 1.3, f"{100 * p['delta_accuracy']:+.1f} vs Q2\np={p['p_sign_flip']:.3f}", ha="center",
                    color=P.INK2, fontsize=7.5)
    n = [round(m[k]["accuracy"] * m[k]["records"]) for k, _, _ in arms]
    fig.suptitle("10% penalty strength on hmmt_eval: 153 problems x 1 sample (sample 0) per arm; correct: "
                 + " / ".join(str(x) for x in n), fontsize=11.5, y=1.03)
    P.save(fig, "g4_10_penalty_sweep.png")


# ------------------------------------------------------------------ g5 trace sets
def group(qid: str) -> str:
    s = qid.split("/")[0]
    if s.startswith("hmmt"):
        return "HMMT"
    if s == "omni_math":
        return "Omni-MATH"
    if s == "aime_1983_2024":
        return "AIME 1983-2024"
    return "SMT / BRUMO / CMIMC / AIME 2024"


def g5() -> None:
    import torch

    sft = torch.load(R / "fin_a2_data_f153_c24k_sft.pt", weights_only=False)
    p1 = {s["qid"] for s in torch.load(R / "fin_p1_proxy_seqs.pt", weights_only=False)["seqs"]}

    def subset(tokens, seed):
        pool = [s for s in sft["seqs"] if s["qid"] not in p1 and len(s["ids"]) <= 20000]
        random.Random(seed).shuffle(pool)
        pick, n = [], 0
        for s in pool:
            if n >= tokens:
                break
            pick.append(s)
            n += len(s["ids"])
        return pick

    def summary(seqs):
        c = Counter(group(s["qid"]) for s in seqs)
        return c, len(seqs), sum(len(s["ids"]) for s in seqs)

    q2, q3, q5 = subset(4_000_000, 0), subset(12_000_000, 0), subset(18_000_000, 1)
    assert [s["key"] for s in q3[:len(q2)]] == [s["key"] for s in q2]   # Q2 is the start of Q3
    q3ref = torch.load(R / "fin_q3_train_seqs.pt", weights_only=False)["seqs"]
    assert [s["key"] for s in q3] == [s["key"] for s in q3ref]
    new_in_q5 = len({s["key"] for s in q5} - {s["key"] for s in q3})
    # A1 SFT: HF final_a1/a1_data_H24kr1_c24k_m50/..._sft.manifest.json by_source (1,389 traces, 20.57M tokens)
    a1 = (Counter({"Omni-MATH": 880, "AIME 1983-2024": 416, "HMMT": 21,
                   "SMT / BRUMO / CMIMC / AIME 2024": 30 + 18 + 13 + 11}), 1389, 20_569_665)
    sets = [("A1 SFT (LoRA)", a1), ("A2 SFT (LoRA)\n= submitted 20%", summary(sft["seqs"])),
            ("10% recovery 1 (Q2)", summary(q2)), ("10% recovery 2 (Q3)\nSHIPPED", summary(q3)),
            ("10% recovery 3 (Q5)\nnot shipped", summary(q5))]
    cats = [("Omni-MATH", P.BLUE), ("AIME 1983-2024", P.ORANGE), ("HMMT", P.MAGENTA),
            ("SMT / BRUMO / CMIMC / AIME 2024", P.AQUA)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.55})
    for i, (lab, (c, n, tok)) in enumerate(sets):
        left = 0
        for cat, col in cats:
            v = c.get(cat, 0)
            a.barh(i, v, left=left, color=col, edgecolor=P.SURF, linewidth=2, height=0.6,
                   label=cat if i == 0 else None)
            if v >= 70:
                a.text(left + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=8.5,
                       fontweight="bold")
            left += v
        a.text(left + 15, i, f"{n:,} traces, {tok / 1e6:.1f}M tokens", va="center", fontsize=8.5)
    a.set_yticks(range(len(sets)), [s for s, _ in sets], fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, 2150)
    a.grid(False)
    a.set_xlabel("traces (one shortest correct solution per problem)")
    a.set_title("Training sets by source")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8.5)
    a.text(0.0, -0.33, f"Recovery sets: A2's traces <= 20K tokens, P1 problems removed ({len(q5):,} traces, "
           f"{sum(len(s['ids']) for s in q5) / 1e6:.1f}M tokens), shuffled. Q2 = first 4M (seed 0); Q3 = first 12M "
           f"(seed 0, so Q2 is inside Q3); Q5 = all of it (seed 1): {new_in_q5} traces Q3 never saw.",
           transform=a.transAxes, fontsize=7.8, color=P.INK2)

    by_file = json.loads((R / "fin_a2_data_f153_c24k_sft.manifest.json").read_text())["by_file"]
    gen = Counter()
    for f, n in by_file.items():
        if f.startswith("w07t_base"):
            gen["Base, Week07 traces\n(1 sample, 32K)"] += n
        elif "genH24k" in f:
            gen["Base, A1 generation\n(new samples, 24K cap)"] += n
        elif f == "fint_base_hmmt.json":
            gen["Base on HMMT\n(8 samples)"] += n
        elif "a1_bf16" in f:
            gen["A1 (bf16) on HMMT"] += n
        else:
            gen["A1 20% build on HMMT"] += n
    order = ["Base, Week07 traces\n(1 sample, 32K)", "Base, A1 generation\n(new samples, 24K cap)",
             "Base on HMMT\n(8 samples)", "A1 (bf16) on HMMT", "A1 20% build on HMMT"]
    cols = [P.GRAY, P.BLUE, P.MAGENTA, P.YELLOW, P.ORANGE]
    vals = [gen[k] for k in order]
    bars = b.barh(range(len(order)), vals, color=cols, edgecolor=P.SURF, linewidth=2, height=0.6)
    for bb, v in zip(bars, vals):
        b.text(v + 8, bb.get_y() + bb.get_height() / 2, f"{v}", va="center", fontsize=9)
    b.set_yticks(range(len(order)), order, fontsize=8.5)
    b.invert_yaxis()
    b.grid(False)
    b.set_xlim(0, 800)
    b.set_title("Who wrote A2's 1,460 traces")
    b.set_xlabel("traces")
    fig.suptitle("Traces used for training: A1 -> A2 -> the three 10% recovery rounds", fontsize=12, y=1.02)
    P.save(fig, "g5_training_traces.png")


# ------------------------------------------------------------------ g7 progression
def g7() -> None:
    q3 = P.load("fin_q3_decl.json")["metrics"]
    builds = ["Mid", "Q2", "Q3", "Q5"]
    cols = [P.GRAY, P.BLUE, P.BLUE, P.ORANGE]
    panels = [
        ("Midterm 50, graders' script\n(1 sample, seed 42)", [0.0, 10.0, 12.0, None], 43.5, "base 43.5 (official)"),
        ("hmmt_eval 153, 1 sample\n(sample 0)", [None, 100 * q3["control"]["accuracy"], 100 * q3["b5"]["accuracy"],
                                                 None], 47.7, "base 47.7 (seeds 0-1)"),
        ("hmmt_eval 153, 2 samples\n(samples 0-1)", [None, None, 9.2, 7.2], 47.7, "base 47.7 (seeds 0-1)"),
        ("Unseen 258 (Q4)\n(1 sample)", [None, None, 5.8, None], 56.6, "base 56.6"),
        ("HMMT Nov 2026, Final scripts\n(seed 42)", [None, None, 17.9, None], None, "base not run"),
    ]
    fig, axs = plt.subplots(1, len(panels), figsize=(15, 4.6), sharey=True)
    for ax, (title, vals, base, blab) in zip(axs, panels):
        for i, v in enumerate(vals):
            if v is None:
                ax.text(i, 1.2, "not run", ha="center", rotation=90, fontsize=8, color=P.INK2)
                continue
            ax.bar(i, v, color=cols[i], width=0.62, edgecolor=P.SURF, linewidth=2)
            ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_xticks(range(4), builds, fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0, 22)
        ax.set_xlim(-0.6, 3.6)
        ax.text(0.98, 0.97, blab, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=P.INK2)
    axs[0].set_ylabel("score = 100 x accuracy")
    fig.text(0.5, -0.04, "Mid = midterm 10% (ternary + int2, 9.635%); Q2 = first recovery, b=-3; Q3 = deeper/longer recovery, b=-5 (SHIPPED, 388c84b); Q5 = second recovery round on top of Q3 (not shipped).", ha="center", fontsize=8.5, color=P.INK2)
    fig.suptitle("10% across every evaluation (base is 43-57 on these sets; leader at the midterm: 16)", fontsize=12,
                 y=1.03)
    P.save(fig, "g7_10_progression.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headers", required=True, help="dir with hdr_{mid20,final20,mid10,final10}.json")
    a = ap.parse_args()
    g1(Path(a.headers))
    g3()
    g4()
    g5()
    g7()
