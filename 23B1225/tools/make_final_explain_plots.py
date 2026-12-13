#!/usr/bin/env python3
"""Figures that explain the 20% path (final phase), from committed results.

    python tools/make_final_explain_plots.py     -> results/plots/final_explain/*.png

  f1  E5: how the midterm 20% (W08 S02) lost to base on hmmt_eval (153 problems x seeds 0-1)
  f2  E8: base forced to stop thinking at a cap vs left to run to 32K (153 x samples 0-3 = 612)
  f3  E2 design: hesitation-token rates in base's correct / truncated / wrong-finished samples
  f4  E2 / A3: request-side penalties on base, and the penalty in the weights on base and W08 S02
  f5  A1 data: training traces by source; how a length cap cuts base's correct HMMT solutions
  f6  unseen problems: Q4 (258), A2's unseen HMMT (61), HMMT Nov 2026 (28)
Numbers that exist only in EXPERIMENT_LOG.md (E2 token census, A1 manifest) are copied here with
their source; everything else is read from results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "plots" / "final_explain"

# reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
GRAY, LIGHTGRAY = "#8a8984", "#d9d8d3"
GOOD, BAD = "#0ca30c", "#d03b3b"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": LIGHTGRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#ecebe7", "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def load(name: str) -> dict:
    return json.loads((R / name).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def bar_labels(ax, bars, fmt="{:.1f}", pad=0.6, inside=False):
    for b in bars:
        h = b.get_height()
        y = h - pad * 3 if inside else h + pad
        ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(h), ha="center",
                va="top" if inside else "bottom", color=INK, fontsize=9)


# ------------------------------------------------------------------ f1 E5
def f1() -> None:
    d = load("fin_e5_w08s02_vs_base.json")
    m, p = d["metrics"], d["paired"]["w08s02"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    names = [("base", "Base (bf16)"), ("w08s02", "Midterm 20% (W08 S02)")]
    cats = [("correct", "Correct", GOOD), ("wrong", "Answered, wrong", YELLOW), ("none", "No answer (ran out of tokens)", BAD)]
    for i, (k, lab) in enumerate(names):
        acc, parse = m[k]["accuracy"], m[k]["parse_rate"]
        vals = {"correct": acc, "wrong": parse - acc, "none": 1 - parse}
        left = 0.0
        for c, cl, col in cats:
            v = 100 * vals[c]
            a.barh(i, v, left=left, color=col, edgecolor=SURF, linewidth=2, height=0.55,
                   label=cl if i == 0 else None)
            if v > 9:
                a.text(left + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=10,
                       fontweight="bold")
            left += v
    a.set_yticks([0, 1], [lab for _, lab in names])
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_xlabel("share of 306 samples (153 problems x 2 seeds)")
    a.grid(False)
    a.set_title("What happened to each sample")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=9)

    parts = [("Termination\n(answers it\nnever wrote)", -100 * p["loss_termination"], BAD),
             ("Reasoning\n(written answers\nmore often right)", -100 * p["loss_reasoning"], GOOD),
             ("Net change", 100 * p["delta_accuracy"], GRAY)]
    xs = range(len(parts))
    bars = b.bar(xs, [v for _, v, _ in parts], color=[c for _, _, c in parts], width=0.55,
                 edgecolor=SURF, linewidth=2)
    for x, (_, v, _) in zip(xs, parts):
        b.text(x, v + (0.4 if v > 0 else -0.4), f"{v:+.1f}", ha="center", va="bottom" if v > 0 else "top",
               fontsize=11, fontweight="bold")
    b.axhline(0, color=INK2, linewidth=1)
    b.set_xticks(list(xs), [n for n, _, _ in parts])
    b.set_ylabel("accuracy points vs base")
    b.set_ylim(-14, 6)
    b.set_title("Where the 8.2 points went")
    fig.suptitle("Midterm 20% vs base on hmmt_eval (153 HMMT problems, seeds 0-1, graders' decoding)",
                 fontsize=12, y=1.03)
    save(fig, "f1_e5_midterm20_vs_base.png")


# ------------------------------------------------------------------ f2 E8
def f2() -> None:
    d = load("fin_e8_think_budget.json")
    caps = sorted(d["caps"], key=int)
    acc = [100 * d["caps"][c]["accuracy"] for c in caps] + [100 * d["original_32k"]["accuracy"]]
    labels = [f"{int(c) // 1024}K" for c in caps] + ["32K\n(no forcing)"]
    cols = [BLUE] * len(caps) + [GRAY]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bars = ax.bar(range(len(acc)), acc, color=cols, width=0.72, edgecolor=SURF, linewidth=2)
    bar_labels(ax, bars)
    for i, c in enumerate(caps):
        ci = d["caps"][c]["delta_ci95"]
        dl = 100 * d["caps"][c]["delta_vs_32k"]
        ax.text(i, 2, f"{dl:+.1f} pts\n[{100 * ci[0]:+.1f},\n{100 * ci[1]:+.1f}]", ha="center", va="bottom",
                color="white", fontsize=7.5)
    ax.axhline(acc[-1], color=INK2, linewidth=1, linestyle="--")
    ax.set_xticks(range(len(acc)), labels)
    ax.set_xlabel("thinking cut at (then '</think>' is forced and the model must answer)")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 62)
    ax.set_title("Base model: forcing an answer at 24K beats letting it run to 32K")
    ax.text(0.0, -0.27, "153 hmmt_eval problems x 4 base samples (P0.2 samples 0-3) = 612 runs. In-bar: change vs 32K "
            "and 95% CI (problem bootstrap).", transform=ax.transAxes, fontsize=8, color=INK2)
    save(fig, "f2_e8_thinking_cap.png")


# ------------------------------------------------------------------ f3 E2 design
def f3() -> None:
    # EXPERIMENT_LOG.md 2026-11-09 "E2 design": 400 random P0.2 base samples (169 correct,
    # 209 truncated, 22 wrong-but-finished), occurrences per 10K completion tokens
    rows = [("Wait", 18.1, 24.7, 18.3), (" Wait", 6.3, 14.3, 10.9), (" wait", 1.0, 1.6, 1.1),
            ("Actually", 2.1, 3.8, 3.3), (" Actually", 0.5, 1.5, 0.8), ("Maybe", 1.7, 3.6, 7.2),
            ("But\n(not penalised)", 3.8, 6.8, 7.2), ("Let\n(control)", 21.7, 22.2, 20.5)]
    groups = [("Correct (169)", GOOD), ("Truncated at 32K (209)", BAD), ("Finished but wrong (22)", YELLOW)]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    w = 0.26
    for j, (g, col) in enumerate(groups):
        xs = [i + (j - 1) * w for i in range(len(rows))]
        ax.bar(xs, [r[1 + j] for r in rows], width=w, color=col, edgecolor=SURF, linewidth=1.5, label=g)
    ax.set_xticks(range(len(rows)), [r[0].replace(" ", "␣", 1) if r[0].startswith(" ") else r[0]
                                    for r in rows], fontsize=9)
    ax.axvspan(-0.5, 5.5, color="#f3f1ec", zorder=0)
    ax.text(2.5, 25.8, "the 6 tokens penalised (hes_m3)", ha="center", color=INK2, fontsize=9)
    ax.set_ylim(0, 27)
    ax.set_ylabel("occurrences per 10K generated tokens")
    ax.set_title("Base model: hesitation tokens are denser in samples that failed")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9)
    ax.text(0.0, -0.3, "400 random base samples on hmmt_eval (P0.2), 10.3M tokens. ␣ = leading space "
            "(a different token). 'Hmm' / 'Alternatively' are ~0 for this model.", transform=ax.transAxes,
            fontsize=8, color=INK2)
    save(fig, "f3_e2_hesitation_tokens.png")


# ------------------------------------------------------------------ f4 E2 / A3
def f4() -> None:
    e2 = load("fin_e2_all_vs_base.json")
    a3b = load("fin_a3_base_hes_m3_vs_base.json")
    a3w = load("fin_a3_w08s02_hes_m3_vs_w08s02.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    cfg = [("base", "Base\n(no penalty)", GRAY), ("wait_m2", "Wait family\n-2", BLUE),
           ("wait_m5", "Wait family\n-5", BLUE), ("hes_m3", "Wait + Actually\n+ Maybe, -3", BLUE),
           ("end_p3", "</think> +3\n(push to stop)", ORANGE)]
    acc = [100 * e2["metrics"][k]["accuracy"] for k, _, _ in cfg]
    bars = a.bar(range(len(cfg)), acc, color=[c for *_, c in cfg], width=0.6, edgecolor=SURF, linewidth=2)
    bar_labels(a, bars)
    for i, (k, _, _) in enumerate(cfg[1:], 1):
        pr = e2["paired"][k]
        a.text(i, 3, f"{100 * pr['delta_accuracy']:+.1f}\np={pr['p_sign_flip']:.3f}", ha="center",
               color="white", fontsize=8)
    a.set_xticks(range(len(cfg)), [l for _, l, _ in cfg], fontsize=8.5)
    a.set_ylim(0, 62)
    a.set_ylabel("accuracy (%)")
    a.set_title("E2: penalty sent with the request (base model)")

    wb = a3b["metrics"]
    ww = a3w["metrics"]
    keys = [("Base", 100 * wb["base"]["accuracy"], GRAY),
            ("Base +\npenalty in weights", 100 * wb["base_hes_m3"]["accuracy"], BLUE),
            ("Midterm 20%", 100 * ww["w08s02"]["accuracy"], GRAY),
            ("Midterm 20% +\npenalty in weights", 100 * ww["w08s02_hes_m3"]["accuracy"], BLUE)]
    bars = b.bar(range(4), [v for _, v, _ in keys], color=[c for *_, c in keys], width=0.6, edgecolor=SURF,
                 linewidth=2)
    bar_labels(b, bars)
    pw = a3w["paired"]["w08s02_hes_m3"]
    b.annotate("", xy=(3, keys[3][1] + 4.5), xytext=(2, keys[2][1] + 4.5),
               arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    b.text(2.5, keys[3][1] + 5.5, f"+{100 * pw['delta_accuracy']:.1f} pts (p<0.001)", ha="center", fontsize=9,
           fontweight="bold")
    b.set_xticks(range(4), [k for k, _, _ in keys], fontsize=8.5)
    b.set_ylim(0, 62)
    b.set_title("A3: the hes_m3 penalty built into the head (shippable)")
    fig.suptitle("Hesitation penalty, hmmt_eval 153 problems x 2 seeds (306 samples per bar), graders' decoding",
                 fontsize=12, y=1.02)
    save(fig, "f4_e2_a3_penalty.png")


# ------------------------------------------------------------------ f5 A1 data
def f5() -> None:
    # A1 SFT manifest (HF final_a1/a1_data_H24kr1_c24k_m50/..._sft.manifest.json): 1,389 traces
    src = [("Omni-MATH (difficulty 5-9)", 880, BLUE), ("AIME 1983-2024", 416, ORANGE),
           ("SMT 2025", 30, AQUA), ("HMMT Feb (midterm-50 only)", 21, MAGENTA),
           ("BRUMO 2025", 18, YELLOW), ("CMIMC 2025", 13, VIOLET), ("AIME 2024", 11, GRAY)]
    rec = json.loads((R / "fint_base_hmmt.json").read_text(encoding="utf-8"))["records"]
    corr = [r["completion_tokens"] for r in rec if r.get("correct")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    ys = range(len(src))
    a.barh(ys, [n for _, n, _ in src], color=[c for *_, c in src], height=0.6, edgecolor=SURF, linewidth=2)
    for y, (_, n, _) in zip(ys, src):
        a.text(n + 12, y, f"{n}  ({100 * n / 1389:.1f}%)", va="center", fontsize=9)
    a.set_yticks(list(ys), [s for s, _, _ in src])
    a.invert_yaxis()
    a.set_xlim(0, 1100)
    a.grid(False)
    a.set_xlabel("training traces (one shortest correct trace per problem)")
    a.set_title("A1 training set: 1,389 traces, 20.3M tokens")

    bins = range(0, 32001, 1000)
    b.hist(corr, bins=bins, color=BLUE, edgecolor=SURF, linewidth=1)
    b.set_ylim(0, 48)
    for cap, lab, x, ha in ((16384, "16K cap", 16084, "right"), (24000, "24K cap", 24300, "left")):
        k = sum(v <= cap for v in corr)
        b.axvline(cap, color=INK, linewidth=1.2, linestyle="--")
        b.text(x, 47, f"{lab}\nkeeps {k}/{len(corr)}\n({100 * k / len(corr):.0f}%)", ha=ha, va="top", fontsize=9)
    b.set_xlabel("length of a correct base solution (completion tokens)")
    b.set_ylabel("correct samples")
    b.set_title("Base's correct HMMT solutions vs the length cap")
    b.text(0.0, -0.2, f"{len(corr)} correct samples of 1,224 (153 hmmt_eval problems x 8 base samples, P0.2).",
           transform=b.transAxes, fontsize=8, color=INK2)
    save(fig, "f5_a1_data.png")


# ------------------------------------------------------------------ f6 unseen
def f6() -> None:
    q4 = load("fin_q4_per_source.json")
    a2 = load("fin_a2_decl_f153_c24k_unseen_vs_base.json")["metrics"]
    p9 = load("fin_p09_final_hmmt_nov26.json")["targets"]
    sets = [("AIME 2025\n(30)", q4["aime_2025"]), ("AIME 2026\n(30)", q4["aime_2026"]),
            ("BeyondAIME\n(98)", q4["beyond_aime"]), ("OlymMATH easy\n(100)", q4["olymmath_easy"]),
            ("All 258\n(Q4)", q4["ALL"])]
    rows = [(lab, 100 * s["base"]["acc"], 100 * s["s20"]["acc"], 100 * s["s10"]["acc"]) for lab, s in sets]
    rows.append(("HMMT never\ntrained on (61)", 100 * a2["base"]["accuracy"], 100 * a2["a2_b30"]["accuracy"], None))
    rows.append(("HMMT Nov 2026\n(28)", None, float(p9["20"]["score"]), float(p9["10"]["score"])))
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    w = 0.26
    series = [("Base (bf16)", GRAY, 1), ("Our 20%", BLUE, 2), ("Our 10%", ORANGE, 3)]
    for j, (name, col, idx) in enumerate(series):
        xs, vs = [], []
        for i, r in enumerate(rows):
            if r[idx] is not None:
                xs.append(i + (j - 1) * w)
                vs.append(r[idx])
        bars = ax.bar(xs, vs, width=w, color=col, edgecolor=SURF, linewidth=1.5, label=name)
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.8, f"{bb.get_height():.0f}",
                    ha="center", fontsize=8)
    ax.text(len(rows) - 1 - w, 2, "not run", ha="center", rotation=90, fontsize=8, color=INK2)
    ax.text(len(rows) - 2 + w, 2, "not run", ha="center", rotation=90, fontsize=8, color=INK2)
    ax.axvline(4.5, color=LIGHTGRAY, linewidth=1)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.set_title("Problems none of our builds trained or calibrated on")
    ax.text(0.0, -0.24, "Q4: submitted checkpoints, 1 sample each (graders' request). HMMT 61: A2 build (= the "
            "submitted 20%), samples 4-5 vs base samples 8-9. Nov 2026: graders' Final scripts, seed 42.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    save(fig, "f6_unseen_problems.png")


if __name__ == "__main__":
    for f in (f1, f2, f3, f4, f5, f6):
        f()
