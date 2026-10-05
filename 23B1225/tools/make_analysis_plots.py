#!/usr/bin/env python3
"""Every Week07 analysis figure and table, regenerated from committed data.

    python tools/make_analysis_plots.py            # figures -> results/plots/w07_analysis/
                                                   # tables  -> results/tables/ (.md + .csv)

Inputs are the committed results/*.json, data/, the recipes, and three kinds
of downloaded files: dev traces (results/w07t_*_dev.json, gitignored, from the
traces repo) and the submissions' compression_config.json (results/meta/, from
their public HF repos). Anything missing is reported and skipped, never faked.

Figures carry factual titles and axis labels only. What they show is recorded
in EXPERIMENT_LOG.md.
"""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from math import prod
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = R / "plots" / "w07_analysis"
TAB = R / "tables"
W7 = ROOT / "Week08"
DONE, SKIPPED = [], []

# Mirrors evaluation/sensitivity_sweep.FAMILIES (copied: that module imports torch).
FAMILIES = {
    "mlp_gate": ("mlp.gate_proj.weight",), "mlp_up": ("mlp.up_proj.weight",),
    "mlp_down": ("mlp.down_proj.weight",), "dn_qkv": ("linear_attn.in_proj_qkv.weight",),
    "dn_z": ("linear_attn.in_proj_z.weight",), "dn_out": ("linear_attn.out_proj.weight",),
    "attn_qkv": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
    "attn_o": ("self_attn.o_proj.weight",),
}
BANDS = ["L0-7", "L8-15", "L16-23", "L24-31"]
# Leaderboard scores as reported to the user (EXPERIMENT_LOG, Week07 section).
RUN3G_40 = "w07_run3g_w06_s02_40-w06_s01_40_vs_base.json"   # Run 3G on the Week06 40% submissions
LEADERBOARD = {"W04_rtn40": 1.6, "W05_gptq40": 6.4, "S01_40": 8.71, "S02_40": 7.5, "S01_20": 2.84}


# ------------------------------------------------------------------ helpers
def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def exists(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return missing


def family_of(name):
    for fam, sufs in FAMILIES.items():
        if name.endswith(sufs):
            return fam
    return "embed" if name.endswith("embed_tokens.weight") else None


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def savefig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)
    DONE.append(f"plots/w07_analysis/{name}.png")


def save_table(name, title, header, rows, note=""):
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    fmt = lambda v: (f"{v:.4g}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"# {title}", "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    if note:
        lines += ["", note]
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    DONE.append(f"tables/{name}.md")


def step(fn):
    """Run one figure/table; a missing input skips it with the reason."""
    try:
        fn()
    except FileNotFoundError as exc:
        SKIPPED.append(f"{fn.__name__}: missing {exc.filename or exc}")
    except Exception as exc:  # noqa: BLE001 - report and continue
        SKIPPED.append(f"{fn.__name__}: {type(exc).__name__}: {exc}")


def wkl(m):
    per = m["per_trace"]
    return sum(p["kl"] * p["tokens"] for p in per.values()) / sum(p["tokens"] for p in per.values())


def records(*paths, samples=None):
    out = []
    for p in paths:
        for r in load(p)["records"]:
            if r.get("skipped") or r.get("text") is None and "pred" not in r:
                continue
            if samples is not None and r.get("sample", 0) not in samples:
                continue
            out.append(r)
    return out


def outcome(r):
    if r.get("correct"):
        return "correct"
    if r.get("truncated"):
        return "truncated"
    return "wrong answer" if r.get("pred") not in (None, "") else "no answer, finished"


# Proxy models, with what they are. Week07 rows: 3D/3E = the submissions.
def proxy_models():
    out = {}
    run1 = load(R / "w07p_run1_models.json")["models"]
    for k, lab in (("W04_rtn40", "W04 RTN 40%"), ("W05_gptq40", "W05 GPTQ 40%"),
                   ("S01_40", "W06 S01 40% (GPTQv2)"), ("S02_40", "W06 S02 40% (+AWQ)"),
                   ("S01_20", "W06 S01 20% (GPTQv2)"), ("S02_20", "W06 S02 20% (+AWQ)")):
        out[lab] = run1[k]
    for f, k, lab in (("w07p_run2b_calib.json", "A_new128x4k", "2B calib A (128 x 4K)"),
                      ("w07p_run2b_calib.json", "B_new512x4k", "2B calib B (512 x 4K)"),
                      ("w07p_run2b_calib.json", "C_new64xfull", "2B calib C (64 x full)"),
                      ("w07p_run3b.json", "C2_flat3", "3B C2 flat int3 + pruned/int4 emb"),
                      ("w07p_run3b.json", "C1_alloc", "3B C1 allocated (held out)"),
                      ("w07p_run3d.json", "final20", "W07 S01 20% Track 2 (shipped)"),
                      ("w07p_run3e.json", "final20t1", "W07 S02 20% Track 1 (shipped)"),
                      ("w07p_run3f.json", "final10", "W07 S01 10% Track 2 (shipped)"),
                      ("w07p_run4.json", "L0_rtn", "Run 4 L0 RTN flat int3"),
                      ("w07p_run4.json", "L1_gptq", "Run 4 L1 GPTQ flat int3"),
                      ("w07p_run4.json", "L2_gptqv2", "Run 4 L2 GPTQv2 flat int3"),
                      ("w07p_run4.json", "T1_twin", "Run 4 Track 1 twin (held out)")):
        if (R / f).exists() and k in load(R / f)["models"]:
            out[lab] = load(R / f)["models"][k]
    return out


# ------------------------------------------------------------------ evaluation setting
def f01_f02_base_two_sets():
    easy = records(R / "w05t_base_aime24_seed42.json", R / "w05t_base_aime25_seed42.json",
                   R / "w05t_base_math500hard_seed42.json", samples={0})
    hard = records(R / "w07t_base_dev_s0of2.json", R / "w07t_base_dev_s1of2.json")
    cats = ["correct", "wrong answer", "no answer, finished", "truncated"]
    colors = ["#2c7fb8", "#fdae61", "#abd9e9", "#d7191c"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, (lab, recs) in enumerate((("322-question set", easy), ("dev set", hard))):
        bottom = 0
        for c, col in zip(cats, colors):
            v = sum(outcome(r) == c for r in recs) / len(recs)
            ax.bar(i, v, bottom=bottom, color=col, label=c if i == 0 else None)
            bottom += v
    ax.set_xticks([0, 1], ["322-question set\nAIME24/25 + MATH-500 L4-5\n1 sample",
                           "dev set\nAIME/HMMT 2025-26\n8 samples"])
    ax.set_ylabel("fraction of samples")
    ax.set_title("Base Qwen3.5-4B: outcome per sample (32K cap)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    savefig(fig, "f01_base_outcomes_two_sets")

    fig, ax = plt.subplots(figsize=(6, 4))
    for lab, recs in (("322-question set", easy), ("dev set", hard)):
        x = np.sort([r["completion_tokens"] for r in recs])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=f"{lab} (n={len(x)})")
    ax.axvline(32000, color="grey", ls="--", lw=1)
    ax.set_xlabel("completion tokens")
    ax.set_ylabel("fraction of samples")
    ax.set_title("Base Qwen3.5-4B: completion length CDF (cap 32,000)")
    ax.legend()
    savefig(fig, "f02_base_length_cdf_two_sets")


def t01_pools():
    m = load(ROOT / "data" / "pools" / "manifest.json")
    rows = [[k, "dev (held out)" if v.get("tier") == 0 else f"train tier {v.get('tier')}",
             v.get("kept")] for k, v in m["sources"].items()]
    save_table("t01_problem_pools", "Problem pools (tools/build_pools.py)", ["source", "pool", "problems"],
               rows, note=f"dev {m['counts']['dev_eval']}, train {m['counts']['train']} "
                          f"(tiers {m['counts']['train_by_tier']}); sources pinned by HF commit "
                          f"(data/pools/manifest.json).")


# ------------------------------------------------------------------ proxy
def f03_proxy_vs_accuracy():
    run1 = load(R / "w07p_run1_models.json")["models"]
    w6 = load(R / "w06_analysis.json")["metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    for k in ("W05_gptq40", "S01_40", "S02_40", "S01_20", "S02_20"):
        ax.scatter(wkl(run1[k]), w6[k]["accuracy"])
        ax.annotate(k, (wkl(run1[k]), w6[k]["accuracy"]), fontsize=8,
                    xytext=(5, {"S01_40": -10, "W05_gptq40": 4}.get(k, 4)), textcoords="offset points")
    ax.scatter(0, w6["base"]["accuracy"], marker="*", s=120, color="k")
    ax.annotate("base", (0, w6["base"]["accuracy"]), fontsize=8)
    ax.set_xlabel("proxy KL to base (88 dev traces)")
    ax.set_ylabel("accuracy, 322-question set")
    ax.set_title("Proxy KL vs local accuracy")
    ax = axes[1]
    for k, s in LEADERBOARD.items():
        ax.scatter(wkl(run1[k]), s)
        ax.annotate(k, (wkl(run1[k]), s), fontsize=8)
    ax.set_xlabel("proxy KL to base")
    ax.set_ylabel("leaderboard score / 10")
    ax.set_title("Proxy KL vs leaderboard")
    ax = axes[2]
    dev = {}
    for f in ("w07_run3g_w06_vs_base.json", "w07_run3g_w07_vs_base.json", RUN3G_40):
        dev.update(load(R / f)["metrics"])
    pts = {"W06 S01_20": (wkl(run1["S01_20"]), dev["W06_S01_20"]),
           "W06 S02_20": (wkl(run1["S02_20"]), dev["W06_S02_20"]),
           "C1": (wkl(load(R / "w07p_run3b.json")["models"]["C1_alloc"]), dev["C1_alloc"]),
           "W07 S01 (T2)": (wkl(load(R / "w07p_run3d.json")["models"]["final20"]), dev["W07_S01_20"]),
           "W07 S02 (T1)": (wkl(load(R / "w07p_run3e.json")["models"]["final20t1"]), dev["W07_S02_20"]),
           "W06 S01_40": (wkl(run1["S01_40"]), dev["W06_S01_40"]),
           "W06 S02_40": (wkl(run1["S02_40"]), dev["W06_S02_40"])}
    for k, (x, m) in pts.items():
        lo, hi = m["ci95"]
        ax.errorbar(x, m["accuracy"], yerr=[[m["accuracy"] - lo], [hi - m["accuracy"]]], fmt="o",
                    capsize=3)
        ax.annotate(k, (x, m["accuracy"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.axhline(dev["base"]["accuracy"], color="k", ls=":", lw=1, label="base")
    ax.set_xlabel("proxy KL to base")
    ax.set_ylabel("accuracy, dev set (123 x 2 seeds)")
    ax.set_title("Proxy KL vs dev accuracy, 20% and 40% models")
    ax.legend()
    savefig(fig, "f03_proxy_vs_accuracy_and_leaderboard")


def f04_lq_vs_generation():
    sets = {"C1": ("w07p_run3b.json", "C1_alloc", "w07t_C1_alloc_dev.json"),
            "W06 S01_20": ("w07p_run1_models.json", "S01_20", "w07t_W06_S01_20_dev.json"),
            "W06 S02_20": ("w07p_run1_models.json", "S02_20", "w07t_W06_S02_20_dev.json"),
            "W07 S01 (T2)": ("w07p_run3d.json", "final20", "w07t_W07_S01_20_dev.json"),
            "W07 S02 (T1)": ("w07p_run3e.json", "final20t1", "w07t_W07_S02_20_dev.json")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    rows = []
    for lab, (pf, key, tf) in sets.items():
        per = load(R / pf)["models"][key]["per_trace"]
        gen = defaultdict(list)
        for r in records(R / tf, samples={0, 1}):
            gen[r["qid"]].append(r)
        x, ylen, ytr = [], [], []
        for k, p in per.items():
            q = k.split("#")[0]
            if p.get("lq_think_end") is None or q not in gen:
                continue
            x.append(p["lq_think_end"])
            ylen.append(np.mean([r["completion_tokens"] for r in gen[q]]))
            ytr.append(np.mean([bool(r.get("truncated")) for r in gen[q]]))
        rho_len = spearman(x, ylen)
        rho_tr = spearman(x, ytr)
        rows.append([lab, len(x), round(rho_len, 3), round(rho_tr, 3)])
        axes[0].scatter(x, ylen, s=10, alpha=0.6, label=f"{lab} (rho {rho_len:+.2f})")
        jit = np.random.default_rng(len(rows)).uniform(-0.06, 0.06, len(ytr))
        axes[1].scatter(x, np.asarray(ytr) + jit, s=10, alpha=0.6, label=f"{lab} (rho {rho_tr:+.2f})")
    axes[0].set_ylabel("mean generated tokens (2 seeds)")
    axes[1].set_ylabel("truncation rate over 2 seeds (jittered)")
    axes[1].set_yticks([0, 0.5, 1])
    for ax in axes:
        ax.set_xlabel("log q(</think>) at base's close position (proxy)")
        ax.legend(fontsize=7)
    fig.suptitle("Per problem: proxy close-thinking log-prob vs generation (88 dev problems)")
    savefig(fig, "f04_lq_think_end_vs_generation")
    save_table("t12_lq_vs_generation", "Spearman correlation, per problem, of proxy lq(</think>) "
               "with generated length and truncation", ["model", "problems", "rho (length)",
                                                         "rho (truncation)"], rows)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def t02_proxy_all():
    rows = []
    for lab, m in proxy_models().items():
        s = m["summary"]
        rows.append([lab, s["traces"], round(wkl(m), 5), round(s["nll_gap"], 5), round(s["agree"], 4),
                     round(s["lq_think_end"], 3) if s.get("lq_think_end") is not None else ""])
    save_table("t02_proxy_all_models", "Proxy (teacher-forced KL to base on held-out dev traces)",
               ["model", "traces", "KL", "NLL gap", "argmax agree", "lq(</think>) (base -0.82)"],
               rows, note="Run 2A's sweep used 24 of the same traces; everything here uses 88. "
                          "W07 shipped builds (3D/3E/3F) saw dev traces in calibration.")


# ------------------------------------------------------------------ weight space, GPTQ family
def f05_rtn_error():
    d = load(R / "rtn_error_4b.json")
    fams = [f for f in FAMILIES] + ["embed"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    w = 0.25
    for i, cfg in enumerate(("2x128", "3x128", "4x128")):
        vals = []
        for fam in fams:
            ts = [t for n, t in d["tensors"].items() if family_of(n) == fam]
            vals.append(sum(t["rel_error"][cfg] * t["params"] for t in ts) / max(sum(t["params"] for t in ts), 1))
        axes[0].bar(np.arange(len(fams)) + (i - 1) * w, vals, w, label=f"int{cfg[0]} g{cfg[2:]}")
    axes[0].set_xticks(range(len(fams)), fams, rotation=30)
    axes[0].set_ylabel("relative RTN error (params-weighted)")
    axes[0].set_title("Weight-space RTN error by family")
    axes[0].set_ylim(0, 0.65)
    axes[0].legend(ncol=3, loc="upper center")
    for fam in FAMILIES:
        pts = sorted((layer_of(n), t["rel_error"]["3x128"]) for n, t in d["tensors"].items()
                     if family_of(n) == fam and layer_of(n) is not None)
        if pts:
            by = defaultdict(list)
            for l, e in pts:
                by[l].append(e)
            axes[1].plot(sorted(by), [np.mean(by[l]) for l in sorted(by)], label=fam)
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("relative RTN error, int3 g128")
    axes[1].set_title("Weight-space RTN error vs depth")
    axes[1].legend(fontsize=7, ncol=2)
    savefig(fig, "f05_rtn_weight_error")


def f06_gptqv2_vs_gptq():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    col = dict(zip(FAMILIES, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for tgt, mk in (("20", "o"), ("40", "s")):
        pt = load(R / "meta" / f"W06_S01_{tgt}_compression_config.json")["diagnostics"]["per_tensor"]
        for fam in FAMILIES:
            xs = [(layer_of(n), d["gptqv2_score"] - d["gptq_score"], d["asymmetry"]) for n, d in pt.items()
                  if family_of(n) == fam and d.get("gptq_score") is not None]
            if not xs:
                continue
            l, dv, asym = zip(*xs)
            axes[0].scatter(l, dv, s=12, marker=mk, color=col[fam], label=fam if tgt == "20" else None)
            axes[1].scatter(l, asym, s=12, marker=mk, color=col[fam])
    axes[0].set_yscale("symlog", linthresh=1e-3)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("GPTQv2 - GPTQ objective (<0: GPTQv2 better)")
    axes[0].set_title("Per tensor: GPTQv2 vs GPTQ objective (circles 20%, squares 40%)", fontsize=10)
    axes[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("||dXXT|| / ||H||")
    axes[1].set_title("Stream asymmetry by layer (W06 S01; circles 20%, squares 40%)", fontsize=10)
    savefig(fig, "f06_gptqv2_vs_gptq_by_layer")


# ------------------------------------------------------------------ AWQ
def f08_awq_paired():
    run1 = load(R / "w07p_run1_models.json")["models"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (a, b, t) in zip(axes, (("S01_40", "S02_40", "40%"), ("S01_20", "S02_20", "20%"))):
        pa, pb = run1[a]["per_trace"], run1[b]["per_trace"]
        diff = sorted(pb[k]["kl"] - pa[k]["kl"] for k in pa if k in pb)
        better = sum(d < 0 for d in diff)
        ax.bar(range(len(diff)), diff, color=["#2c7fb8" if d < 0 else "#d7191c" for d in diff])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("dev trace (sorted)")
        ax.set_ylabel("KL(AWQ) - KL(no AWQ)")
        ax.set_title(f"{t}: AWQ lower KL on {better}/{len(diff)} traces")
    savefig(fig, "f08_awq_paired_kl")


def f09_awq_alpha_choice():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for tgt in ("20", "40"):
        pt = load(R / "meta" / f"W06_S02_{tgt}_compression_config.json")["diagnostics"]["per_tensor"]
        alphas = [d["awq_alpha"] for d in pt.values() if d.get("awq_alpha") is not None]
        axes[0].hist(alphas, bins=np.linspace(0, 1, 21), alpha=0.6, label=f"{tgt}% (n={len(alphas)})")
        fams = list(FAMILIES)
        frac = []
        for fam in fams:
            ds = [d for n, d in pt.items() if family_of(n) == fam]
            frac.append(sum(d.get("chosen", "").endswith("+awq") for d in ds) / max(len(ds), 1))
        off = -0.2 if tgt == "20" else 0.2
        axes[1].bar(np.arange(len(fams)) + off, frac, 0.4, label=f"{tgt}%")
    axes[0].set_xlabel("searched AWQ alpha (s = a^alpha / norm)")
    axes[0].set_ylabel("tensors")
    axes[0].set_title("AWQ alpha chosen per tensor (W06 S02)")
    axes[0].legend()
    axes[1].set_xticks(range(len(FAMILIES)), list(FAMILIES), rotation=30)
    axes[1].set_ylabel("fraction where the AWQ candidate won")
    axes[1].set_title("Referee choice by family (W06 S02)")
    axes[1].legend()
    savefig(fig, "f09_awq_alpha_and_choice")


def t03_awq_length():
    w6 = load(R / "w06_analysis.json")["paired"]
    g = load(R / "w07_run3g_w06_vs_base.json")["paired"]
    g.update(load(R / RUN3G_40)["paired"])
    rows = [["40%", "322 q", "S01_40 (no AWQ)", w6["S01_40"]["length_longer"], w6["S01_40"]["length_shorter"],
             round(w6["S01_40"]["p_length_sign"], 4), round(w6["S01_40"]["loss_termination"], 3)],
            ["40%", "322 q", "S02_40 (AWQ)", w6["S02_40"]["length_longer"], w6["S02_40"]["length_shorter"],
             round(w6["S02_40"]["p_length_sign"], 4), round(w6["S02_40"]["loss_termination"], 3)],
            ["20%", "322 q", "S01_20 (no AWQ)", w6["S01_20"]["length_longer"], w6["S01_20"]["length_shorter"],
             round(w6["S01_20"]["p_length_sign"], 4), round(w6["S01_20"]["loss_termination"], 3)],
            ["20%", "322 q", "S02_20 (AWQ)", w6["S02_20"]["length_longer"], w6["S02_20"]["length_shorter"],
             round(w6["S02_20"]["p_length_sign"], 4), round(w6["S02_20"]["loss_termination"], 3)],
            ["20%", "dev", "S01_20 (no AWQ)", g["W06_S01_20"]["length_longer"], g["W06_S01_20"]["length_shorter"],
             round(g["W06_S01_20"]["p_length_sign"], 4), round(g["W06_S01_20"]["loss_termination"], 3)],
            ["20%", "dev", "S02_20 (AWQ)", g["W06_S02_20"]["length_longer"], g["W06_S02_20"]["length_shorter"],
             round(g["W06_S02_20"]["p_length_sign"], 4), round(g["W06_S02_20"]["loss_termination"], 3)],
            ["40%", "dev", "S01_40 (no AWQ)", g["W06_S01_40"]["length_longer"], g["W06_S01_40"]["length_shorter"],
             round(g["W06_S01_40"]["p_length_sign"], 4), round(g["W06_S01_40"]["loss_termination"], 3)],
            ["40%", "dev", "S02_40 (AWQ)", g["W06_S02_40"]["length_longer"], g["W06_S02_40"]["length_shorter"],
             round(g["W06_S02_40"]["p_length_sign"], 4), round(g["W06_S02_40"]["loss_termination"], 3)]]
    save_table("t03_awq_length_termination", "Week06 S01 (GPTQv2) vs S02 (+AWQ): length and "
               "termination, each paired against base", ["target", "set", "model", "longer than base",
                                                         "shorter than base", "p (length sign)",
                                                         "termination loss"], rows)


# ------------------------------------------------------------------ vocabulary
def f10_vocab():
    c = load(ROOT / "data" / "vocab" / "v2_full" / "census.json")
    cls = c["rows_by_class"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = list(cls)
    axes[0].bar(names, [cls[n] for n in names])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("embedding rows (log)")
    for i, n in enumerate(names):
        axes[0].annotate(f"{cls[n]:,}", (i, cls[n]), ha="center", va="bottom", fontsize=7)
    axes[0].set_title(f"Vocabulary by token class ({c['embedding_rows']:,} rows)")
    axes[0].tick_params(axis="x", rotation=30)
    # Keep-set sizes per policy, from the v2 census itself ("usage" is the shipped set).
    pol = {"all rows": c["embedding_rows"], "conservative": c["kept_rows"]["conservative"],
           "strict": c["kept_rows"]["strict"], "usage (shipped)": c["kept_rows"]["usage"]}
    axes[1].bar(list(pol), list(pol.values()), color=["grey"] + ["#2c7fb8"] * 3)
    for i, v in enumerate(pol.values()):
        axes[1].annotate(f"{100 * v / c['embedding_rows']:.1f}%", (i, v), ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("rows kept")
    axes[1].set_title("Rows kept per pruning policy")
    axes[1].tick_params(axis="x", rotation=20)
    savefig(fig, "f10_vocabulary_classes_and_keep")


def t04_pruning():
    rows = []
    for f, ver in (("w07p_run1_vocab_prune.json", "v1"), ("w07p_run2_vocab_v2.json", "v2")):
        for n, m in load(R / f)["models"].items():
            p, s = m["pruning"], m["summary"]
            extra = {k: v for k, v in s.items() if "drop" in k or "fill" in k or "nucleus" in k
                     or "top" in k}
            rows.append([ver, p["fill"], p["kept_rows"], round(wkl(m), 5), round(p["fill_norm"], 3),
                         json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in extra.items()})])
    save_table("t04_vocabulary_pruning_cost", "Vocabulary pruning simulated on base (proxy, 88 dev traces)",
               ["keep set", "fill", "rows kept", "KL", "fill norm", "other pruning metrics"], rows)


# ------------------------------------------------------------------ sensitivity, allocation
def sweep_grid(cfgs, scheme, per_param=True):
    g = np.full((len(FAMILIES), len(BANDS)), np.nan)
    for i, fam in enumerate(FAMILIES):
        for j, b in enumerate(BANDS):
            c = cfgs.get(f"{scheme}/{fam}/{b}")
            if c:
                g[i, j] = c["summary"]["kl"] / c["params"] * 1e8 if per_param else c["summary"]["kl"]
    return g


def f11_sensitivity():
    cfgs = load(R / "w07s_sweep_all.json")["configs"]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
    for ax, sch in zip(axes, ("int4", "int3", "int2", "tern")):
        g = sweep_grid(cfgs, sch)
        im = ax.imshow(np.log10(g), cmap="viridis")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax.text(j, i, f"{g[i, j]:.2g}", ha="center", va="center", fontsize=8, color="w")
        e = cfgs.get(f"{sch}/embed")
        ax.set_title(f"{sch}  (embedding alone: KL {e['summary']['kl']:.3g})" if e else sch, fontsize=9)
        ax.set_xticks(range(4), BANDS, rotation=45)
        ax.set_yticks(range(len(FAMILIES)), list(FAMILIES))
        fig.colorbar(im, ax=ax, fraction=0.046, label="log10 KL per 100M params")
    fig.suptitle("Sensitivity sweep (RTN, one unit quantised alone, 24 dev traces)")
    savefig(fig, "f11_sensitivity_heatmaps")


def f12_additivity_f15_tern_int2():
    cfgs = load(R / "w07s_sweep_all.json")["configs"]
    rows, whole, summed = [], [], []
    for sch in ("int4", "int3", "int2", "tern"):
        units = [c["summary"]["kl"] for k, c in cfgs.items()
                 if k.startswith(f"{sch}/") and k.count("/") == 2]
        units.append(cfgs[f"{sch}/embed"]["summary"]["kl"])
        whole.append(cfgs[f"{sch}/ALL"]["summary"]["kl"])
        summed.append(sum(units))
        rows.append([sch, len(units), round(summed[-1], 4), round(whole[-1], 4),
                     round(whole[-1] / summed[-1], 2)])
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(4)
    ax.bar(x - 0.2, summed, 0.4, label="sum of unit KLs")
    ax.bar(x + 0.2, whole, 0.4, label="whole model quantised")
    ax.set_yscale("log")
    ax.set_xticks(x, ["int4", "int3", "int2", "ternary"])
    ax.set_ylabel("proxy KL (24 traces)")
    ax.set_title("Additivity of unit losses (RTN)")
    ax.legend()
    savefig(fig, "f12_additivity")
    save_table("t13_additivity", "Whole-model KL vs sum of unit KLs (RTN sweep, 24 traces)",
               ["format", "units", "sum of units", "whole model", "whole / sum"], rows)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for fam in FAMILIES:
        pts = [(cfgs[f"int2/{fam}/{b}"]["summary"]["kl"], cfgs[f"tern/{fam}/{b}"]["summary"]["kl"])
               for b in BANDS if f"int2/{fam}/{b}" in cfgs and f"tern/{fam}/{b}" in cfgs]
        if pts:
            ax.scatter(*zip(*pts), label=fam)
    lim = [1e-3, 3]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("KL, unit at int2 g128")
    ax.set_ylabel("KL, unit at ternary g128")
    ax.set_title("Ternary vs int2 per unit (below diagonal: ternary better)")
    ax.legend(fontsize=7)
    savefig(fig, "f15_ternary_vs_int2_per_unit")


def recipe_grid(path):
    rec = load(path)
    g = [[None] * len(BANDS) for _ in FAMILIES]
    lab = {}
    for r in rec["rules"]:
        m = re.match(r"\*layers\.(\d+)\.(.+)$", r["match"])
        if not m:
            continue
        fam = family_of("x." + m.group(2))
        if fam is None:
            continue
        s = r["scheme"]
        lab[(fam, int(m.group(1)) // 8)] = ("tern" if s.get("kind") == "ternary" else f"int{s.get('bits')}")
    d = rec["default"]
    dflt = "tern" if d.get("kind") == "ternary" else f"int{d.get('bits')}"
    for i, fam in enumerate(FAMILIES):
        for j in range(len(BANDS)):
            g[i][j] = lab.get((fam, j), dflt)
    emb = [r["scheme"] for r in rec["rules"] if "embed_tokens" in r["match"]][0]
    return g, f"int{emb.get('bits')} g{emb.get('group_size')}" + (" pruned" if emb.get("keep_rows") else "")


def f13_allocation_maps():
    recs = {"20% Track 2 (W07 S01, a20_sweep)": W7 / "Compression_20/Submission01/compression/techniques/gptqv2/recipes/a20_sweep.json",
            "20% Track 1 (W07 S02, a20t1_rans)": W7 / "Compression_20/Submission02/compression/techniques/gptqv2/recipes/a20t1_rans.json",
            "10% Track 2 (W07 S01, a10_tern)": W7 / "Compression_10/Submission01/compression/techniques/gptqv2/recipes/a10_tern.json"}
    code = {"tern": 0, "int2": 1, "int3": 2, "int4": 3}
    cmap = matplotlib.colors.ListedColormap(["#fde0dd", "#fa9fb5", "#9ecae1", "#3182bd"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (t, p) in zip(axes, recs.items()):
        g, emb = recipe_grid(p)
        ax.imshow([[code[v] for v in row] for row in g], cmap=cmap, vmin=0, vmax=3)
        for i, row in enumerate(g):
            for j, v in enumerate(row):
                ax.text(j, i, v, ha="center", va="center", fontsize=7)
        ax.set_xticks(range(4), BANDS, rotation=45)
        ax.set_yticks(range(len(FAMILIES)), list(FAMILIES))
        ax.set_title(f"{t}\nembedding: {emb}", fontsize=9)
    savefig(fig, "f13_allocation_maps")


def f14_byte_budget():
    sys.path.insert(0, str(ROOT / "tools"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("pb_plots", ROOT / "tools" / "predict_budget.py")
    pb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb)
    shapes = pb.shapes_from_manifest(ROOT / "tests" / "fixtures" / "qwen35_4b_tensors.json")
    ent = load(R / "w07e_run3b_C1_alloc_entropy.json")["by_label"]
    entropy = {int(k[3:]): v["entropy_per_code"] for k, v in ent.items() if k in ("int3", "int4")}
    plans = [("W06 20% (w3g128_flat)", "Compression_20/Submission01", "w3g128_flat.json", None),
             ("C2 (flat3 + pruned int4 emb)", "Compression_20/Submission01", "a20_flat3_emb4.json", None),
             ("W07 20% T2 (a20_sweep)", "Compression_20/Submission01", "a20_sweep.json", None),
             ("W07 20% T1 bit-packed", "Compression_20/Submission02", "a20t1_rans.json", None),
             ("W07 20% T1 rANS (3B entropy)", "Compression_20/Submission02", "a20t1_rans.json", entropy),
             ("W07 10% T2 (a10_tern)", "Compression_10/Submission01", "a10_tern.json", None)]
    labels, rows = defaultdict(dict), []
    for name, code, recipe, ent_ in plans:
        mod = pb._import_from(W7 / code)
        res = pb.price(mod["load_recipe"](W7 / code / "compression/techniques/gptqv2/recipes" / recipe),
                       shapes, mod, awq=True, entropy=ent_)
        for lab, d in res["by_label"].items():
            cat = ("embedding" if "rows" in lab or (lab.endswith("g64") and "awq" not in lab) else
                   "unquantised" if lab == "keep" else re.sub(r"_g\d+.*", "", lab))
            labels[name][cat] = labels[name].get(cat, 0) + d["bytes"] / 2 ** 20
        rows.append([name, round(100 * res["size_frac"], 3), round(res["bits_per_param"], 3)])
        sys.path.remove(str(W7 / code)) if str(W7 / code) in sys.path else None
        for m in [m for m in sys.modules if m == "compression" or m.startswith("compression.")]:
            del sys.modules[m]
    cats = sorted({c for d in labels.values() for c in d})
    fig, ax = plt.subplots(figsize=(11, 4.5))
    left = np.zeros(len(labels))
    names = list(labels)
    for c in cats:
        v = np.array([labels[n].get(c, 0) for n in names])
        ax.barh(names, v, left=left, label=c)
        left += v
    ax.axvline(0.20 * 8.0585 * 1024, color="k", ls="--", lw=1)
    ax.axvline(0.10 * 8.0585 * 1024, color="k", ls=":", lw=1)
    ax.set_xlabel("MiB counted by the graders (20% and 10% lines)")
    ax.set_title("Byte budget by storage format (AWQ pre-scales charged as upper bound)")
    ax.legend(fontsize=7, loc="lower right")
    savefig(fig, "f14_byte_budget")
    save_table("t14_recipe_sizes", "Priced recipe sizes (tools/predict_budget.py, AWQ upper bound)",
               ["recipe", "size %", "bits/param"], rows)


def t05_predicted_vs_measured():
    p = proxy_models()
    rows = [["flat int3 (C, 2B)", 0.195, round(wkl(p["2B calib C (64 x full)"]), 4)],
            ["a20_sweep (C1, 3B)", 0.081, round(wkl(p["3B C1 allocated (held out)"]), 4)],
            ["a20t1_rans (3E shipped, dev in calib)", 0.055, round(wkl(p["W07 S02 20% Track 1 (shipped)"]), 4)]]
    if "Run 4 Track 1 twin (held out)" in p:
        rows.append(["a20t1_rans (Run 4 twin, held out)", 0.055, round(wkl(p["Run 4 Track 1 twin (held out)"]), 4)])
    rows.append(["a10_tern (3F shipped)", 1.526, round(wkl(p["W07 S01 10% Track 2 (shipped)"]), 4)])
    for r in rows:
        r.append(round(r[2] / r[1], 3))
    save_table("t05_predicted_vs_measured", "Allocation: predicted (sum of RTN unit KLs, 24 traces) vs "
               "measured (GPTQv2+AWQ build, proxy, 88 traces)", ["recipe", "predicted sum (RTN)",
                                                                 "measured KL (GPTQ)", "measured / predicted"],
               rows)


# ------------------------------------------------------------------ calibration
def t06_f16_calibration():
    run1 = load(R / "w07p_run1_models.json")["models"]["S02_20"]
    m = load(R / "w07p_run2b_calib.json")["models"]
    times = {"A_new128x4k": (24, 23), "B_new512x4k": (37, 54), "C_new64xfull": (31, 56)}  # log 10-04
    rows = [["W06 (128 x last 4K, AIME24/25 + MATH-500)", round(wkl(run1), 5), "-",
             round(run1["summary"]["lq_think_end"], 3), "-", "-"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, (k, lab) in enumerate((("A_new128x4k", "A 128 x 4K"), ("B_new512x4k", "B 512 x 4K"),
                                  ("C_new64xfull", "C 64 x full"))):
        pm = m[k]["per_trace"]
        common = [t for t in pm if t in run1["per_trace"]]
        dk = [pm[t]["kl"] - run1["per_trace"][t]["kl"] for t in common]
        dl = [pm[t]["lq_think_end"] - run1["per_trace"][t]["lq_think_end"] for t in common
              if pm[t].get("lq_think_end") is not None and run1["per_trace"][t].get("lq_think_end") is not None]
        rows.append([lab, round(wkl(m[k]), 5), f"{sum(d < 0 for d in dk)}/{len(dk)}",
                     round(m[k]["summary"]["lq_think_end"], 3), times[k][0], times[k][1]])
        axes[0].scatter(np.full(len(dk), i) + np.random.default_rng(i).uniform(-.15, .15, len(dk)), dk, s=8)
        axes[1].scatter(np.full(len(dl), i) + np.random.default_rng(i).uniform(-.15, .15, len(dl)), dl, s=8)
    for ax, yl in zip(axes, ("KL - KL(W06 calibration)", "lq(</think>) - W06's")):
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(3), ["A 128 x 4K", "B 512 x 4K", "C 64 x full"])
        ax.set_ylabel(yl)
    axes[0].set_title("Calibration, paired per trace: KL (<0 better)")
    axes[1].set_title("Calibration, paired per trace: close-thinking (>0 better)")
    savefig(fig, "f16_calibration_paired")
    save_table("t06_calibration", "Calibration ablation (GPTQv2+AWQ, flat int3, 20%; proxy 88 traces)",
               ["calibration", "KL", "better than W06 on", "lq(</think>)", "compress min", "peak GiB"], rows)


# ------------------------------------------------------------------ entropy coding
def f17_bits_per_code():
    ent = load(R / "w07e_run3b_C1_alloc_entropy.json")
    dec = {}
    shapes = {n: v["shape"] for n, v in load(ROOT / "tests/fixtures/qwen35_4b_tensors.json")["tensors"].items()}
    acc = defaultdict(lambda: [0, 0.0])
    for n, d in ent["per_tensor"].items():
        if "embed" in n:
            continue
        k = prod(shapes[n])
        acc[d["bits"]][0] += k
        acc[d["bits"]][1] += k * d["code_entropy_per_code"]
    for b, (k, e) in acc.items():
        dec[b] = e / k
    int2 = None
    if (R / "w07e_run4_3f_int2_entropy.json").exists():
        int2 = load(R / "w07e_run4_3f_int2_entropy.json")["by_label"].get("int2", {}).get("entropy_per_code")
    rans_achieved = {3: 2.5891, 4: 3.6297}   # logs/w07r3e_compress.log, entropy-coding line
    series = {"bit-packed": {2: 2, 3: 3, 4: 4},
              "lzma (log 10-03)": {2: 2.03, 3: 3.12, 4: 4.16},
              "order-0 entropy, RTN codes (log 10-03)": {2: 1.71, 3: 2.58, 4: 3.62},
              "order-0 entropy, GPTQ codes (3B / Run 4)": {2: int2, 3: dec.get(3), 4: dec.get(4)},
              "rANS achieved (3E, all overhead)": rans_achieved}
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.16
    for i, (lab, v) in enumerate(series.items()):
        xs = [b for b in (2, 3, 4) if v.get(b) is not None]
        ax.bar(np.array(xs) + (i - 2) * w, [v[b] for b in xs], w, label=lab)
    ax.set_xticks([2, 3, 4], ["int2", "int3", "int4"])
    ax.set_ylabel("bits per code")
    ax.set_title("Cost of storing integer codes")
    ax.legend(fontsize=7)
    savefig(fig, "f17_bits_per_code")


def f18_entropy_by_family():
    ent = load(R / "w07e_run3b_C1_alloc_entropy.json")["per_tensor"]
    shapes = {n: v["shape"] for n, v in load(ROOT / "tests/fixtures/qwen35_4b_tensors.json")["tensors"].items()}
    fig, ax = plt.subplots(figsize=(9, 4))
    for off, b in ((-0.2, 3), (0.2, 4)):
        vals = []
        for fam in list(FAMILIES) + ["embed"]:
            ts = [(prod(shapes[n]) if fam != "embed" else 62334 * 2560, d["code_entropy_per_code"])
                  for n, d in ent.items() if family_of(n) == fam and d["bits"] == b]
            vals.append(sum(k * e for k, e in ts) / sum(k for k, _ in ts) if ts else np.nan)
        ax.bar(np.arange(9) + off, vals, 0.4, label=f"int{b}")
    ax.set_xticks(range(9), list(FAMILIES) + ["embed"], rotation=30)
    ax.set_ylim(2, 4)
    ax.set_ylabel("order-0 entropy, bits per code")
    ax.set_title("GPTQv2+AWQ code entropy by family (3B C1)")
    ax.legend()
    savefig(fig, "f18_entropy_by_family")


def t07_track1_vs_track2():
    rd, re_ = load(R / "w07r3d_run.json"), load(R / "w07r3e_run.json")
    rest = load(R / "w07r3g_restore.json")
    g = load(R / "w07_run3g_w07_vs_base.json")["metrics"]
    p = proxy_models()
    rows = [["Track 2 (S01)", round(100 * rd["size"]["size_frac"], 3), "-",
             round(wkl(p["W07 S01 20% Track 2 (shipped)"]), 4),
             round(p["W07 S01 20% Track 2 (shipped)"]["summary"]["lq_think_end"], 3),
             round(g["W07_S01_20"]["accuracy"], 3), round(g["W07_S01_20"]["accuracy_given_parsed"], 3),
             rd.get("minutes"), rest["W07_S01_20"]["decompress_min"]],
            ["Track 1 (S02)", round(100 * re_["size"]["size_frac"], 3), 21.252,
             round(wkl(p["W07 S02 20% Track 1 (shipped)"]), 4),
             round(p["W07 S02 20% Track 1 (shipped)"]["summary"]["lq_think_end"], 3),
             round(g["W07_S02_20"]["accuracy"], 3), round(g["W07_S02_20"]["accuracy_given_parsed"], 3),
             re_.get("minutes"), rest["W07_S02_20"]["decompress_min"]]]
    save_table("t07_track1_vs_track2", "20% Track 1 vs Track 2 (both: GPTQv2+AWQ, pruned vocab, "
               "calibration C + dev)", ["submission", "size %", "size if bit-packed %", "proxy KL",
                                        "lq(</think>)", "dev acc", "acc given parsed", "compress min",
                                        "decompress min"], rows,
               note="Dev numbers not held out (dev traces in calibration). Track 1 - Track 2 on dev: "
                    "+0.024, p 0.40 (results/w07_run3g_t1_vs_t2.json).")


# ------------------------------------------------------------------ generation on dev
DEV_MODELS = {"base": ["w07t_base_dev_s0of2.json", "w07t_base_dev_s1of2.json"],
              "W06_S01_20": ["w07t_W06_S01_20_dev.json"], "W06_S02_20": ["w07t_W06_S02_20_dev.json"],
              "C1_alloc": ["w07t_C1_alloc_dev.json"], "W07_S01_20": ["w07t_W07_S01_20_dev.json"],
              "W07_S02_20": ["w07t_W07_S02_20_dev.json"], "T1_twin": ["w07t_T1_twin_dev.json"],
              "W06_S01_40": ["w07t_W06_S01_40_dev.json"], "W06_S02_40": ["w07t_W06_S02_40_dev.json"]}


def dev_plots_and_t08():
    present = {k: v for k, v in DEV_MODELS.items() if all((R / f).exists() for f in v)}
    args = []
    for k, fs in present.items():
        args += [a for f in fs for a in ("--model", f"{k}=results/{f}")]
    out = R / "tables" / "t08_dev_generation"
    TAB.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "evaluation" / "analyze_runs.py"), *args, "--ref", "base",
                    "--samples", "0,1", "--out", str(out), "--plots", str(FIG / "dev")],
                   cwd=ROOT, check=True, capture_output=True)
    DONE.append("tables/t08_dev_generation.md")
    DONE.extend(f"plots/w07_analysis/dev/{p.name}" for p in sorted((FIG / "dev").glob("*.png")))
    d = load(str(out) + ".json")
    names = [k for k in present if k != "base"]
    term = [d["paired"][k]["loss_termination"] for k in names]
    reas = [d["paired"][k]["loss_reasoning"] for k in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, term, label="termination (no parsed answer)")
    # stack only where both parts have the same sign; otherwise both start at 0
    bottom = [t if t * r > 0 else 0 for t, r in zip(term, reas)]
    ax.bar(names, reas, bottom=bottom, label="reasoning (wrong when answered)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("accuracy lost vs base (dev, seeds 42/43)")
    ax.set_title("Decomposition of the accuracy loss vs base")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    savefig(fig, "f22_loss_decomposition")


# ------------------------------------------------------------------ 10%, costs, history
def t09_ten_percent():
    cfgs = load(R / "w07s_sweep_all.json")["configs"]
    f = load(R / "w07p_run3f.json")["models"]["final10"]
    meta = load(R / "meta" / "W07_S01_10_compression_config.json")
    rows = [["RTN int2 g128, whole model (sweep)", "-", round(cfgs["int2/ALL"]["summary"]["kl"], 3),
             round(cfgs["int2/ALL"]["summary"]["lq_think_end"], 2), round(cfgs["int2/ALL"]["summary"]["agree"], 3)],
            ["RTN ternary g128, whole model (sweep)", "-", round(cfgs["tern/ALL"]["summary"]["kl"], 3),
             round(cfgs["tern/ALL"]["summary"]["lq_think_end"], 2), round(cfgs["tern/ALL"]["summary"]["agree"], 3)],
            ["GPTQv2 a10_tern, shipped (3F)", round(100 * meta["size"]["size_frac"], 3), round(wkl(f), 3),
             round(f["summary"]["lq_think_end"], 2), round(f["summary"]["agree"], 3)]]
    save_table("t09_ten_percent", "10%: RTN at 2 bits vs the shipped GPTQv2 ternary/int2 build",
               ["model", "size %", "proxy KL", "lq(</think>) (base -0.82)", "argmax agree"], rows,
               note="Sweep rows: 24 traces, unpruned vocabulary. 3F: 88 traces, dev traces in calibration.")


def t10_costs():
    rows = []
    for k, v in load(R / "w07r3b_runs.json").items():
        rows.append([f"3B {k}", round(100 * v["size_frac"], 3), v["compress_min"], v["peak_gib"], v["decompress_min"]])
    for f, lab in (("w07r3d_run.json", "3D W07 20% T2"), ("w07r3e_run.json", "3E W07 20% T1"),
                   ("w07r3f_run.json", "3F W07 10% T2")):
        if (R / f).exists():
            v = load(R / f)
            rows.append([lab, round(100 * v["size"]["size_frac"], 3), v.get("minutes"), v.get("peak_gib"), "-"])
    if (R / "w07r4_runs.json").exists():
        for k, v in load(R / "w07r4_runs.json").items():
            rows.append([f"Run 4 {k}", round(100 * v["size_frac"], 3), v.get("compress_min"), v.get("peak_gib"),
                         v.get("decompress_min")])
    for k, v in load(R / "w07r3g_restore.json").items():
        rows.append([f"restore {k} (graders' path)", round(100 * v["size_frac"], 3), "-", "-", v["decompress_min"]])
    save_table("t10_costs", "Compression and decompression cost (RTX PRO 6000, 96 GB)",
               ["build", "size %", "compress min", "peak GPU GiB", "decompress min"], rows)


def t11_history():
    rows = [["04", "40%", "S01", "RTN", 34.31, 1.6],
            ["05", "40%", "S01", "GPTQ, w4g64_mixed", 36.801, 6.4],
            ["06", "40%", "S01", "GPTQv2, w4g64_mixed", 36.801, 8.71],
            ["06", "20%", "S01", "GPTQv2, w3g128_flat", 19.356, 2.84],
            ["06", "40%", "S02", "GPTQv2 + AWQ, w4g64_mixed", 36.813, 7.5],
            ["06", "20%", "S02", "GPTQv2 + AWQ, w3g128_flat", 19.368, "failed (graders' uv sync)"]]
    for f, row in (("W07_S01_20", ["07", "20%", "S01 (T2)", "GPTQv2 + AWQ, a20_sweep, pruned vocab"]),
                   ("W07_S02_20", ["07", "20%", "S02 (T1)", "as S01 + rANS, a20t1_rans"]),
                   ("W07_S01_10", ["07", "10%", "S01 (T2)", "GPTQv2 ternary/int2, a10_tern, pruned vocab"])):
        p = R / "meta" / f"{f}_compression_config.json"
        rows.append(row + [round(100 * load(p)["size"]["size_frac"], 3) if p.exists() else "-", "pending"])
    save_table("t11_submission_history", "Submissions", ["week", "target", "submission", "technique",
                                                        "size %", "leaderboard / 10"], rows)


def main():
    for fn in (f01_f02_base_two_sets, t01_pools, f03_proxy_vs_accuracy, f04_lq_vs_generation,
               t02_proxy_all, f05_rtn_error, f06_gptqv2_vs_gptq, f08_awq_paired, f09_awq_alpha_choice,
               t03_awq_length, f10_vocab, t04_pruning, f11_sensitivity, f12_additivity_f15_tern_int2,
               f13_allocation_maps, f14_byte_budget, t05_predicted_vs_measured, t06_f16_calibration,
               f17_bits_per_code, f18_entropy_by_family, t07_track1_vs_track2, dev_plots_and_t08,
               t09_ten_percent, t10_costs, t11_history):
        step(fn)
    print(f"made {len(DONE)}:")
    for d in DONE:
        print("  results/" + d)
    if SKIPPED:
        print(f"skipped {len(SKIPPED)}:")
        for s in SKIPPED:
            print("  " + s)


if __name__ == "__main__":
    main()
