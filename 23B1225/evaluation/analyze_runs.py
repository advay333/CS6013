#!/usr/bin/env python3
"""Compare models from their per-sample records: tables, paired statistics, plots.

    python evaluation/analyze_runs.py \\
        --model base=results/w07_base_dev.json \\
        --model s20=results/w07_s20_dev.json --size s20=0.19368 \\
        --ref base --out results/w07_analysis --plots results/w07_plots

A model may span several files (datasets, shards): repeat --model with the
same label. Every number is computed from RECORDS, never from a file's stored
summary (CLAUDE_CONTEXT bug 21: filtered files keep a stale summary).

Works with any number of samples per problem. Per problem we average over its
samples, then compare models on the problems both have:
  * delta accuracy with a 95% bootstrap CI over problems, and a sign-flip
    permutation p-value (the paired test for k >= 1 samples; with k = 1 it is
    McNemar's exact test in disguise)
  * the exact decomposition  acc = parse x acc|parsed  into a termination part
    and a reasoning part (they need different fixes; never report the sum alone)
  * a sign test on per-problem mean completion length (length is the
    mechanism behind our failures)
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 10_000
SEED = 0


# ------------------------------------------------------------------ loading
def load_records(paths: list[str], samples: set[int] | None = None) -> list[dict]:
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        ds = Path(str(d["summary"].get("dataset", Path(p).stem))).stem
        for r in d["records"]:
            if samples is not None and r.get("sample", 0) not in samples:
                continue
            if r.get("skipped"):           # permanently rejected request: no output
                continue
            key = r["qid"] if "/" in str(r["qid"]) else f"{ds}/{r['qid']}"
            out.append({**r, "key": key, "source": key.split("/")[0]})
    return out


def by_problem(recs: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        g[r["key"]].append(r)
    return g


# ------------------------------------------------------------------ metrics
def metrics(recs: list[dict]) -> dict:
    sys.path.insert(0, str(ROOT / "evaluation"))
    from math_common import hesitation_stats

    n = len(recs) or 1
    parsed = [r for r in recs if r.get("pred") is not None]
    toks = [r.get("completion_tokens", 0) for r in recs]
    g = by_problem(recs)
    out = {
        "records": len(recs), "problems": len(g),
        "samples_per_problem": round(len(recs) / max(1, len(g)), 2),
        "accuracy": sum(bool(r["correct"]) for r in recs) / n,
        "parse_rate": len(parsed) / n,
        "accuracy_given_parsed": (sum(bool(r["correct"]) for r in parsed) / len(parsed)
                                  if parsed else 0.0),
        "truncation_rate": sum(bool(r.get("truncated")) for r in recs) / n,
        "mean_tokens": statistics.fmean(toks) if toks else 0.0,
        "median_tokens": statistics.median(toks) if toks else 0.0,
        "pass_at_k_any": sum(any(r["correct"] for r in rs) for rs in g.values()) / max(1, len(g)),
    }
    per_src: dict[str, list] = defaultdict(list)
    for r in recs:
        per_src[r["source"]].append(bool(r["correct"]))
    out["accuracy_by_source"] = {s: sum(v) / len(v) for s, v in sorted(per_src.items())}
    out["ci95"] = bootstrap_mean([statistics.fmean(bool(r["correct"]) for r in rs)
                                  for rs in g.values()])
    if any(r.get("text") for r in recs):
        h = hesitation_stats(recs)
        out["per10k_Wait"] = h.get("per10k_Wait")
    return out


def bootstrap_mean(values: list[float], n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]


def sign_flip_p(diffs: list[float], n_perm: int = N_BOOT, seed: int = SEED) -> float:
    """Two-sided paired permutation test on per-problem differences."""
    nz = [d for d in diffs if d != 0]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nz)) >= obs - 1e-12
               for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def sign_test_p(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(ref: list[dict], cand: list[dict]) -> dict:
    gr, gc = by_problem(ref), by_problem(cand)
    common = sorted(set(gr) & set(gc))
    if not common:
        return {"common_problems": 0}

    def mean_of(rs, f):
        return statistics.fmean(f(r) for r in rs)

    acc = lambda r: float(bool(r["correct"]))                     # noqa: E731
    diffs = [mean_of(gc[q], acc) - mean_of(gr[q], acc) for q in common]
    rr = [r for q in common for r in gr[q]]
    cc = [r for q in common for r in gc[q]]
    mr, mc = metrics(rr), metrics(cc)
    # acc_ref - acc_cand = parse_ref (agp_ref - agp_cand) + agp_cand (parse_ref - parse_cand)
    term = mc["accuracy_given_parsed"] * (mr["parse_rate"] - mc["parse_rate"])
    reas = mr["parse_rate"] * (mr["accuracy_given_parsed"] - mc["accuracy_given_parsed"])
    tok = lambda r: r.get("completion_tokens", 0)                 # noqa: E731
    ld = [mean_of(gc[q], tok) - mean_of(gr[q], tok) for q in common]
    return {
        "common_problems": len(common),
        "delta_accuracy": statistics.fmean(diffs),
        "delta_ci95": bootstrap_mean(diffs),
        "p_sign_flip": sign_flip_p(diffs),
        "problems_better": sum(d > 0 for d in diffs), "problems_worse": sum(d < 0 for d in diffs),
        "loss_termination": term, "loss_reasoning": reas,
        "delta_parse_rate": mc["parse_rate"] - mr["parse_rate"],
        "delta_truncation": mc["truncation_rate"] - mr["truncation_rate"],
        "length_longer": sum(d > 0 for d in ld), "length_shorter": sum(d < 0 for d in ld),
        "length_median_delta": statistics.median(ld),
        "p_length_sign": sign_test_p(sum(d > 0 for d in ld), sum(d < 0 for d in ld)),
    }


# ------------------------------------------------------------------ plots
def plots(models: dict[str, list[dict]], mets: dict[str, dict], sizes: dict[str, float],
          out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    written = []
    labels = list(models)

    if sizes:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for lab in labels:
            if lab in sizes:
                m = mets[lab]
                lo, hi = m["ci95"]
                x = 100 * sizes[lab]
                ax.errorbar(x, m["accuracy"], yerr=[[m["accuracy"] - lo], [hi - m["accuracy"]]],
                            fmt="o", capsize=3)
                ax.annotate(lab, (x, m["accuracy"]), textcoords="offset points", xytext=(5, 4),
                            fontsize=8)
        ax.set_xlabel("size (% of graders' 8.0585 GiB text baseline)")
        ax.set_ylabel("accuracy (95% CI over problems)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "accuracy_vs_size.png", dpi=150)
        plt.close(fig)
        written.append("accuracy_vs_size.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    for lab in labels:
        t = sorted(r.get("completion_tokens", 0) for r in models[lab])
        ax.plot(t, [(i + 1) / len(t) for i in range(len(t))], label=lab)
    ax.axvline(32000, color="grey", ls="--", lw=1)
    ax.set_xlabel("completion tokens")
    ax.set_ylabel("fraction of samples")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "length_cdf.png", dpi=150)
    plt.close(fig)
    written.append("length_cdf.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    parts = {"correct": [], "wrong answer": [], "no answer, finished": [], "truncated": []}
    for lab in labels:
        rs = models[lab]
        n = len(rs) or 1
        parts["correct"].append(sum(bool(r["correct"]) for r in rs) / n)
        parts["wrong answer"].append(sum(r.get("pred") is not None and not r["correct"]
                                         for r in rs) / n)
        parts["no answer, finished"].append(sum(r.get("pred") is None and not r.get("truncated")
                                                for r in rs) / n)
        parts["truncated"].append(sum(r.get("pred") is None and bool(r.get("truncated"))
                                      for r in rs) / n)
    bottom = [0.0] * len(labels)
    for name, vals in parts.items():
        ax.bar(labels, vals, bottom=bottom, label=name)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("fraction of samples")
    ax.legend(fontsize=8, loc="lower right")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out / "outcomes.png", dpi=150)
    plt.close(fig)
    written.append("outcomes.png")

    sources = sorted({s for m in mets.values() for s in m["accuracy_by_source"]})
    if len(sources) > 1:
        fig, ax = plt.subplots(figsize=(8.5, 4))
        w = 0.8 / len(labels)
        for j, lab in enumerate(labels):
            vals = [mets[lab]["accuracy_by_source"].get(s, 0) for s in sources]
            ax.bar([i + j * w for i in range(len(sources))], vals, width=w, label=lab)
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(sources))])
        ax.set_xticklabels(sources, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("accuracy")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))  # outside: never hides a bar
        fig.tight_layout()
        fig.savefig(out / "accuracy_by_source.png", dpi=150)
        plt.close(fig)
        written.append("accuracy_by_source.png")
    return written


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--size", action="append", default=[], help="label=size_frac")
    ap.add_argument("--ref", default=None, help="reference label for paired comparisons")
    ap.add_argument("--samples", default=None, help="restrict to these sample indices, e.g. 0")
    ap.add_argument("--out", default=None, help="write <out>.json and <out>.md")
    ap.add_argument("--plots", default=None, help="directory for PNG plots")
    a = ap.parse_args()

    files: dict[str, list[str]] = defaultdict(list)
    for spec in a.model:
        lab, path = spec.split("=", 1)
        files[lab].append(path)
    samples = {int(s) for s in a.samples.split(",")} if a.samples else None
    models = {lab: load_records(ps, samples) for lab, ps in files.items()}
    sizes = {s.split("=")[0]: float(s.split("=")[1]) for s in a.size}
    mets = {lab: metrics(rs) for lab, rs in models.items()}
    ref = a.ref or next(iter(models))
    comps = {lab: compare(models[ref], rs) for lab, rs in models.items() if lab != ref}

    lines = ["| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | "
             "mean tok | Wait/10k |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, m in mets.items():
        size = f"{100 * sizes[lab]:.3f}%" if lab in sizes else "-"
        wait = f"{m['per10k_Wait']:.1f}" if m.get("per10k_Wait") is not None else "-"
        lines.append(f"| {lab} | {size} | {m['problems']} x {m['samples_per_problem']} | "
                     f"{m['accuracy']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] | "
                     f"{m['parse_rate']:.3f} | {m['accuracy_given_parsed']:.3f} | "
                     f"{m['truncation_rate']:.3f} | {m['mean_tokens']:.0f} | {wait} |")
    lines += ["", f"Paired against **{ref}** (per-problem means, common problems):", "",
              "| model | n | delta acc [95% CI] | p | better/worse | loss: termination | "
              "loss: reasoning | shorter/longer | p (length) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for lab, c in comps.items():
        if not c["common_problems"]:
            lines.append(f"| {lab} | 0 | - | - | - | - | - | - | - |")
            continue
        lines.append(f"| {lab} | {c['common_problems']} | {c['delta_accuracy']:+.3f} "
                     f"[{c['delta_ci95'][0]:+.3f}, {c['delta_ci95'][1]:+.3f}] | "
                     f"{c['p_sign_flip']:.3f} | {c['problems_better']}/{c['problems_worse']} | "
                     f"{c['loss_termination']:+.3f} | {c['loss_reasoning']:+.3f} | "
                     f"{c['length_shorter']}/{c['length_longer']} | {c['p_length_sign']:.3f} |")
    table = "\n".join(lines)
    print(table)

    written = plots(models, mets, sizes, Path(a.plots)) if a.plots else []
    if a.out:
        # append, never with_suffix: run names hold dots (lr0.0002) that with_suffix would cut at
        base = a.out[:-5] if a.out.endswith(".json") else a.out[:-3] if a.out.endswith(".md") else a.out
        out_json, out_md = Path(base + ".json"), Path(base + ".md")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(
            {"files": files, "sizes": sizes, "ref": ref, "samples": a.samples,
             "metrics": mets, "paired": comps, "plots": written}, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        out_md.write_text(table + "\n", encoding="utf-8", newline="\n")
        print(f"\nwrote {out_json} and .md" + (f"; plots in {a.plots}" if written else ""))


if __name__ == "__main__":
    sys.exit(main())
