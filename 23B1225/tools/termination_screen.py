#!/usr/bin/env python3
"""P0.4: which cheap measurement predicts a model's 32K truncation rate?

    python tools/termination_screen.py            # writes results/fin_p04_termination_screen.{json,md}

FINAL_PLAN.md P0.4. Our 20% loss is ~90% termination (the model does not close
its thinking within 32K tokens), and a full generation eval costs ~1 h per model
on the dev pool. A screen is adopted only if it RANKS the models whose real
truncation we know the way that truncation ranks them.

Known models (Week07 Run 3C / 3G / Run 4 dev traces, 123 problems x seeds 42, 43,
graders' decoding): base, C1, W06 S01/S02 at 20% and 40%, W07 (= Week08) S01 and
S02 at 20%, and the Track 1 held-out twin. Base's dev file has 8 samples; only
samples 0 and 1 (seeds 42, 43) enter the comparison, samples 2-7 are used only to
choose a problem subset (so the subset is not picked on the evaluated samples).

Honest validation: the screen is computed on ONE seed's samples and compared with
the truncation rate of the OTHER seed's samples (both directions, averaged), so a
screen built from the same samples as its target (e.g. "not finished by 16K"
contains every 32K truncation) cannot score by construction. The ceiling is
seed-42 truncation vs seed-43 truncation itself (target noise).

Screens (cost = generated tokens relative to a full 32K run of the same samples):
  cap_T        fraction of samples not finished within T tokens (a run capped at T;
               vLLM's seeded sampling makes the capped run a prefix of the full one)
  wait_N       "Wait" per 10K tokens within the first N tokens (same capped run);
               the prefix is located with the record's own chars/token ratio
  sub_K        32K truncation on K problems most informative for base (base's
               samples 2-7 truncate between 20% and 80%), and sub_K_cap16k
  proxy_*      teacher-forced proxy metrics (kl, kl over the last 256 tokens,
               log q(</think>) at base's close, agreement): no generation at all
Plus the same screens' seed-to-seed noise for base on the HMMT pool (P0.2, 8
seeds -> 4 disjoint seed pairs), which sets the smallest difference they detect.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MAX = 32000

GEN = {  # label -> dev trace file(s)
    "base": ["w07t_base_dev_s0of2.json", "w07t_base_dev_s1of2.json"],
    "C1": ["w07t_C1_alloc_dev.json"],
    "W06_S01_20": ["w07t_W06_S01_20_dev.json"],
    "W06_S02_20": ["w07t_W06_S02_20_dev.json"],
    "W06_S01_40": ["w07t_W06_S01_40_dev.json"],
    "W06_S02_40": ["w07t_W06_S02_40_dev.json"],
    "W08_S01_20": ["w07t_W07_S01_20_dev.json"],
    "W08_S02_20": ["w07t_W07_S02_20_dev.json"],
    "T1_twin": ["w07t_T1_twin_dev.json"],
}
PROXY = {  # label -> (file, model name); same 88-trace base cache for all
    "C1": ("w07p_run3b.json", "C1_alloc"),
    "W06_S01_20": ("w07p_run1_models.json", "S01_20"),
    "W06_S02_20": ("w07p_run1_models.json", "S02_20"),
    "W06_S01_40": ("w07p_run1_models.json", "S01_40"),
    "W06_S02_40": ("w07p_run1_models.json", "S02_40"),
    "W08_S01_20": ("w07p_run3d.json", "final20"),
    "W08_S02_20": ("w07p_run3e.json", "final20t1"),
    "T1_twin": ("w07p_run4.json", "T1_twin"),
}
CAPS = (8000, 12000, 16000, 20000, 24000)
WAIT_N = (4000, 8000, 16000)
SUB_K = 30


# ------------------------------------------------------------------ helpers
def load(files) -> list[dict]:
    out = []
    for f in files:
        out += [r for r in json.loads((RES / f).read_text(encoding="utf-8"))["records"]
                if not r.get("skipped")]
    return out


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def concordance(x, y) -> float:
    """Fraction of model pairs ordered the same way (ties in either: half)."""
    s = n = 0
    for i, j in combinations(range(len(x)), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        n += 1
        s += 1.0 if dx * dy > 0 else 0.5 if dx == 0 or dy == 0 else 0.0
    return s / n if n else 0.0


def wait_rate_prefix(r: dict, n_tok: int) -> tuple[int, int]:
    """("Wait" count, tokens) within the first n_tok completion tokens."""
    toks = r["completion_tokens"]
    text = r.get("text") or ""
    if toks <= 0:
        return 0, 0
    used = min(toks, n_tok)
    chars = int(len(text) * used / toks)
    return len(re.findall(r"\bWait\b", text[:chars])), used


# ------------------------------------------------------------------ screens
def screens(recs: list[dict], subset: set[str]) -> dict[str, float]:
    """Every screen's value on one set of records (lower = terminates better,
    except proxy agreement which is handled by its sign)."""
    out = {}
    n = len(recs) or 1
    out["truncation_32k"] = sum(bool(r["truncated"]) for r in recs) / n
    for T in CAPS:
        out[f"cap_{T // 1000}k"] = sum(r["completion_tokens"] > T or bool(r["truncated"])
                                       for r in recs) / n
    for N in WAIT_N:
        c = t = 0
        for r in recs:
            a, b = wait_rate_prefix(r, N)
            c, t = c + a, t + b
        out[f"wait_{N // 1000}k"] = 1e4 * c / t if t else 0.0
    sub = [r for r in recs if r["qid"] in subset]
    m = len(sub) or 1
    out[f"sub{SUB_K}"] = sum(bool(r["truncated"]) for r in sub) / m
    out[f"sub{SUB_K}_cap16k"] = sum(r["completion_tokens"] > 16000 or bool(r["truncated"])
                                    for r in sub) / m
    return out


def cost(recs: list[dict], subset: set[str]) -> dict[str, float]:
    full = sum(min(r["completion_tokens"], MAX) for r in recs) or 1
    out = {f"cap_{T // 1000}k": sum(min(r["completion_tokens"], T) for r in recs) / full
           for T in CAPS}
    out.update({f"wait_{N // 1000}k": sum(min(r["completion_tokens"], N) for r in recs) / full
                for N in WAIT_N})
    sub = [r for r in recs if r["qid"] in subset]
    out[f"sub{SUB_K}"] = sum(min(r["completion_tokens"], MAX) for r in sub) / full
    out[f"sub{SUB_K}_cap16k"] = sum(min(r["completion_tokens"], 16000) for r in sub) / full
    return out


def proxy_values() -> dict[str, dict[str, float]]:
    out = {}
    for label, (f, name) in PROXY.items():
        d = json.loads((RES / f).read_text(encoding="utf-8"))
        s = d.get("models", d)[name]["summary"]
        out[label] = {"proxy_kl": s["kl"], "proxy_kl_last256": s["kl_last256"],
                      "proxy_neg_lq_think_end": -s["lq_think_end"],
                      "proxy_disagree": 1 - s["agree"]}
    # base vs its own cache: exactly 0 divergence; its lq is the cache's own lp.
    lp = statistics.fmean(v["lp_think_end"] for v in json.loads(
        (RES / "w07p_run1_models.json").read_text(encoding="utf-8"))["models"]["S01_20"]
        ["per_trace"].values() if v.get("lp_think_end") is not None)
    out["base"] = {"proxy_kl": 0.0, "proxy_kl_last256": 0.0, "proxy_neg_lq_think_end": -lp,
                   "proxy_disagree": 0.0}
    return out


# ------------------------------------------------------------------ main
def main() -> None:
    data = {k: load(v) for k, v in GEN.items()}
    base_all = data["base"]
    data["base"] = [r for r in base_all if r["sample"] in (0, 1)]
    common = set.intersection(*[{(r["qid"], r["sample"]) for r in v} for v in data.values()])
    data = {k: [r for r in v if (r["qid"], r["sample"]) in common] for k, v in data.items()}

    # Subset: base's samples 2-7 (never evaluated here) truncate 20-80% of the time;
    # the K problems closest to 50%.
    bt = defaultdict(list)
    for r in base_all:
        if r["sample"] >= 2:
            bt[r["qid"]].append(bool(r["truncated"]))
    rate = {q: statistics.fmean(v) for q, v in bt.items()}
    cand = sorted((q for q, v in rate.items() if 0.2 <= v <= 0.8), key=lambda q: abs(rate[q] - 0.5))
    subset = set(cand[:SUB_K])

    labels = list(data)
    by_seed = {k: {s: [r for r in v if r["sample"] == s] for s in (0, 1)} for k, v in data.items()}
    sc = {k: {s: screens(by_seed[k][s], subset) for s in (0, 1)} for k in labels}
    names = [n for n in sc["base"][0] if n != "truncation_32k"]
    target = {k: {s: sc[k][s]["truncation_32k"] for s in (0, 1)} for k in labels}
    pooled = {k: screens(data[k], subset) for k in labels}

    def cross(name):
        """Screen on seed a vs target on seed b, both directions, averaged."""
        rho = statistics.fmean(spearman([sc[k][a][name] for k in labels],
                                        [target[k][b] for k in labels]) for a, b in ((0, 1), (1, 0)))
        con = statistics.fmean(concordance([sc[k][a][name] for k in labels],
                                           [target[k][b] for k in labels]) for a, b in ((0, 1), (1, 0)))
        return round(rho, 3), round(con, 3)

    ceiling = cross("truncation_32k")
    results = {n: dict(zip(("spearman", "concordance"), cross(n))) for n in names}
    cst = cost(data["base"], subset)
    for n in names:
        results[n]["cost_vs_full_run"] = round(cst[n], 3)

    # Proxy screens: one value per model (no seeds) vs each seed's truncation.
    pv = proxy_values()
    for n in next(iter(pv.values())):
        xs = [pv[k][n] for k in labels]
        results[n] = {"spearman": round(statistics.fmean(spearman(xs, [target[k][s] for k in labels])
                                                         for s in (0, 1)), 3),
                      "concordance": round(statistics.fmean(concordance(xs, [target[k][s] for k in labels])
                                                            for s in (0, 1)), 3),
                      "cost_vs_full_run": "~5 min, no generation"}
    # Also against accuracy (what we actually care about), pooled seeds.
    acc = {k: sum(bool(r["correct"]) for r in data[k]) / len(data[k]) for k in labels}
    for n in names:
        results[n]["spearman_vs_accuracy"] = round(spearman([-pooled[k][n] for k in labels],
                                                            [acc[k] for k in labels]), 3)
    for n in next(iter(pv.values())):
        results[n]["spearman_vs_accuracy"] = round(spearman([-pv[k][n] for k in labels],
                                                            [acc[k] for k in labels]), 3)

    # Noise of each generation screen for base on HMMT (P0.2): 4 disjoint seed pairs.
    hm = RES / "fint_base_hmmt.json"
    noise = None
    if not hm.exists():
        try:
            from huggingface_hub import hf_hub_download
            hm = Path(hf_hub_download("advay333/23B1225-cs6013-traces", "final_p02/fint_base_hmmt.json",
                                      repo_type="dataset"))
        except Exception as e:                       # offline: skip this block
            print(f"(HMMT noise block skipped: {type(e).__name__})")
            hm = None
    if hm:
        h = [r for r in json.loads(hm.read_text(encoding="utf-8"))["records"] if not r.get("skipped")]
        # HMMT subset: problems whose base truncation over seeds 0-7 is 20-80% (in-sample here:
        # it is only used to size the noise of a 30-problem screen, not to validate one).
        ht = defaultdict(list)
        for r in h:
            ht[r["qid"]].append(bool(r["truncated"]))
        hr = {q: statistics.fmean(v) for q, v in ht.items()}
        hsub = set(sorted((q for q, v in hr.items() if 0.2 <= v <= 0.8),
                          key=lambda q: abs(hr[q] - 0.5))[:SUB_K])
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        vals = [screens([r for r in h if r["sample"] in p], hsub) for p in pairs]
        noise = {n: {"mean": round(statistics.fmean(v[n] for v in vals), 4),
                     "sd_across_seed_pairs": round(statistics.stdev(v[n] for v in vals), 4)}
                 for n in vals[0]}
        hc = cost([r for r in h if r["sample"] in (0, 1)], hsub)
        for n in noise:
            if n in hc:
                noise[n]["cost_vs_full_hmmt_run"] = round(hc[n], 3)

    out = {"models": labels, "paired_samples_per_model": len(data["base"]),
           "subset": sorted(subset),
           "ceiling_seed42_vs_seed43_truncation": dict(zip(("spearman", "concordance"), ceiling)),
           "per_model": {k: {"truncation_32k": round(pooled[k]["truncation_32k"], 4),
                             "accuracy": round(acc[k], 4),
                             **{n: round(pooled[k][n], 4) for n in names}, **pv.get(k, {})}
                         for k in labels},
           "per_model_truncation_by_seed": {k: [round(target[k][0], 4), round(target[k][1], 4)]
                                            for k in labels},
           "screens": dict(sorted(results.items(), key=lambda kv: -kv[1]["spearman"])),
           "hmmt_base_noise": noise}
    (RES / "fin_p04_termination_screen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    L = ["# P0.4 termination screen", "",
         f"{len(labels)} models, {len(data['base'])} paired samples each (123 dev problems x seeds 42/43). "
         "Screen on one seed vs 32K truncation on the other seed, both directions averaged.", "",
         f"**Ceiling** (seed-42 truncation vs seed-43 truncation): Spearman "
         f"{ceiling[0]}, pair concordance {ceiling[1]}.", "",
         "| screen | Spearman vs truncation | concordance | Spearman vs accuracy | cost |",
         "|---|---|---|---|---|"]
    for n, r in out["screens"].items():
        L.append(f"| {n} | {r['spearman']} | {r['concordance']} | {r['spearman_vs_accuracy']} | "
                 f"{r['cost_vs_full_run']} |")
    L += ["", "| model | trunc 32K (s42, s43) | acc | cap 16K | wait 8K | sub30 | proxy kl |",
          "|---|---|---|---|---|---|---|"]
    for k in labels:
        m = out["per_model"][k]
        L.append(f"| {k} | {m['truncation_32k']} {tuple(out['per_model_truncation_by_seed'][k])} | "
                 f"{m['accuracy']} | {m['cap_16k']} | {round(m['wait_8k'], 2)} | {m[f'sub{SUB_K}']} | "
                 f"{m.get('proxy_kl', '-')} |")
    if noise:
        L += ["", "**Base on HMMT, 4 disjoint seed pairs (noise of one 2-seed screen run):**", "",
              "| screen | mean | SD | cost vs full |", "|---|---|---|---|"]
        for n, v in noise.items():
            L.append(f"| {n} | {v['mean']} | {v['sd_across_seed_pairs']} | {v.get('cost_vs_full_hmmt_run', 1.0)} |")
    md = "\n".join(L) + "\n"
    (RES / "fin_p04_termination_screen.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
