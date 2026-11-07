#!/usr/bin/env python3
"""Accuracy, noise and truncation headroom of one model's traces on the HMMT pool.

    python tools/hmmt_report.py --traces results/fint_base_hmmt.json \\
        --out results/fin_p02_base_hmmt          # writes .json and .md

FINAL_PLAN.md P0.2 / E1. Reads generate_traces.py output on
data/pools/final/hmmt_eval.jsonl (k samples per problem, seeds 42 + k) and the
pool's flags (holdout, in_mid50), and reports:

  * accuracy / parse / truncation / length, overall, per contest-year, holdout vs
    trained-on problems;
  * the graders' midterm score as THEY compute it (100 x accuracy over the 50
    midterm problems, one sample) for every seed separately - its spread across
    seeds is a direct estimate of the leaderboard's noise; seed 42 is their run;
  * the same per-seed spread on the whole pool, and the standard error of a
    k-seed mean, so later comparisons can choose k;
  * truncation headroom (E1): accuracy if every truncated sample had finished
    with the model's accuracy-given-parsed (an upper-bound-style estimate), how
    many problems have a correct solution at all and under 8K / 16K tokens, and
    lengths of correct vs wrong-but-finished samples.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "data" / "pools" / "final" / "hmmt_eval.jsonl"


def load_pool(path=POOL) -> dict[str, dict]:
    return {r["qid"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())
            if r}


def block(recs: list[dict]) -> dict:
    n = len(recs) or 1
    parsed = [r for r in recs if r.get("pred") is not None]
    return {"n": len(recs),
            "accuracy": round(sum(bool(r["correct"]) for r in recs) / n, 4),
            "parse_rate": round(len(parsed) / n, 4),
            "accuracy_given_parsed": round(sum(bool(r["correct"]) for r in parsed) / len(parsed), 4)
            if parsed else None,
            "truncation_rate": round(sum(bool(r["truncated"]) for r in recs) / n, 4),
            "mean_tokens": round(statistics.fmean(r["completion_tokens"] for r in recs)) if recs else 0}


def sd(xs):
    return round(statistics.stdev(xs), 4) if len(xs) > 1 else None


def report(records: list[dict], pool: dict[str, dict]) -> dict:
    recs = [r for r in records if not r.get("skipped") and r["qid"] in pool]
    unknown = sorted({r["qid"] for r in records if r["qid"] not in pool})
    seeds = sorted({r["sample"] for r in recs})
    by_q = defaultdict(list)
    for r in recs:
        by_q[r["qid"]].append(r)

    out = {"problems": len(by_q), "pool_problems": len(pool), "samples": seeds,
           "records": len(recs), "unknown_qids": unknown, "overall": block(recs)}
    out["by_source"] = {s: block([r for r in recs if pool[r["qid"]]["source"] == s])
                        for s in sorted({p["source"] for p in pool.values()})}
    out["holdout"] = block([r for r in recs if pool[r["qid"]]["holdout"]])
    out["trained_on"] = block([r for r in recs if not pool[r["qid"]]["holdout"]])

    # Per-seed scores: the graders' midterm score per seed, and the whole pool.
    def per_seed(qids):
        res = {}
        for k in seeds:
            got = [r for r in recs if r["sample"] == k and r["qid"] in qids]
            if len(got) == len(qids):
                res[k] = round(100 * sum(bool(r["correct"]) for r in got) / len(got), 2)
        return res

    mid = {q for q, p in pool.items() if p["in_mid50"]}
    every = set(pool)
    ms, ps = per_seed(mid), per_seed(every)
    out["mid50_score_per_seed"] = ms
    out["mid50_score"] = {"seed42": ms.get(0), "mean": round(statistics.fmean(ms.values()), 2)
                          if ms else None, "sd_across_seeds": sd(list(ms.values())),
                          "graders_baseline": "43.5 +/- 4.12"}
    out["pool_score_per_seed"] = ps
    s1 = sd(list(ps.values()))
    out["pool_score"] = {"mean": round(statistics.fmean(ps.values()), 2) if ps else None,
                         "sd_across_seeds": s1,
                         "se_of_k_seed_mean": {k: round(s1 / k ** 0.5, 2) for k in (1, 2, 4, 8)}
                         if s1 else None}

    # Truncation headroom (E1).
    o = out["overall"]
    agp = o["accuracy_given_parsed"] or 0.0
    out["headroom"] = {
        "accuracy": o["accuracy"],
        "if_truncated_finished_at_acc_given_parsed": round(o["accuracy"]
                                                           + o["truncation_rate"] * agp, 4),
        "problems_with_any_correct": sum(any(r["correct"] for r in v) for v in by_q.values()),
        "problems_with_correct_under_16k": sum(any(r["correct"] and r["completion_tokens"] <= 16000
                                                   for r in v) for v in by_q.values()),
        "problems_with_correct_under_8k": sum(any(r["correct"] and r["completion_tokens"] <= 8000
                                                  for r in v) for v in by_q.values()),
        "median_tokens_correct": statistics.median([r["completion_tokens"] for r in recs
                                                    if r["correct"]] or [0]),
        "median_tokens_wrong_finished": statistics.median(
            [r["completion_tokens"] for r in recs if not r["correct"] and not r["truncated"]] or [0]),
        "shortest_correct_per_problem_median": statistics.median(
            [min(r["completion_tokens"] for r in v if r["correct"]) for v in by_q.values()
             if any(r["correct"] for r in v)] or [0]),
    }
    # Per-problem pass rates (input to SFT data selection and to paired tests).
    out["pass_rate_per_problem"] = {q: round(sum(bool(r["correct"]) for r in v) / len(v), 3)
                                    for q, v in sorted(by_q.items())}
    hist = defaultdict(int)
    for v in out["pass_rate_per_problem"].values():
        hist["0" if v == 0 else "1" if v == 1 else "(0,0.5)" if v < 0.5 else "[0.5,1)"] += 1
    out["pass_rate_histogram"] = dict(hist)
    return out


def to_md(r: dict, title: str) -> str:
    L = [f"# {title}", "", f"{r['problems']}/{r['pool_problems']} problems, samples {r['samples']}, "
         f"{r['records']} records.", "", "| slice | n | acc | parse | acc given parsed | trunc | mean tok |",
         "|---|---|---|---|---|---|---|"]
    rows = [("overall", r["overall"]), ("holdout", r["holdout"]), ("trained-on", r["trained_on"])]
    rows += list(r["by_source"].items())
    for name, b in rows:
        L.append(f"| {name} | {b['n']} | {b['accuracy']:.3f} | {b['parse_rate']:.3f} | "
                 f"{b['accuracy_given_parsed'] if b['accuracy_given_parsed'] is not None else '-'} | "
                 f"{b['truncation_rate']:.3f} | {b['mean_tokens']} |")
    m, p, h = r["mid50_score"], r["pool_score"], r["headroom"]
    L += ["", f"**Midterm-50 score (graders' metric):** seed 42 = {m['seed42']}, mean over seeds "
          f"{m['mean']}, SD across seeds {m['sd_across_seeds']} (graders' baseline {m['graders_baseline']}).",
          f"Per seed: {r['mid50_score_per_seed']}", "",
          f"**Whole pool, per seed:** mean {p['mean']}, SD {p['sd_across_seeds']}; standard error of a "
          f"k-seed mean: {p['se_of_k_seed_mean']}", "",
          "**Truncation headroom:** " + ", ".join(f"{k} {v}" for k, v in h.items()), "",
          f"Pass-rate histogram: {r['pass_rate_histogram']}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output stem: writes <out>.json and <out>.md")
    ap.add_argument("--title", default="HMMT pool report")
    ap.add_argument("--pool", default=str(POOL))
    a = ap.parse_args()
    records = []
    for t in a.traces:
        records += json.loads(Path(t).read_text(encoding="utf-8"))["records"]
    r = report(records, load_pool(a.pool))
    Path(a.out + ".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    Path(a.out + ".md").write_text(to_md(r, a.title), encoding="utf-8")
    print(to_md(r, a.title))


if __name__ == "__main__":
    main()
