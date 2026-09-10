#!/usr/bin/env python3
"""Paired comparison of two eval runs.

Two runs over the same questions are PAIRED data, and treating them as
independent samples throws away most of the statistical power. On the Week04
comparison the naive independent-sample interval was +-10.3 points on a
12-point gap - apparently inconclusive - while the paired McNemar test gave
p = 0.000488, because all 12 discordant questions moved the same way.

Also decomposes the accuracy change into the two things that are NOT the same
problem:
  * termination failure - the model never emits \\boxed and runs to the cap
  * reasoning degradation - it answers, but answers wrong

Those need different fixes, so never report the sum alone.

    python compare_runs.py results/baseline.json results/candidate.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(p, 1.0)


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return d["summary"], {r["qid"]: r for r in d["records"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--by-level", action="store_true", default=True)
    a = ap.parse_args()

    bs, b = load(a.baseline)
    cs, c = load(a.candidate)
    qs = [q for q in b if q in c]
    n = len(qs)
    if not n:
        raise SystemExit("no overlapping question ids - were these run on the "
                         "same dataset with the same --seed and --limit?")

    print(f"baseline : {Path(a.baseline).name}  ({bs.get('dataset')})")
    print(f"candidate: {Path(a.candidate).name}  ({cs.get('dataset')})")
    print(f"paired questions: {n}\n")

    def rate(d, fn):
        return sum(bool(fn(d[q])) for q in qs) / n

    acc_b, acc_c = rate(b, lambda r: r["correct"]), rate(c, lambda r: r["correct"])
    par_b, par_c = (rate(b, lambda r: r["pred"] is not None),
                    rate(c, lambda r: r["pred"] is not None))
    tru_b, tru_c = (rate(b, lambda r: r.get("truncated")),
                    rate(c, lambda r: r.get("truncated")))
    apg_b = acc_b / par_b if par_b else 0.0
    apg_c = acc_c / par_c if par_c else 0.0
    tok_b = sum(b[q].get("completion_tokens", 0) for q in qs) / n
    tok_c = sum(c[q].get("completion_tokens", 0) for q in qs) / n

    print(f"{'metric':<22}{'baseline':>10}{'candidate':>11}{'delta':>9}")
    for label, x, y in (("accuracy", acc_b, acc_c),
                        ("parse_rate", par_b, par_c),
                        ("accuracy | parsed", apg_b, apg_c),
                        ("truncation_rate", tru_b, tru_c)):
        print(f"{label:<22}{x:>10.3f}{y:>11.3f}{y - x:>+9.3f}")
    print(f"{'mean tokens':<22}{tok_b:>10.0f}{tok_c:>11.0f}{tok_c - tok_b:>+9.0f}")

    # ---- what kind of loss is it?
    counterfactual = par_b * apg_c
    print(f"\n--- decomposition of {acc_c - acc_b:+.3f} accuracy ---")
    print(f"  candidate at BASELINE parse rate would score {counterfactual:.3f}")
    print(f"  termination / parse failure : {acc_c - counterfactual:+.3f}")
    print(f"  reasoning degradation       : {counterfactual - acc_b:+.3f}")

    # ---- paired significance
    for label, fn in (("accuracy", lambda r: r["correct"]),
                      ("parse", lambda r: r["pred"] is not None)):
        x = sum(1 for q in qs if fn(b[q]) and not fn(c[q]))
        y = sum(1 for q in qs if fn(c[q]) and not fn(b[q]))
        print(f"\n{label}: baseline-only={x}  candidate-only={y}  "
              f"McNemar p={mcnemar_exact(x, y):.6f}")

    # ---- truncation is the tell
    unp = [q for q in qs if c[q]["pred"] is None]
    if unp:
        trunc = sum(1 for q in unp if c[q].get("truncated"))
        print(f"\ncandidate unparsed: {len(unp)}, of which truncated: {trunc}")
        if trunc == len(unp):
            print("  EVERY parse failure is a truncation - the model is failing to")
            print("  TERMINATE, not failing to reason. Fix the termination.")

    # ---- by difficulty
    if a.by_level and any(b[q].get("meta", {}).get("level") for q in qs):
        lv = defaultdict(lambda: [0, 0, 0, 0, 0])
        for q in qs:
            L = b[q]["meta"].get("level")
            d = lv[L]
            d[0] += 1
            d[1] += bool(b[q]["correct"]); d[2] += bool(c[q]["correct"])
            d[3] += b[q]["pred"] is not None; d[4] += c[q]["pred"] is not None
        print(f"\n{'level':<7}{'n':>4}{'base':>8}{'cand':>8}{'drop':>8}"
              f"{'b_parse':>9}{'c_parse':>9}")
        for L in sorted(lv, key=lambda x: (x is None, x)):
            m, x, y, px, py = lv[L]
            print(f"{str(L):<7}{m:>4}{x/m:>8.2f}{y/m:>8.2f}{(y-x)/m:>+8.2f}"
                  f"{px/m:>9.2f}{py/m:>9.2f}")


if __name__ == "__main__":
    main()
