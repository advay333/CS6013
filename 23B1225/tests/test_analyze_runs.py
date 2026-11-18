"""evaluation/analyze_runs.py: the statistics behind every comparison we report.

    python tests/test_analyze_runs.py
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import analyze_runs as A  # noqa: E402
from compare_runs import mcnemar_exact  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def rec(qid, sample, correct, parsed=True, truncated=False, tokens=1000, src="s"):
    return {"qid": qid, "sample": sample, "correct": correct,
            "pred": ("x" if parsed else None), "truncated": truncated,
            "completion_tokens": tokens, "key": f"{src}/{qid}", "source": src}


def model(p_correct: list[float], k: int, seed: int, parse: float = 0.9) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for q, p in enumerate(p_correct):
        for s in range(k):
            parsed = rng.random() < parse
            out.append(rec(str(q), s, parsed and rng.random() < p, parsed, not parsed,
                           tokens=rng.randint(1000, 30000)))
    return out


def test_statistics() -> None:
    print("\npaired statistics")
    rng = random.Random(0)
    p = [rng.random() for _ in range(80)]
    ref = model(p, 4, 1)
    same = A.compare(ref, ref)
    check(same["delta_accuracy"] == 0 and same["p_sign_flip"] == 1.0
          and same["delta_ci95"] == [0.0, 0.0], "a model against itself: delta 0, p 1, CI [0, 0]")

    cand = model([max(0.0, x - 0.3) for x in p], 4, 2, parse=0.7)
    c = A.compare(ref, cand)
    mr, mc = A.metrics(ref), A.metrics(cand)
    check(abs(c["loss_termination"] + c["loss_reasoning"] - (mr["accuracy"] - mc["accuracy"])) < 1e-12,
          "termination + reasoning == acc_ref - acc_cand exactly")
    check(c["p_sign_flip"] < 0.001 and c["delta_ci95"][1] < 0, f"a large drop is significant "
          f"(p {c['p_sign_flip']:.4f}, CI {c['delta_ci95']})")
    check(c["loss_termination"] > 0, "lower parse rate shows up as termination loss")

    gr, gc = A.by_problem(ref), A.by_problem(cand)
    direct = sum(sum(r["correct"] for r in gc[q]) / 4 - sum(r["correct"] for r in gr[q]) / 4
                 for q in gr) / len(gr)
    check(abs(c["delta_accuracy"] - direct) < 1e-12, "delta is the mean per-problem difference")

    print("\nk = 1: the sign-flip test agrees with exact McNemar")
    for b, cc in ((4, 25), (9, 26), (12, 18), (11, 16)):
        diffs = [1.0] * b + [-1.0] * cc + [0.0] * 50
        got, want = A.sign_flip_p(diffs, n_perm=40000), mcnemar_exact(b, cc)
        check(abs(got - want) < 0.01 + 0.05 * want, f"b={b} c={cc}: permutation {got:.4f} "
              f"vs exact {want:.4f}")

    print("\nbootstrap and sign test")
    vals = [float(i % 2) for i in range(200)]
    lo, hi = A.bootstrap_mean(vals)
    check(lo < 0.5 < hi and hi - lo < 0.2, f"bootstrap CI around 0.5: [{lo:.3f}, {hi:.3f}]")
    check(A.bootstrap_mean(vals) == A.bootstrap_mean(vals), "bootstrap is seeded (reproducible)")
    check(A.sign_test_p(5, 5) == 1.0 and A.sign_test_p(20, 0) < 1e-5, "sign test bounds")


def test_loading() -> None:
    print("\nloading: dataset prefixes, sample filter, multiple files per model")
    with tempfile.TemporaryDirectory() as d:
        a = Path(d) / "a.json"
        b = Path(d) / "b.json"
        a.write_text(json.dumps({"summary": {"dataset": "aime25"}, "records": [
            {"qid": "1", "sample": 0, "correct": True, "pred": "1", "truncated": False,
             "completion_tokens": 10},
            {"qid": "1", "sample": 1, "correct": False, "pred": None, "truncated": True,
             "completion_tokens": 32000}]}), encoding="utf-8")
        b.write_text(json.dumps({"summary": {"dataset": "data/pools/dev_eval.jsonl"}, "records": [
            {"qid": "hmmt_feb_2025/3", "sample": 0, "correct": True, "pred": "2",
             "truncated": False, "completion_tokens": 20}]}), encoding="utf-8")
        recs = A.load_records([str(a), str(b)])
        check(sorted(r["key"] for r in recs) == ["aime25/1", "aime25/1", "hmmt_feb_2025/3"],
              "old qids get a dataset prefix; pool qids are kept")
        check(len(A.load_records([str(a), str(b)], samples={0})) == 2, "--samples 0 keeps sample 0")
        m = A.metrics(recs)
        check(m["problems"] == 2 and abs(m["accuracy"] - 2 / 3) < 1e-12
              and m["truncation_rate"] == 1 / 3, "metrics from records")
        check(set(m["accuracy_by_source"]) == {"aime25", "hmmt_feb_2025"}, "per-source accuracy")


def test_dotted_out() -> None:
    """2026-11-18: run names hold dots (lr0.0002); --out must not be cut at them (with_suffix did)."""
    import subprocess
    print("\n--out with dots in the name")
    with tempfile.TemporaryDirectory() as d:
        runs = []
        for i, seed in enumerate((1, 2)):
            f = Path(d) / f"run{i}.json"
            f.write_text(json.dumps({"summary": {"dataset": "x"}, "records": model([0.5] * 10, 2, seed)}),
                         encoding="utf-8")
            runs.append(f)
        out = Path(d) / "res" / "fin_a1_bf16_r32_lr0.0002_cw256x2_final_vs_base"
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "evaluation" / "analyze_runs.py"),
                        "--model", f"ref={runs[0]}", "--model", f"cand={runs[1]}", "--ref", "ref",
                        "--out", str(out)], check=True, capture_output=True)
        check(Path(str(out) + ".json").exists() and Path(str(out) + ".md").exists(),
              "writes <out>.json and <out>.md for a dotted name")
        check(sorted(p.name for p in out.parent.iterdir()) == [out.name + ".json", out.name + ".md"],
              "and nothing cut at the dot")


if __name__ == "__main__":
    test_statistics()
    test_loading()
    test_dotted_out()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
