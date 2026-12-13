"""Section F stats over EXISTING saved generations (no model runs).

Usage: python trace_stats.py <results_dir> <out_json>
Groups: dev (123 AIME/HMMT 2025-26, seeds 42/43), w06set (AIME24+AIME25+MATH500 L4-5, seed 42),
hmmt_base (153 HMMT, base 8 seeds).
"""
import json, re, sys, statistics as st
from pathlib import Path

R = Path(sys.argv[1])
MARKERS = {
    "wait": r"\bwait\b", "but": r"\bbut\b", "alternatively": r"\balternatively\b",
    "hmm": r"\bhmm+\b", "actually": r"\bactually\b", "maybe": r"\bmaybe\b",
}
MARK_RE = {k: re.compile(v, re.I) for k, v in MARKERS.items()}


def load(files, seeds=None):
    out = []
    for f in files:
        for r in json.load(open(R / f, encoding="utf-8"))["records"]:
            if r.get("skipped") or r.get("text") is None:
                continue
            if seeds is not None and int(r.get("seed", 42)) not in seeds:
                continue
            out.append(r)
    return out


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def lens(rs):
    t = [int(r["completion_tokens"]) for r in rs]
    if not t:
        return None
    return {"n": len(t), "mean": round(st.mean(t), 1), "median": pct(t, 0.5), "p90": round(pct(t, 0.9), 1), "max": max(t)}


def gold_in_text(r):
    g = str(r.get("gold", "")).strip()
    if not re.fullmatch(r"-?\d+", g):
        return None  # only integer golds are string-checkable
    txt = r["text"]
    boxed = re.search(r"\\boxed\{\s*" + re.escape(g) + r"\s*\}", txt) is not None
    loose = re.search(r"(?<![\d.])" + re.escape(g) + r"(?![\d.])", txt) is not None
    big = loose if len(g.lstrip("-")) >= 3 else None  # >= 3-digit golds: fewer chance matches
    return boxed, loose, big


def stats(rs):
    is_c = lambda r: str(r["correct"]) == "True"
    is_t = lambda r: str(r["truncated"]) == "True"
    tok = sum(int(r["completion_tokens"]) for r in rs)
    marks = {k: round(1000 * sum(len(p.findall(r["text"])) for r in rs) / tok, 3) for k, p in MARK_RE.items()}
    fails = [r for r in rs if not is_c(r)]
    chk = [(r, gold_in_text(r)) for r in fails]
    chk = [(r, c) for r, c in chk if c is not None]
    def frac(sel, idx):
        s = [c for r, c in chk if sel(r) and c[idx] is not None]
        return {"n_checkable": len(s), "frac": round(sum(x[idx] for x in s) / len(s), 4) if s else None}
    return {
        "records": len(rs),
        "accuracy": round(sum(map(is_c, rs)) / len(rs), 4),
        "truncated_frac": round(sum(map(is_t, rs)) / len(rs), 4),
        "tokens_all": lens(rs),
        "tokens_correct": lens([r for r in rs if is_c(r)]),
        "tokens_incorrect": lens(fails),
        "markers_per_1k_completion_tokens": marks,
        "fail_gold_boxed_in_text": {"all_fails": frac(lambda r: True, 0), "truncated": frac(is_t, 0), "finished_wrong": frac(lambda r: not is_t(r), 0)},
        "fail_gold_number_in_text": {"all_fails": frac(lambda r: True, 1), "truncated": frac(is_t, 1), "finished_wrong": frac(lambda r: not is_t(r), 1)},
        "fail_gold_3plus_digit_number_in_text": {"all_fails": frac(lambda r: True, 2), "truncated": frac(is_t, 2), "finished_wrong": frac(lambda r: not is_t(r), 2)},
    }


W6 = lambda p: [f"{p}_aime24.json", f"{p}_aime25.json", f"{p}_math500hard.json"]
groups = {
    "dev": {
        "base": (["w07t_base_dev_s0of2.json", "w07t_base_dev_s1of2.json"], {42, 43}),
        **{m: ([f"w07t_{m}_dev.json"], None) for m in
           ["W06_S01_20", "W06_S02_20", "C1_alloc", "W07_S01_20", "W07_S02_20", "T1_twin", "W06_S01_40", "W06_S02_40"]},
    },
    "w06set": {
        "base": ([f"w05t_base_{s}_seed42.json" for s in ("aime24", "aime25", "math500hard")], None),
        "W05_gptq40": (W6("w05e_gptq40"), None),
        "W06_S01_40": (W6("w06e_gptqv240"), None),
        "W06_S02_40": (W6("w06e_s02awq40"), None),
        "W06_S01_20": (W6("w06e_gptqv220"), None),
        "W06_S02_20": (W6("w06e_s02awq20"), None),
    },
    "hmmt_base": {"base_8seeds": (["fint_base_hmmt.json"], None)},
}
out = {}
for g, models in groups.items():
    out[g] = {}
    for m, (files, seeds) in models.items():
        out[g][m] = {"files": files, **stats(load(files, seeds))}
        print(g, m, out[g][m]["records"], out[g][m]["accuracy"], out[g][m]["tokens_all"]["mean"])
json.dump({"markers_regex_case_insensitive": MARKERS, "groups": out}, open(sys.argv[2], "w"), indent=1)
