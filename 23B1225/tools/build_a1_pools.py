#!/usr/bin/env python3
"""Problem pools for M-A1 (concise self-distillation).

    python tools/build_a1_pools.py      # writes data/pools/final/a1_gen_H.jsonl,
                                        # a1_sft_exclude.jsonl, a1_pools_manifest.json

a1_gen_H.jsonl - problems to generate base traces on: the HMMT-LEVEL part of
data/pools/train.jsonl, judged by how long the base model needs on them (Week07
base traces; HMMT itself: median correct solution 19K tokens):
    AIME problems 6-15 (14.6K / 20.4K)      omni_math difficulty >= 5 (15-24K)
    CMIMC 2025 (22K), SMT 2025 (15K), BRUMO 2025 (15K), AIME 2024 (15K)
left out as too easy: AIME 1-5 (10K), AMC (9K), olympiadbench (8K); apex_2025
(never solved); tier 3 (dapo). Every hmmt_eval / midterm-50 problem is removed
(same qid, same normalised text, or 8-char shingle Jaccard >= --jaccard): base
traces for those exist already (8 seeds), and only midterm-50 may be trained on.

a1_sft_exclude.jsonl - what SFT must NOT train on: every hmmt_eval problem that
is NOT a midterm-50 problem (the user allows training on midterm-50, 2026-11-17).
Used as `training/build_sft.py --include_holdout --exclude_pool` so the 9
midterm-50 problems in the holdout are kept and the other 26 holdout problems,
like the other 77 non-midterm problems, stay unseen. The clean evaluation set is
therefore hmmt_eval minus midterm-50 (103 problems).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_pools import jaccard, normalise_text, shingles  # noqa: E402

TRAIN = ROOT / "data" / "pools" / "train.jsonl"
HMMT_EVAL = ROOT / "data" / "pools" / "final" / "hmmt_eval.jsonl"
MID50 = ROOT / "data" / "pools" / "final" / "hmmt_mid50.jsonl"
EVAL = [HMMT_EVAL, MID50]
OUT = ROOT / "data" / "pools" / "final"
HARD_SOURCES = {"cmimc_2025", "smt_2025", "brumo_2025", "aime_2024"}


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def aime_number(qid: str) -> int:
    """aime_1983_2024/1986-9 -> 9, aime_1983_2024/2000-I-5 -> 5."""
    return int(qid.rsplit("-", 1)[-1])


def hmmt_level(row: dict) -> str | None:
    """The bucket of an HMMT-level problem, or None if it is not one."""
    s = row["source"]
    if s == "aime_1983_2024":
        return "aime_6_15" if aime_number(row["qid"]) >= 6 else None
    if s == "omni_math":
        d = float((row.get("meta") or {}).get("difficulty") or 0)
        return f"omni_d{int(d)}" if d >= 5 else None
    return s if s in HARD_SOURCES else None


def build(train: list[dict], evals: list[dict], thr: float) -> tuple[list[dict], dict]:
    ev_q = {r["qid"] for r in evals}
    ev_t = {normalise_text(r["problem"]) for r in evals}
    ev_s = [shingles(r["problem"]) for r in evals]
    keep, dropped = [], Counter()
    for r in train:
        if hmmt_level(r) is None:
            dropped["below HMMT level / not used"] += 1
        elif r["qid"] in ev_q:
            dropped["eval qid"] += 1
        elif normalise_text(r["problem"]) in ev_t:
            dropped["eval text"] += 1
        elif any(jaccard(shingles(r["problem"]), e) >= thr for e in ev_s):
            dropped["near-duplicate of an eval problem"] += 1
        else:
            keep.append(r)
    return keep, dict(dropped)


def usable(r: dict, cap: int) -> bool:
    return bool(r.get("correct")) and not r.get("truncated") and not r.get("skipped") \
        and int(r.get("completion_tokens", 0)) <= cap


def rest_pool(pool: list[dict], have: list[dict], done: set[str], cap: int) -> list[dict]:
    """Problems still worth generating on (2026-11-17, generation at ~1.65K tok/s): not in a
    finished shard (`done`) and without a usable trace (correct, finished, <= cap) in `have`.
    New samples on problems that already have one shortened the chosen trace by only 3%."""
    covered = {r["qid"] for r in have if usable(r, cap)}
    return [r for r in pool if r["qid"] not in done and r["qid"] not in covered]


def sft_exclude(hmmt_eval: list[dict], mid50: list[dict]) -> list[dict]:
    mq = {r["qid"] for r in mid50}
    return [r for r in hmmt_eval if r["qid"] not in mq]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jaccard", type=float, default=0.6)
    ap.add_argument("--out_dir", default=str(OUT))
    ap.add_argument("--rest", nargs="*", default=None, metavar="RESULTS",
                    help="write a1_gen_H_rest.jsonl instead: a1_gen_H minus the problems of the "
                         "--done results and minus problems with a usable trace in RESULTS")
    ap.add_argument("--done", nargs="*", default=[], help="finished generation shards (results JSON)")
    ap.add_argument("--cap", type=int, default=24000)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if a.rest is not None:
        recs = lambda ps: [r for p in ps for r in json.loads(Path(p).read_text(encoding="utf-8"))["records"]]
        done = {r["qid"] for r in recs(a.done)}
        pool = read(out / "a1_gen_H.jsonl")
        rows = rest_pool(pool, recs(a.rest + a.done), done, a.cap)
        (out / "a1_gen_H_rest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                 encoding="utf-8", newline="\n")
        man = json.loads((out / "a1_pools_manifest.json").read_text(encoding="utf-8"))
        man["a1_gen_H_rest"] = {"problems": len(rows), "from": len(pool), "done_shards": [Path(p).name for p in a.done],
                                "traces_checked": [Path(p).name for p in a.rest], "cap": a.cap,
                                "by_bucket": dict(sorted(Counter(hmmt_level(r) for r in rows).items()))}
        (out / "a1_pools_manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8",
                                                    newline="\n")
        print(json.dumps(man["a1_gen_H_rest"], indent=1))
        return
    hmmt, mid = read(HMMT_EVAL), read(MID50)
    rows, dropped = build(read(TRAIN), hmmt + mid, a.jaccard)
    excl = sft_exclude(hmmt, mid)
    for name, data in (("a1_gen_H.jsonl", rows), ("a1_sft_exclude.jsonl", excl)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data),
                                encoding="utf-8", newline="\n")
    man = {"built_by": "tools/build_a1_pools.py", "train_pool": "data/pools/train.jsonl",
           "jaccard": a.jaccard, "dropped": dropped,
           "a1_gen_H": {"problems": len(rows),
                        "by_bucket": dict(sorted(Counter(hmmt_level(r) for r in rows).items()))},
           "a1_sft_exclude": {"problems": len(excl), "holdout": sum(bool(r.get("holdout")) for r in excl),
                              "note": "hmmt_eval minus midterm-50: never trained on; the clean eval set"}}
    (out / "a1_pools_manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8",
                                                newline="\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
