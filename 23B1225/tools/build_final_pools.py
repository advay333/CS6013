#!/usr/bin/env python3
"""Build the final-phase HMMT evaluation pool and its method-selection holdout.

    python tools/build_final_pools.py            # writes data/pools/final/*
    python tools/build_final_pools.py --check    # rebuild at pinned revisions, compare

FINAL_PLAN.md P0.1 (decided with the user, 2026-11-07):
  * ALL HMMT may be used for calibration and training: the hidden final set is a
    mix of recent-year HMMT problems, and we want the model to learn that style.
  * hmmt_eval   - every HMMT problem we evaluate on: HMMT February 2023, 2024,
                  2025, 2026 and HMMT November 2025 (MathArena, pinned revisions).
                  `in_mid50` marks the 50 problems of the graders' midterm set
                  (tests/fixtures/grader_midsem/datasets/hmmt_feb_50).
  * holdout     - a fixed, seeded slice of hmmt_eval (HOLDOUT_PER_SOURCE per
                  contest-year), kept OUT of SFT / distillation data while methods
                  are being chosen (calibration may use it). Every evaluation
                  reports holdout and trained-on problems separately. The final
                  build folds it back in and must pass the fold-in gate
                  (FINAL_PLAN.md Phase 4).

qids reuse build_pools.py's scheme (`<source>/<problem_idx>`), so existing Week07
traces of HMMT Feb 2024 / 2025 / 2026 and Nov 2025 join on qid. Same filters as
build_pools.py (short answer, English, gold self-verifiable by the graders'
answers_match); every drop is counted in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "pools" / "final"
MID50 = ROOT / "tests" / "fixtures" / "grader_midsem" / "datasets" / "hmmt_feb_50"
SEED = 20261107
HOLDOUT_PER_SOURCE = 7          # 5 contest-years x 7 = 35 holdout problems

SOURCES = [
    ("hmmt_feb_2023", "MathArena/hmmt_feb_2023"),
    ("hmmt_feb_2024", "MathArena/hmmt_feb_2024"),
    ("hmmt_feb_2025", "MathArena/hmmt_feb_2025"),
    ("hmmt_feb_2026", "MathArena/hmmt_feb_2026"),
    ("hmmt_nov_2025", "MathArena/hmmt_nov_2025"),
]

# Pinned where the latest revision is not what the graders used: MathArena reworded
# hmmt_feb_2026/25 after 02fba4f; that older wording is the graders' midterm text
# and the one our Week07 base traces were generated from.
PINNED = {"hmmt_feb_2026": "02fba4f74d8e68e73e66a02d540fd979c05c274c"}

sys.path.insert(0, str(ROOT / "tools"))
from build_pools import (  # noqa: E402
    MAX_ANSWER_CHARS, _FOREIGN, clean_answer, load_source, normalise_text, revision,
    serialise, windows_math_verify_without_timeout,
)


def load_mid50() -> list[dict]:
    from datasets import load_from_disk

    return [dict(r) for r in load_from_disk(str(MID50))["train"]]


def build(grader, revisions: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    # Midterm problems are matched by (year, problem number) - one 2026 problem is
    # worded differently in MathArena's copy - and the golds must agree.
    mid = {(f"hmmt_feb_{r['year']}", str(r["problem_idx"])): r for r in load_mid50()}
    rows, stats, seen = [], {}, {}
    for key, repo in SOURCES:
        rev = (revisions or {}).get(key) or PINNED.get(key) or revision(repo)
        src = load_source(key, repo, rev)
        st = {"repo": repo, "revision": rev, "loaded": len(src)}
        for r in src:
            ans = clean_answer(r["answer"])
            why = None
            if ans is None or len(ans) > MAX_ANSWER_CHARS:
                why = "answer missing or too long"
            elif _FOREIGN.search(r["problem"]):
                why = "not English"
            elif not grader.answers_match(prediction=ans, gold=ans)[0]:
                why = "gold not self-verifiable by graders' answers_match"
            norm = normalise_text(r["problem"])
            if why is None and norm in seen:
                why = "duplicate"
            if why:
                st[why] = st.get(why, 0) + 1
                continue
            m = mid.get((key, str(r["id"])))
            if m is not None and not grader.answers_match(prediction=ans, gold=str(m["answer"]))[0]:
                raise SystemExit(f"{key}/{r['id']}: our gold {ans!r} != midterm gold {m['answer']!r}")
            seen[norm] = f"{key}/{r['id']}"
            rows.append({"qid": f"{key}/{r['id']}", "source": key, "problem": r["problem"].strip(),
                         "answer": ans, "in_mid50": m is not None,
                         "mid50_id": m["id"] if m is not None else None,
                         "mid50_text_differs": (m is not None
                                                and normalise_text(m["problem"]) != norm),
                         "holdout": False})
            if m is not None:
                rows[-1]["mid50_problem"] = m["problem"].strip()
        st["kept"] = sum(1 for x in rows if x["source"] == key)
        stats[key] = st
        print(f"[final pools] {key:<14} loaded {len(src):>3}  kept {st['kept']:>3}")

    matched = {x["mid50_id"] for x in rows if x["in_mid50"]}
    missing = sorted({r["id"] for r in mid.values()} - matched)
    if missing:
        raise SystemExit(f"midterm problems not found in the MathArena sources: {missing}")

    # Holdout: a fixed seeded sample per contest-year (stratified), chosen once.
    rng = random.Random(SEED)
    for key, _ in SOURCES:
        qids = sorted(x["qid"] for x in rows if x["source"] == key)
        for q in rng.sample(qids, min(HOLDOUT_PER_SOURCE, len(qids))):
            next(x for x in rows if x["qid"] == q)["holdout"] = True

    hold = [x for x in rows if x["holdout"]]
    manifest = {
        "built_by": "tools/build_final_pools.py", "seed": SEED,
        "holdout_per_source": HOLDOUT_PER_SOURCE,
        "grader": "tests/fixtures/grader (CS6013Fall_ProjectEval@31e1a8d) answers_match",
        "mid50": "tests/fixtures/grader_midsem/datasets/hmmt_feb_50 (lavinianongbri/cs6013@0a7f184)",
        "sources": stats,
        "counts": {"hmmt_eval": len(rows), "holdout": len(hold),
                   "mid50": sum(x["in_mid50"] for x in rows),
                   "mid50_in_holdout": sum(x["in_mid50"] for x in hold),
                   "by_source": {k: sum(x["source"] == k for x in rows) for k, _ in SOURCES}},
        "holdout_qids": sorted(x["qid"] for x in hold),
        "sha256": {},
    }
    return rows, manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    from generate_traces import load_grader_module

    windows_math_verify_without_timeout()
    grader = load_grader_module()
    out = Path(a.out)
    revisions = None
    if a.check:
        old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        revisions = {k: v["revision"] for k, v in old["sources"].items()}

    rows, manifest = build(grader, revisions)
    # hmmt_mid50 carries the graders' exact wording (what their eval sends).
    mid_rows = [{**{k: v for k, v in x.items() if k != "mid50_problem"},
                 "problem": x["mid50_problem"]} for x in rows if x["in_mid50"]]
    texts = {"hmmt_eval.jsonl": serialise(rows), "hmmt_mid50.jsonl": serialise(mid_rows)}
    manifest["sha256"] = {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()}

    if a.check:
        bad = [n for n, h in manifest["sha256"].items() if old["sha256"].get(n) != h]
        print("[final pools] CHECK " + ("FAILED: " + ", ".join(bad) if bad else "PASS: identical"))
        sys.exit(1 if bad else 0)

    out.mkdir(parents=True, exist_ok=True)
    for n, t in texts.items():
        (out / n).write_text(t, encoding="utf-8", newline="\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8", newline="\n")
    print(json.dumps(manifest["counts"], indent=1))


if __name__ == "__main__":
    main()
