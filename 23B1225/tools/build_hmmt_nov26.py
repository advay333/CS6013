#!/usr/bin/env python3
"""Build data/pools/final/hmmt_nov_2026.jsonl from the leaderboard cell that transcribes HMMT
November 2026 (General 10 + Theme 8 + Team 10 = 28 problems), for the last rehearsal.

    python tools/build_hmmt_nov26.py --cell ../../lb_add_hmmt_nov_2026_cell.py

The cell's ROWS list is read with ast (the cell itself is never executed). Each problem is checked
for near-duplicates (8-char shingle Jaccard >= 0.6, as build_unseen_pool.py) against every pool any
of our builds trained or calibrated on, and the result goes into the manifest.
Columns follow the graders' dataset (problem_idx, problem, answer, year, id) plus our qid/source.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_pools import jaccard, normalise_text, shingles  # noqa: E402

POOLS = ROOT / "data" / "pools"
OUT = POOLS / "final" / "hmmt_nov_2026.jsonl"
CHECK = [POOLS / "train.jsonl", POOLS / "dev_eval.jsonl", POOLS / "final" / "a1_gen_H.jsonl",
         POOLS / "final" / "hmmt_eval.jsonl", POOLS / "final" / "unseen_level.jsonl"]


def rows_from_cell(path: Path) -> list[tuple]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ROWS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"no ROWS list in {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--jaccard", type=float, default=0.6)
    a = ap.parse_args()
    rows = rows_from_cell(Path(a.cell))
    out = []
    for i, (uid, rnd, n, problem, answer) in enumerate(rows):
        out.append({"problem_idx": i + 1, "problem": problem.strip(), "answer": str(answer).strip(),
                    "year": 2026, "id": f"{i + 1}_2026", "qid": f"hmmt_nov_2026/{uid}",
                    "source": "hmmt_nov_2026", "round": rnd, "round_idx": n})
    seen = [(r["qid"], normalise_text(r["problem"]), shingles(r["problem"]))
            for p in CHECK if p.exists() for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r]
    hits = []
    for r in out:
        t, s = normalise_text(r["problem"]), shingles(r["problem"])
        best = max(((jaccard(s, ss), q) for q, tt, ss in seen), default=(0.0, None))
        if best[0] >= a.jaccard:
            hits.append({"qid": r["qid"], "near": best[1], "jaccard": round(best[0], 3)})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out),
                   encoding="utf-8", newline="\n")
    man = {"built_by": "tools/build_hmmt_nov26.py", "source": "lb_add_hmmt_nov_2026_cell.py ROWS "
           "(HMMT November 2026 official PDFs, manual LaTeX; Theme 1 and 9 and Guts left out)",
           "n": len(out), "by_round": {k: sum(r["round"] == k for r in out) for k in ("General", "Theme", "Team")},
           "checked_against": [str(p.relative_to(ROOT)).replace("\\", "/") for p in CHECK if p.exists()],
           "jaccard": a.jaccard, "near_duplicates": hits}
    OUT.with_name("hmmt_nov_2026_manifest.json").write_text(json.dumps(man, indent=1) + "\n",
                                                             encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(out)} problems {man['by_round']}; near-duplicates {hits or 'none'}")


if __name__ == "__main__":
    main()
