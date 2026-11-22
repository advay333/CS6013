#!/usr/bin/env python3
"""Build data/pools/final/unseen_level.jsonl: HMMT-level problems that no build of ours trained or
calibrated on, for the last base / 20% / 10% comparison.

    python tools/build_unseen_pool.py --beyond test.parquet --olym_easy OlymMATH-EN-EASY.jsonl

Sources (answer-only, single final answer):
  * aime_2025, aime_2026 (30 each): from data/pools/dev_eval.jsonl. Every training/calibration pool
    was drawn from data/pools/train.jsonl, which excludes dev_eval.
  * beyond_aime (100): ByteDance-Seed/BeyondAIME, data/test.parquet (CC0-1.0); integer answers.
  * olymmath_easy (100): RUC-AIBOX/OlymMATH, data/OlymMATH-EN-EASY.jsonl (MIT); AIME level per its
    authors, LaTeX answers. EN-HARD is left out: a 4B model scores near zero on it, and it would
    double the run time.

A problem is dropped if it near-duplicates (8-char shingle Jaccard >= --jaccard, the threshold
build_a1_pools.py uses) anything in train.jsonl, the A1 generation pool, or hmmt_eval.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_pools import jaccard, normalise_text, shingles  # noqa: E402

POOLS = ROOT / "data" / "pools"
OUT = POOLS / "final" / "unseen_level.jsonl"
TRAINED = [POOLS / "train.jsonl", POOLS / "final" / "a1_gen_H.jsonl", POOLS / "final" / "hmmt_eval.jsonl"]


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def row(source: str, i: int, problem: str, answer, meta: dict | None = None) -> dict:
    return {"answer": str(answer).strip(), "meta": meta or {}, "problem": problem.strip(),
            "qid": f"{source}/{i}", "source": source, "tier": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beyond", required=True, help="BeyondAIME data/test.parquet")
    ap.add_argument("--olym_easy", required=True, help="OlymMATH data/OlymMATH-EN-EASY.jsonl")
    ap.add_argument("--jaccard", type=float, default=0.6)
    a = ap.parse_args()

    import pyarrow.parquet as pq

    rows = [r for r in read(POOLS / "dev_eval.jsonl") if r["source"] in ("aime_2025", "aime_2026")]
    rows += [row("beyond_aime", i + 1, r["problem"], r["answer"])
             for i, r in enumerate(pq.read_table(a.beyond).to_pylist())]
    rows += [row("olymmath_easy", i + 1, r["problem"], r["answer"],
                 {"subject": r.get("subject"), "unique_id": r.get("unique_id")})
             for i, r in enumerate(read(Path(a.olym_easy)))]

    seen = [(r["qid"], normalise_text(r["problem"]), shingles(r["problem"])) for p in TRAINED for r in read(p)]
    keep, dropped, texts = [], [], set()
    for r in rows:
        t, s = normalise_text(r["problem"]), shingles(r["problem"])
        hit = next((q for q, tt, ss in seen if tt == t or jaccard(s, ss) >= a.jaccard), None)
        if hit or t in texts or not r["answer"]:
            dropped.append({"qid": r["qid"], "why": f"near-duplicate of {hit}" if hit else "duplicate/empty"})
            continue
        texts.add(t)
        keep.append(r)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in keep),
                   encoding="utf-8", newline="\n")
    manifest = {"built_by": "tools/build_unseen_pool.py", "jaccard": a.jaccard,
                "checked_against": [str(p.relative_to(ROOT)).replace("\\", "/") for p in TRAINED],
                "by_source": dict(Counter(r["source"] for r in keep)), "dropped": dropped,
                "sources": {"beyond_aime": "hf://datasets/ByteDance-Seed/BeyondAIME data/test.parquet (CC0-1.0)",
                            "olymmath_easy": "hf://datasets/RUC-AIBOX/OlymMATH data/OlymMATH-EN-EASY.jsonl (MIT)",
                            "aime_2025/2026": "data/pools/dev_eval.jsonl"}}
    OUT.with_name("unseen_level_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n",
                                                            encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(keep)} problems {manifest['by_source']}; dropped {len(dropped)}")
    for d in dropped:
        print("  dropped", d)


if __name__ == "__main__":
    main()
