#!/usr/bin/env python3
"""Build the Week07 problem pools: a held-out dev-eval pool and a tiered train pool.

    python tools/build_pools.py                    # writes data/pools/*
    python tools/build_pools.py --check            # rebuild in memory, compare to disk

Why two pools (WEEK07_PLAN.md, Phase 1):
  * dev_eval  - the problems most like the hidden set (AIME / HMMT, 2025-2026).
                Held out of calibration and distillation while recipes and
                techniques are being chosen, so our accuracy estimates are honest.
                The FINAL build adds them to training (the graders allow any
                public data).
  * train     - everything else, in priority tiers, so a trace-generation run
                that has to stop early still has the most useful problems:
                  tier 1  historic AIME, AMC 12, and 2024-25 competitions
                  tier 2  OlympiadBench (English, text-only) and Omni-MATH >= 5
                  tier 3  a seeded sample of DAPO-Math-17k
                MATH-500 is deliberately absent: saturated, no signal.

Every source is pinned to the HF commit it was read at (recorded in the
manifest and used on --check), so the pools are reproducible.

Filters, in order, each counted per source in the manifest:
  1. answer present and short (a final answer, not a proof)
  2. English only (no CJK / Cyrillic / Arabic / ... letters in the problem)
  3. the gold answer must match ITSELF under the graders' answers_match - a
     gold their grader cannot verify can never be scored correct, so it is
     useless for both evaluation and correctness-filtered calibration
  4. exact duplicates (normalised text), keeping the higher-priority copy
  5. train problems that near-duplicate a dev_eval problem (character 8-gram
     Jaccard >= 0.6) are dropped from train: leakage control for research
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "pools"
SEED = 42
DAPO_SAMPLE = 2000
OMNI_MIN_DIFFICULTY = 5.0
MAX_ANSWER_CHARS = 80
NEAR_DUP_JACCARD = 0.6

# (key, hf repo, role, tier). Order matters: earlier wins exact-duplicate ties.
SOURCES = [
    ("aime_2025", "MathArena/aime_2025", "dev_eval", 0),
    ("aime_2026", "MathArena/aime_2026", "dev_eval", 0),
    ("hmmt_feb_2025", "MathArena/hmmt_feb_2025", "dev_eval", 0),
    ("hmmt_feb_2026", "MathArena/hmmt_feb_2026", "dev_eval", 0),
    ("aime_1983_2024", "di-zhang-fdu/AIME_1983_2024", "train", 1),
    ("aime_2024", "HuggingFaceH4/aime_2024", "train", 1),
    ("amc_2022_2023", "AI-MO/aimo-validation-amc", "train", 1),
    ("hmmt_feb_2024", "MathArena/hmmt_feb_2024", "train", 1),
    ("hmmt_nov_2025", "MathArena/hmmt_nov_2025", "train", 1),
    ("brumo_2025", "MathArena/brumo_2025", "train", 1),
    ("smt_2025", "MathArena/smt_2025", "train", 1),
    ("cmimc_2025", "MathArena/cmimc_2025", "train", 1),
    ("apex_2025", "MathArena/apex_2025", "train", 1),
    ("olympiadbench_en", "Hothan/OlympiadBench", "train", 2),
    ("omni_math", "KbsdJames/Omni-MATH", "train", 2),
    ("dapo_math_17k", "BytedTsinghua-SIA/DAPO-Math-17k", "train", 3),
]

OLYMPIADBENCH_FILE = "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"
DAPO_PREFIX = ("Solve the following math problem step by step. The last line of your "
               "response should be of the form Answer: $Answer (without quotes) where "
               "$Answer is the answer to the problem.\n\n")
DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'

# Letters from scripts an English maths problem never contains. Greek is allowed.
_FOREIGN = re.compile(
    "[Ѐ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿"
    "ᄀ-ᇿ぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")


# ------------------------------------------------------------------ loading
def revision(repo: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo).sha


def load_source(key: str, repo: str, rev: str) -> list[dict]:
    """Rows as {id, problem, answer, meta}, before any filtering."""
    from datasets import load_dataset

    if key == "olympiadbench_en":
        ds = load_dataset(repo, data_files=OLYMPIADBENCH_FILE, split="train", revision=rev)
        rows = []
        for r in ds:
            if r["is_multiple_answer"] or (r["unit"] not in (None, "None", "")):
                rows.append({"id": r["id"], "problem": r["question"], "answer": None,
                             "meta": {"skip": "multiple answers or unit"}})
                continue
            ans = r["final_answer"]
            if isinstance(ans, str):
                ans = ast.literal_eval(ans) if ans.startswith("[") else [ans]
            rows.append({"id": r["id"], "problem": r["question"],
                         "answer": ans[0] if len(ans) == 1 else None,
                         "meta": {"answer_type": r["answer_type"], "subfield": r["subfield"]}})
        return rows
    if key == "omni_math":
        ds = load_dataset(repo, split="test", revision=rev)
        return [{"id": str(i), "problem": r["problem"], "answer": r["answer"],
                 "meta": {"difficulty": float(r["difficulty"]), "source": r["source"],
                          "skip": None if float(r["difficulty"]) >= OMNI_MIN_DIFFICULTY
                          else f"difficulty < {OMNI_MIN_DIFFICULTY}"}}
                for i, r in enumerate(ds)]
    if key == "dapo_math_17k":
        ds = load_dataset(repo, split="train", revision=rev)
        seen, rows = set(), []
        for r in ds:
            text = r["prompt"][0]["content"]
            if not (text.startswith(DAPO_PREFIX) and text.endswith(DAPO_SUFFIX)):
                continue
            prob = text[len(DAPO_PREFIX):-len(DAPO_SUFFIX)].strip()
            if prob in seen:                       # 1.79M rows, ~17K unique problems
                continue
            seen.add(prob)
            rows.append({"id": r["extra_info"]["index"], "problem": prob,
                         "answer": r["reward_model"]["ground_truth"], "meta": {}})
        rng = random.Random(SEED)
        rng.shuffle(rows)
        return rows[: DAPO_SAMPLE * 2]             # headroom for later filters
    if key == "aime_1983_2024":
        ds = load_dataset(repo, split="train", revision=rev)
        return [{"id": r["ID"], "problem": r["Question"], "answer": str(r["Answer"]),
                 "meta": {"year": r["Year"]}} for r in ds]
    ds = load_dataset(repo, split="train", revision=rev)
    idcol = "problem_idx" if "problem_idx" in ds.column_names else "id"
    return [{"id": str(r[idcol]), "problem": r["problem"], "answer": str(r["answer"]),
             "meta": {k: r[k] for k in ("problem_type", "year", "source") if k in r}}
            for r in ds]


# ---------------------------------------------------------------- filtering
def clean_answer(ans) -> str | None:
    if ans is None:
        return None
    s = str(ans).strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 1:
        s = s.strip("$").strip()
    # AMC golds are stored as floats ("142.0"); the graders' check does not
    # equate 142 and 142.0, so a model answering 142 would be marked wrong.
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s or None


def normalise_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def shingles(s: str, n: int = 8) -> set[str]:
    t = normalise_text(s)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def build(grader, revisions: dict[str, str] | None = None) -> tuple[dict, dict]:
    pools: dict[str, list[dict]] = {"dev_eval": [], "train": []}
    stats: dict[str, dict] = {}
    seen: dict[str, str] = {}
    revs = {}
    for key, repo, role, tier in SOURCES:
        rev = (revisions or {}).get(key) or revision(repo)
        revs[key] = rev
        rows = load_source(key, repo, rev)
        st = {"repo": repo, "revision": rev, "role": role, "tier": tier, "loaded": len(rows)}
        # qids key every trace and every resume; some sources (AMC) reuse ids.
        if len({str(r["id"]) for r in rows}) != len(rows):
            for i, r in enumerate(rows):
                r["id"] = str(i)
            st["ids"] = "row index (source ids not unique)"
        kept = []
        for r in rows:
            meta = dict(r["meta"])
            why = meta.pop("skip", None)
            ans = clean_answer(r["answer"])
            if why is None and (ans is None or len(ans) > MAX_ANSWER_CHARS):
                why = "answer missing or too long"
            if why is None and _FOREIGN.search(r["problem"]):
                why = "not English"
            if why is None and not grader.answers_match(prediction=ans, gold=ans)[0]:
                why = "gold not self-verifiable by graders' answers_match"
            norm = normalise_text(r["problem"])
            if why is None and norm in seen:
                why = f"duplicate of {seen[norm]}"
            if why:
                bucket = why.split(" of ")[0] if why.startswith("duplicate") else why
                st[bucket] = st.get(bucket, 0) + 1
                continue
            qid = f"{key}/{r['id']}"
            seen[norm] = qid
            kept.append({"qid": qid, "source": key, "tier": tier, "problem": r["problem"].strip(),
                         "answer": ans, "meta": meta})
        if key == "dapo_math_17k":
            kept = kept[:DAPO_SAMPLE]
        st["kept"] = len(kept)
        stats[key] = st
        pools[role].extend(kept)
        assert len({t["qid"] for t in kept}) == len(kept), f"{key}: duplicate qids"
        print(f"[pools] {key:<18} tier {tier} {role:<8} loaded {len(rows):>6}  kept {len(kept):>5}")

    # Leakage control: drop train problems that near-duplicate any dev problem.
    dev_sh = [(d["qid"], shingles(d["problem"])) for d in pools["dev_eval"]]
    leaks = []
    train = []
    for t in pools["train"]:
        sh = shingles(t["problem"])
        hit = next((q for q, dsh in dev_sh if jaccard(sh, dsh) >= NEAR_DUP_JACCARD), None)
        if hit:
            leaks.append({"train": t["qid"], "dev": hit})
            stats[t["source"]]["near-duplicate of dev_eval"] = \
                stats[t["source"]].get("near-duplicate of dev_eval", 0) + 1
            stats[t["source"]]["kept"] -= 1
        else:
            train.append(t)
    pools["train"] = train

    # Seeded order inside each tier, so a partial generation run is a random
    # subset of its tier rather than whatever came first in the source.
    rng = random.Random(SEED)
    by_tier: dict[int, list[dict]] = {}
    for t in pools["train"]:
        by_tier.setdefault(t["tier"], []).append(t)
    pools["train"] = []
    for tier in sorted(by_tier):
        rng.shuffle(by_tier[tier])
        pools["train"].extend(by_tier[tier])

    manifest = {
        "built_by": "tools/build_pools.py",
        "seed": SEED,
        "settings": {"dapo_sample": DAPO_SAMPLE, "omni_min_difficulty": OMNI_MIN_DIFFICULTY,
                     "max_answer_chars": MAX_ANSWER_CHARS, "near_dup_jaccard": NEAR_DUP_JACCARD,
                     "olympiadbench_file": OLYMPIADBENCH_FILE},
        "grader": "tests/fixtures/grader (CS6013Fall_ProjectEval@31e1a8d) answers_match",
        "sources": stats,
        "dev_train_near_duplicates_removed": leaks,
        "counts": {"dev_eval": len(pools["dev_eval"]), "train": len(pools["train"]),
                   "train_by_tier": {str(k): len(v) for k, v in sorted(by_tier.items())}},
        "sha256": {},
    }
    return pools, manifest


def serialise(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def windows_math_verify_without_timeout() -> None:
    """On Windows math_verify enforces its timeout by running every parse in a
    child process, which fails in this environment, so results there cannot be
    trusted. Its own no-timeout mode keeps the parsing and matching logic
    identical. Posix (MoLab, the graders) keeps the signal.alarm timeout."""
    if os.name == "posix":
        return
    import math_verify.grader as mv_grader
    import math_verify.parser as mv_parser
    from math_verify.utils import timeout

    mv_parser.timeout = mv_grader.timeout = lambda timeout_seconds=None: timeout(None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true",
                    help="rebuild at the manifest's pinned revisions and compare to disk")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "tools"))
    from generate_traces import load_grader_module

    windows_math_verify_without_timeout()
    grader = load_grader_module()
    out = Path(a.out)
    revisions = None
    if a.check:
        old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        revisions = {k: v["revision"] for k, v in old["sources"].items()}

    pools, manifest = build(grader, revisions)
    texts = {name: serialise(rows) for name, rows in pools.items()}
    manifest["sha256"] = {f"{n}.jsonl": hashlib.sha256(t.encode("utf-8")).hexdigest()
                          for n, t in texts.items()}

    if a.check:
        bad = [f for f, h in manifest["sha256"].items() if old["sha256"].get(f) != h]
        print("[pools] CHECK " + ("FAILED: " + ", ".join(bad) if bad else "PASS: identical"))
        sys.exit(1 if bad else 0)

    out.mkdir(parents=True, exist_ok=True)
    for name, t in texts.items():
        (out / f"{name}.jsonl").write_text(t, encoding="utf-8", newline="\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8", newline="\n")
    print(json.dumps(manifest["counts"], indent=1))
    print(f"[pools] {len(manifest['dev_train_near_duplicates_removed'])} train problems dropped "
          f"as near-duplicates of dev_eval; wrote {out}")


if __name__ == "__main__":
    main()
