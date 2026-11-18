#!/usr/bin/env python3
"""Select base-model traces for SFT / distillation and tokenise them.

    python training/build_sft.py --results results/fint_base_hmmt.json \\
        results/w07t_base_train_t1_s0of2.json ... \\
        --pools data/pools/final/hmmt_eval.jsonl data/pools/train.jsonl \\
        --tokenizer <base dir> --policy shortest --per_problem 1 \\
        --max_completion 16000 --out results/sft_shortest.pt

FINAL_PLAN.md P0.7 / M-A1. Output is the proxy's `prepare` format
({"seqs": [{key, qid, ids, start}], "special": ...}), so the same file feeds
`training/train.py` (SFT) and `evaluation/proxy_kl.py base` (a top-K teacher
cache for KL training, aligned token for token).

Selection, per problem, over generate_traces.py records:
  * only correct, finished samples (not truncated, `</think>` present) whose
    completion is at most --max_completion tokens;
  * --policy shortest     the --per_problem shortest of those (M-A1's
                          "shortest correct", ties broken by lowest seed);
    --policy all_correct  every one of them;
  * the method-selection holdout (data/pools/final/hmmt_eval.jsonl `holdout`) is
    ALWAYS excluded unless --include_holdout (the final build, FINAL_PLAN Phase 4),
    matched by qid AND by normalised problem text (a problem may appear in two
    pools under different qids);
  * --exclude_pool P drops every problem of pool P the same way (e.g. all of
    hmmt_eval, for a clean held-out experiment);
  * --holdout_only keeps ONLY the holdout problems (an evaluation set of unseen
    problems for train.py --eval_seqs).
A manifest (counts, tokens, length quantiles, per source) is written next to --out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL_POOL = ROOT / "data" / "pools" / "final" / "hmmt_eval.jsonl"
THINK_END = "</think>"


def read_pool(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def normalise(text: str) -> str:
    sys.path.insert(0, str(ROOT / "tools"))
    from build_pools import normalise_text

    return normalise_text(text)


def excluded_set(pools: list[list[dict]]) -> tuple[set[str], set[str]]:
    """qids and normalised texts to exclude."""
    qids, texts = set(), set()
    for rows in pools:
        for r in rows:
            qids.add(r["qid"])
            texts.add(normalise(r["problem"]))
    return qids, texts


def select_traces(records: list[dict], problems: dict[str, str], policy: str, per_problem: int,
                  max_completion: int, exclude_qids: set[str], exclude_texts: set[str]
                  ) -> tuple[list[dict], dict]:
    """Pure selection (no tokeniser). Returns (chosen records, drop counts)."""
    drops = defaultdict(int)
    by_q = defaultdict(list)
    for r in records:
        q = r["qid"]
        if r.get("skipped"):
            drops["skipped"] += 1
        elif q not in problems:
            drops["problem not in --pools"] += 1
        elif q in exclude_qids or normalise(problems[q]) in exclude_texts:
            drops["excluded (holdout / --exclude_pool)"] += 1
        elif not r.get("correct"):
            drops["incorrect"] += 1
        elif r.get("truncated") or THINK_END not in (r.get("text") or ""):
            drops["truncated or unclosed"] += 1
        elif r["completion_tokens"] > max_completion:
            drops["longer than --max_completion"] += 1
        else:
            by_q[q].append(r)
    chosen = []
    for q in sorted(by_q):
        # One record per distinct TRACE: the same trace may come from two files. Keyed on
        # (sample, text), not the sample alone - different models' files share sample indices
        # (base's sample 0 and A1's sample 0 of one problem are different traces; 2026-11-18).
        uniq = {(r["sample"], r.get("text")): r for r in by_q[q]}
        rs = sorted(uniq.values(), key=lambda r: (r["completion_tokens"], r["sample"], r.get("_file", "")))
        chosen += rs[:per_problem] if policy == "shortest" else rs
    return chosen, dict(drops)


def pick_calibration(chosen: list[dict], n: int, min_completion: int, seed: int) -> list[dict]:
    """GPTQ / head-penalty calibration from the SFT set itself: `n` traces drawn at random (seeded)
    from those with at least `min_completion` completion tokens (the long, late-in-chain part
    is what the quantiser must preserve). Fewer if fewer qualify."""
    import random

    pool = sorted((r for r in chosen if r["completion_tokens"] >= min_completion),
                  key=lambda r: (r["qid"], r["sample"], r.get("_file", "")))
    random.Random(seed).shuffle(pool)
    return pool[:n]


def sibling(out: str, suffix: str) -> Path:
    """<out without .pt> + suffix (never with_suffix: names may hold dots)."""
    return Path((out[:-3] if out.endswith(".pt") else out) + suffix)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--pools", nargs="+", required=True, help="pools holding the problem texts")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--policy", choices=("shortest", "all_correct"), default="shortest")
    ap.add_argument("--per_problem", type=int, default=1)
    ap.add_argument("--max_completion", type=int, default=16000)
    ap.add_argument("--include_holdout", action="store_true",
                    help="final build only (FINAL_PLAN Phase 4 fold-in)")
    ap.add_argument("--exclude_pool", nargs="*", default=[])
    ap.add_argument("--holdout_only", action="store_true",
                    help="keep only holdout problems (an --eval_seqs set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib_out", default=None,
                    help="also write GPTQ calibration JSONL ({'text': rendered trace}) drawn from the "
                         "chosen traces (tools/make_calibration.py rendering)")
    ap.add_argument("--calib_n", type=int, default=128)
    ap.add_argument("--calib_min_completion", type=int, default=12000)
    ap.add_argument("--calib_seed", type=int, default=42)
    a = ap.parse_args()

    problems = {}
    for p in a.pools:
        for r in read_pool(p):
            problems.setdefault(r["qid"], r["problem"])
    excl = [read_pool(p) for p in a.exclude_pool]
    hold = [r for r in read_pool(FINAL_POOL) if r["holdout"]]
    if a.holdout_only:
        hold_t = {normalise(r["problem"]) for r in hold}
        keep_q = {r["qid"] for r in hold} | {q for q, t in problems.items() if normalise(t) in hold_t}
        problems = {q: t for q, t in problems.items() if q in keep_q}
    elif not a.include_holdout:
        excl.append(hold)
    ex_q, ex_t = excluded_set(excl)

    records = []
    for path in a.results:
        for r in json.loads(Path(path).read_text(encoding="utf-8"))["records"]:
            r["_file"] = Path(path).name
            records.append(r)
    chosen, drops = select_traces(records, problems, a.policy, a.per_problem,
                                  a.max_completion, ex_q, ex_t)

    sys.path.insert(0, str(ROOT / "evaluation"))
    sys.path.insert(0, str(ROOT / "tools"))
    from make_calibration import DEFAULT_GRADER_CONFIG, grader_prompt, load_grader_instruction, render
    from proxy_kl import IM_END, THINK_END as TE, tokenize_trace
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    instruction = load_grader_instruction(DEFAULT_GRADER_CONFIG)
    seqs = []
    for r in chosen:
        ids, start = tokenize_trace(tok, grader_prompt(problems[r["qid"]], instruction), r["text"])
        seqs.append({"key": f"{r['qid']}#{r['sample']}", "qid": r["qid"], "ids": ids,
                     "start": start})
    comp = [len(s["ids"]) - s["start"] for s in seqs]
    prep = {"seqs": seqs, "special": {"think_end": tok.convert_tokens_to_ids(TE),
                                      "im_end": tok.convert_tokens_to_ids(IM_END)},
            "completion_tokens": sum(comp), "results": [Path(p).name for p in a.results]}

    import torch

    torch.save(prep, a.out)
    src = defaultdict(int)
    for s in seqs:
        src[s["qid"].split("/")[0]] += 1
    q = statistics.quantiles(comp, n=10) if len(comp) > 1 else comp
    manifest = {"out": Path(a.out).name, "policy": a.policy, "per_problem": a.per_problem,
                "max_completion": a.max_completion, "include_holdout": a.include_holdout,
                "holdout_only": a.holdout_only,
                "exclude_pool": a.exclude_pool, "records_read": len(records),
                "traces": len(seqs), "problems": len({s["qid"] for s in seqs}),
                "completion_tokens": sum(comp), "total_tokens": sum(len(s["ids"]) for s in seqs),
                "completion_len_deciles": [round(x) for x in q],
                "completion_len_median": statistics.median(comp) if comp else None,
                "by_source": dict(sorted(src.items())), "drops": drops,
                "excluded_qids": len(ex_q),
                "by_file": dict(sorted(Counter(r.get("_file", "?") for r in chosen).items()))}
    if a.calib_out:
        cal = pick_calibration(chosen, a.calib_n, a.calib_min_completion, a.calib_seed)
        with open(a.calib_out, "w", encoding="utf-8", newline="\n") as f:
            for r in cal:
                text = render(tok, grader_prompt(problems[r["qid"]], instruction), r["text"])
                f.write(json.dumps({"text": text, "qid": r["qid"], "sample": r["sample"],
                                    "file": r.get("_file"), "completion_tokens": r["completion_tokens"]},
                                   ensure_ascii=False) + "\n")
        manifest["calibration"] = {"out": Path(a.calib_out).name, "traces": len(cal), "n": a.calib_n,
                                   "min_completion": a.calib_min_completion, "seed": a.calib_seed,
                                   "eligible": sum(r["completion_tokens"] >= a.calib_min_completion
                                                   for r in chosen)}
    print(json.dumps(manifest, indent=1))
    # the chosen problems (after the print: long); the notebook derives the unseen set from it
    manifest["qids"] = sorted({s["qid"] for s in seqs})
    sibling(a.out, ".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8",
                                                newline="\n")


if __name__ == "__main__":
    main()
