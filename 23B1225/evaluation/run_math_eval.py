#!/usr/bin/env python3
"""Maths evaluation against a vLLM OpenAI-compatible server.

Mirrors the official harness's request shape exactly (same sampling
parameters, same thinking flag, same backwards \\boxed extraction) but on
maths data, which is the actual target domain. The official harness ships
GPQA Diamond only, and that is a sample, not the hidden set.

    # start vLLM first, then:
    python run_math_eval.py --dataset gsm8k   --limit 50 --model Qwen/Qwen3.5-4B
    python run_math_eval.py --dataset math500 --limit 50 --model Qwen/Qwen3.5-4B

Read parse_rate and truncation_rate alongside accuracy. Under quantisation
damage, parse_rate falls before accuracy does and truncation_rate rises first
of all - a model that has started looping runs to the token cap.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from math_common import (  # noqa: E402
    answers_equal, extract_boxed_answer, load_examples, summarise,
)

# Straight from the official evaluation config. Do not drift from these:
# a recipe tuned under different sampling is tuned for nothing.
OFFICIAL = dict(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    repetition_penalty=1.0,
    seed=42,
)


async def one(client, sem, ex, args, idx, total):
    async with sem:
        t0 = time.time()
        try:
            resp = await client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": ex.prompt}],
                max_completion_tokens=args.max_new_tokens,
                temperature=OFFICIAL["temperature"],
                top_p=OFFICIAL["top_p"],
                presence_penalty=OFFICIAL["presence_penalty"],
                seed=OFFICIAL["seed"],
                extra_body={
                    "top_k": OFFICIAL["top_k"],
                    "min_p": OFFICIAL["min_p"],
                    "repetition_penalty": OFFICIAL["repetition_penalty"],
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                timeout=args.timeout,
            )
        except Exception as exc:  # noqa: BLE001 - one bad request must not kill the run
            print(f"  [{idx}/{total}] ERROR {type(exc).__name__}: {exc}")
            return {"qid": ex.qid, "gold": ex.gold, "pred": None, "correct": False,
                    "truncated": False, "completion_tokens": 0,
                    "error": f"{type(exc).__name__}: {exc}", "seconds": time.time() - t0}

        choice = resp.choices[0]
        text = choice.message.content or ""
        # Some servers expose the thinking trace separately; the answer we grade
        # is the visible content, matching what the official harness reads.
        pred = extract_boxed_answer(text)
        correct = answers_equal(pred, ex.gold)
        rec = {
            "qid": ex.qid,
            "gold": ex.gold,
            "pred": pred,
            "correct": correct,
            "truncated": choice.finish_reason == "length",
            "completion_tokens": getattr(resp.usage, "completion_tokens", 0),
            "seconds": round(time.time() - t0, 1),
            "meta": ex.meta,
        }
        if args.save_text:
            rec["text"] = text
        mark = "OK " if correct else ("-- " if pred is not None else "?? ")
        print(f"  [{idx}/{total}] {mark} pred={str(pred)[:24]!r:<26} "
              f"gold={ex.gold[:16]!r:<18} {rec['completion_tokens']:>6} tok "
              f"{rec['seconds']:>6.1f}s" + ("  TRUNC" if rec["truncated"] else ""))
        return rec


async def run(args) -> dict:
    from openai import AsyncOpenAI

    examples = load_examples(args.dataset, limit=args.limit, seed=args.seed,
                             min_level=args.min_level, max_level=args.max_level)
    print(f"dataset {args.dataset}: {len(examples)} examples, "
          f"concurrency {args.concurrency}, cap {args.max_new_tokens} tokens")

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    records = await asyncio.gather(*[
        one(client, sem, ex, args, i + 1, len(examples))
        for i, ex in enumerate(examples)
    ])
    elapsed = time.time() - t0

    summary = summarise(list(records))
    summary["dataset"] = args.dataset
    summary["min_level"] = args.min_level
    summary["max_level"] = args.max_level
    summary["model"] = args.model
    summary["max_new_tokens"] = args.max_new_tokens
    summary["wall_clock_s"] = round(elapsed, 1)
    summary["sampling"] = OFFICIAL

    print("\n=== summary ===")
    for k in ("n", "accuracy", "parse_rate", "accuracy_given_parsed",
              "truncation_rate", "mean_completion_tokens", "wall_clock_s"):
        v = summary[k]
        print(f"  {k:<24} {v:.4f}" if isinstance(v, float) else f"  {k:<24} {v}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"summary": summary, "records": list(records)}, indent=2), encoding="utf-8")
        print(f"\nwrote {out}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="gsm8k",
                    help="gsm8k | math500 | any HF dataset id")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B",
                    help="must match vLLM --served-model-name")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=8192,
                    help="official eval uses 32000; lower it for iteration and "
                         "watch truncation_rate as the proxy")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--seed", type=int, default=42, help="example-sampling seed")
    ap.add_argument("--min-level", type=int, default=None,
                    help="MATH-500 difficulty floor. Levels 1-3 showed no "
                         "measurable degradation under RTN int4; the signal "
                         "lives at 4-5.")
    ap.add_argument("--max-level", type=int, default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--save-text", action="store_true",
                    help="store full generations (large, but the only way to "
                         "tell a repetition loop from honest long reasoning)")
    ap.add_argument("--dry-run", action="store_true",
                    help="load the data and print one prompt; no server needed")
    args = ap.parse_args()

    if args.dry_run:
        exs = load_examples(args.dataset, limit=min(args.limit, 3), seed=args.seed,
                            min_level=args.min_level, max_level=args.max_level)
        for e in exs:
            print(f"--- qid={e.qid} gold={e.gold!r} meta={e.meta}")
            print(e.prompt[:600])
            print()
        print(f"loaded {len(exs)} examples OK")
        return

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
