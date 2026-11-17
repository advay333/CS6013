#!/usr/bin/env python3
"""Generate base-model reasoning traces in the graders' exact evaluation format.

Run INSIDE the graders' environment (their pyproject: vLLM 0.22.0, torch 2.11.0
cu129, math-verify), against a vLLM server started with their flags from
eval.sh:

    python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3.5-4B \
        --served-model-name qwen-3.5-4b --tensor-parallel-size 1 \
        --dtype bfloat16 --max-model-len 33000 --language-model-only ...

then:

    python tools/generate_traces.py --dataset math500_hard --samples 4 \
        --port 8000 --output results/w05t_base_math500hard.json

What is identical to the graders, and where it comes from:
  * prompt       build_math_prompt() from their evaluation/common.py, with
                 math_instruction from their eval_config.yaml
  * request      the same chat.completions.create arguments as their
                 generate_responses(): max_tokens, temperature, top_p,
                 presence_penalty, seed, and top_k / min_p / repetition_penalty
                 / chat_template_kwargs.enable_thinking in extra_body
  * response     message.content, stripped, as they read it
  * grading      extract_boxed_answer() and answers_match() from their code
Their files are vendored under tests/fixtures/grader and imported, not copied.

What is added, because their script does not record it:
  * finish_reason and token usage, so truncated completions can be excluded
  * several samples per problem. The graders send seed 42; sample k uses seed
    42 + k, so sample 0 is exactly the request the graders would send.

Week07 problem pools (data/pools/*.jsonl, tools/build_pools.py) are accepted
as --dataset. --tiers restricts a pool to some tiers; --shard i/n takes a
disjoint 1/n of the problems so several MoLab sessions can split one pool;
--label records the model's name in the summary for evaluation/analyze_runs.py.

Progress is appended to <output>.partial.jsonl as each completion arrives, and
a rerun skips everything already there, so a dropped session loses nothing.
The final results JSON has the same shape as evaluation/run_math_eval.py
output, so tools/make_calibration.py reads it directly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRADER = ROOT / "tests" / "fixtures" / "grader"
GRADER_SEED = 42


def load_grader_module(path: Path = GRADER / "evaluation" / "common.py", name: str = "grader_common"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # Register before executing: their dataclasses, under postponed annotations,
    # look their own module up in sys.modules while the class is being built.
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def load_grader_config(path: Path = GRADER / "eval_config.yaml") -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def request_kwargs(cfg: dict, model: str, prompt: str, seed: int, max_new_tokens: int) -> dict:
    """Exactly the arguments the graders' generate_responses() passes."""
    return dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_new_tokens,
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        presence_penalty=cfg.get("presence_penalty", 1.5),
        seed=seed,
        extra_body={
            "top_k": cfg["top_k"],
            "min_p": cfg.get("min_p", 0.0),
            "repetition_penalty": cfg.get("repetition_penalty", 1.0),
            "chat_template_kwargs": {"enable_thinking": cfg["enable_thinking"]},
        },
    )


def read_partial(path: Path) -> dict[tuple[str, int], dict]:
    """Records already generated. A line that does not parse (a process killed
    mid-write, or a copy taken while a line was being appended) is skipped with
    a warning: that completion is simply generated again."""
    done, bad = {}, 0
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done[(r["qid"], r["sample"])] = r
            except (json.JSONDecodeError, KeyError, TypeError):
                bad += 1
    if bad:
        print(f"[traces] {path.name}: skipped {bad} unreadable line(s) (torn write); regenerated")
    return done


def is_permanent_rejection(exc: Exception) -> bool:
    """A request the server can NEVER serve: prompt + max_tokens exceeds the
    model's context length (HTTP 400 from vLLM). The graders send the same
    max_tokens, so such a problem fails for them too. Retrying is pointless;
    everything else (timeouts, dropped connections) stays retryable."""
    return getattr(exc, "status_code", None) == 400 and "maximum context length" in str(exc)


def skip_record(ex, k: int, exc: Exception) -> dict:
    """Stands in for a permanently rejected request, so the run can complete.
    No text and no grade: every consumer (summaries, make_calibration,
    analyze_runs, proxy_kl) excludes records with `skipped` set."""
    qid, _problem, gold, meta = ex
    return {"qid": qid, "sample": k, "seed": GRADER_SEED + k, "gold": gold, "meta": meta,
            "skipped": "context_length", "error": str(exc)[:400], "text": "", "pred": None,
            "correct": False, "truncated": False, "finish_reason": None,
            "completion_tokens": 0, "prompt_tokens": 0, "seconds": 0.0}


def generate(examples, client, grader, cfg: dict, *, model: str, samples: int,
             max_new_tokens: int, concurrency: int, partial: Path,
             timeout: float = 7200.0, logit_bias: dict | None = None,
             first_sample: int = 0) -> list[dict]:
    """examples: [(qid, problem, gold, meta)]. Returns every record, old and new.
    logit_bias (E2 only, NOT the graders' request): {token id: additive bias},
    sent as the OpenAI `logit_bias` parameter. None = the graders' request exactly.
    Sample indices are first_sample .. first_sample + samples - 1 (seed 42 + index),
    so new samples can extend an earlier run without repeating its seeds."""
    done = read_partial(partial)
    ks = range(first_sample, first_sample + samples)
    jobs = [(ex, k) for ex in examples for k in ks if (ex[0], k) not in done]
    print(f"[traces] {len(examples)} problems x {samples} samples: "
          f"{len(done)} already done, {len(jobs)} to generate")

    partial.parent.mkdir(parents=True, exist_ok=True)

    def one(ex, k):
        """Worker thread: generation ONLY. Grading must not happen here."""
        qid, problem, gold, meta = ex
        prompt = grader.build_math_prompt(problem, cfg["math_instruction"])
        t0 = time.time()
        resp = client.chat.completions.create(
            **request_kwargs(cfg, model, prompt, GRADER_SEED + k, max_new_tokens),
            **({"logit_bias": logit_bias} if logit_bias else {}), timeout=timeout)
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return {
            "qid": qid, "sample": k, "seed": GRADER_SEED + k, "gold": gold,
            "finish_reason": choice.finish_reason,
            "truncated": choice.finish_reason == "length",
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "seconds": round(time.time() - t0, 1), "meta": meta,
            "text": (choice.message.content or "").strip(),
        }

    failures = skipped = 0
    by_key = {(ex[0], k): ex for ex, k in jobs}
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(jobs) or 1))) as pool:
        futures = {pool.submit(one, ex, k): (ex[0], k) for ex, k in jobs}
        # as_completed is consumed here, on the main thread, so grading below
        # runs on the main thread too.
        for i, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]
            try:
                rec = grade(fut.result(), grader)
            except Exception as exc:  # noqa: BLE001 - keep going; a rerun retries it
                if not is_permanent_rejection(exc):
                    failures += 1
                    print(f"  [{i}/{len(jobs)}] FAILED {key}: {type(exc).__name__}: {exc}")
                    continue
                # Saved like a result, so a rerun does not send it again.
                skipped += 1
                rec = skip_record(by_key[key], key[1], exc)
                print(f"  [{i}/{len(jobs)}] SKIPPED {key}: prompt + max_tokens exceeds the "
                      f"context length (permanent; the graders' request fails the same way)")
            with open(partial, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[key] = rec
            if rec.get("skipped"):
                continue
            mark = "OK " if rec["correct"] else ("TR " if rec["truncated"] else "-- ")
            print(f"  [{i}/{len(jobs)}] {mark} qid={key[0]} s{key[1]} {rec['completion_tokens']:>6} tok "
                  f"{rec['seconds']:>6.1f}s")
    if failures:
        print(f"[traces] {failures} requests failed; rerun the same command to retry them")
    if skipped:
        print(f"[traces] {skipped} requests can never be served (context length); recorded as "
              f"skipped, not retried")

    # Re-grade everything, including records resumed from the partial file, so
    # a record graded by an older version of this script cannot slip through.
    records = [done[k] for k in sorted(done, key=lambda k: (k[0], k[1]))]
    changed = 0
    for i, r in enumerate(records):
        if r.get("skipped"):
            continue
        fresh = grade(r, grader)
        changed += int(fresh["correct"] != r.get("correct") or fresh["pred"] != r.get("pred"))
        records[i] = fresh
    if changed:
        print(f"[traces] re-grading changed {changed} resumed records")
    return records


def grade(rec: dict, grader) -> dict:
    """The graders' extraction and answer check, on the MAIN thread.

    math_verify's parse() enforces its timeout with signal.alarm, which only
    works on the main thread. Called from a worker it raises, the graders'
    answers_match catches that and returns False, and a correct answer is
    silently marked wrong. The graders themselves grade after generation, on
    the main thread; so do we.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("grade() must run on the main thread (math_verify uses signal.alarm)")
    pred = grader.extract_boxed_answer(rec["text"])
    correct = bool(grader.answers_match(prediction=pred, gold=rec["gold"])[0])
    return {**rec, "pred": pred, "correct": correct}


def select_problems(examples: list, tiers: str | None, shard: str | None) -> list:
    """Restrict a pool to some tiers and/or one shard of it. Shard i/n takes
    every n-th problem starting at i, so shards are disjoint, cover the pool,
    and each is a spread across the pool's (seeded) order."""
    if tiers:
        want = {int(t) for t in tiers.split(",")}
        examples = [e for e in examples if (e[3] or {}).get("tier") in want]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {shard}: need 0 <= i < n")
        examples = examples[i::n]
    return examples


def summarise(records: list[dict], dataset: str, cfg: dict, args, n_problems: int) -> dict:
    """Metrics over the records that were actually generated. Skipped requests
    (permanently rejected) count towards completion but not towards any metric."""
    skipped = [r for r in records if r.get("skipped")]
    attempted = len(records)
    records = [r for r in records if not r.get("skipped")]
    n = len(records) or 1
    return {
        "dataset": dataset,
        "label": getattr(args, "label", None),
        "tiers": getattr(args, "tiers", None),
        "shard": getattr(args, "shard", None),
        "n": len(records),
        "skipped": len(skipped),
        "skipped_requests": [[r["qid"], r["sample"], r["skipped"]] for r in skipped],
        "problems": n_problems,
        "samples_per_problem": args.samples,
        "first_sample": getattr(args, "first_sample", 0),
        "complete": attempted == n_problems * args.samples,
        "accuracy": sum(r["correct"] for r in records) / n,
        "parse_rate": sum(r.get("pred") is not None for r in records) / n,
        "truncation_rate": sum(r["truncated"] for r in records) / n,
        "mean_completion_tokens": sum(r["completion_tokens"] for r in records) / n,
        "model": args.model,
        "max_new_tokens": args.max_new_tokens,
        "logit_bias": getattr(args, "logit_bias", None),
        "sampling": {k: cfg.get(k) for k in ("temperature", "top_p", "top_k", "min_p",
                                              "presence_penalty", "repetition_penalty",
                                              "enable_thinking")},
        "seeds": [GRADER_SEED + getattr(args, "first_sample", 0) + k for k in range(args.samples)],
        "prompt": "graders' build_math_prompt + eval_config.yaml math_instruction (31e1a8d)",
        "grading": "graders' extract_boxed_answer + answers_match (math_verify)",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True, help="math500_hard | aime24 | aime25 | ...")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--first_sample", type=int, default=0,
                    help="index of the first sample (seed 42 + index); extends an earlier run")
    ap.add_argument("--output", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="qwen-3.5-4b", help="the server's --served-model-name")
    ap.add_argument("--max_new_tokens", type=int, default=None,
                    help="default: max_new_tokens from the graders' eval_config.yaml")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="first N problems, for a smoke run")
    ap.add_argument("--tiers", default=None, help="pool files only: e.g. 1 or 1,2")
    ap.add_argument("--shard", default=None, help="i/n: this run's disjoint share of the problems")
    ap.add_argument("--label", default=None, help="model label recorded in the summary")
    ap.add_argument("--logit_bias", default=None, type=json.loads,
                    help='E2 only: JSON {"token id": bias}; NOT the graders\' request')
    args = ap.parse_args()

    from openai import OpenAI

    sys.path.insert(0, str(ROOT / "evaluation"))
    from math_common import load_examples

    cfg = load_grader_config()
    grader = load_grader_module()
    args.max_new_tokens = args.max_new_tokens or int(cfg["max_new_tokens"])

    examples = [(e.qid, e.question, e.gold, e.meta) for e in load_examples(args.dataset, limit=None)]
    examples = select_problems(examples, args.tiers, args.shard)
    if args.limit:
        examples = examples[: args.limit]
    client = OpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="EMPTY",
                    timeout=float(cfg.get("request_timeout", 7200)))

    out = Path(args.output)
    partial = out.with_suffix(".partial.jsonl")
    records = generate(examples, client, grader, cfg, model=args.model, samples=args.samples,
                       max_new_tokens=args.max_new_tokens, concurrency=args.concurrency,
                       partial=partial, logit_bias=args.logit_bias, first_sample=args.first_sample)
    summary = summarise(records, args.dataset, cfg, args, len(examples))
    out.parent.mkdir(parents=True, exist_ok=True)
    # Compact: 1000+ completions of up to 32K tokens make an indented file
    # needlessly large for git.
    out.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False),
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sampling"}, indent=1))
    print(f"wrote {out}" + ("" if summary["complete"] else "  (INCOMPLETE: rerun to finish)"))


if __name__ == "__main__":
    main()
