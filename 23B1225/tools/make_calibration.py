#!/usr/bin/env python3
"""Build GPTQ calibration traces from base-model trace files.

    python tools/make_calibration.py \
        --results results/w05t_base_aime24.json \
                  results/w05t_base_aime25.json \
                  results/w05t_base_math500hard.json \
        --output Week05/Compression_40/Submission01/compression/techniques/gptq/calibration_data/math_traces.jsonl

The inputs come from tools/generate_traces.py: the base model's completions,
generated in the graders' environment with their prompt, request and grading.

What goes in:
  * only traces that were CORRECT, NOT TRUNCATED, closed their thinking block
    and produced a \\boxed answer, with no degenerate repetition loop. These are
    validity filters: a 32K-token truncated completion is not behaviour to
    preserve, and it would dominate the token count.
  * by default, nothing is selected on hesitation (--wait_quantile 1.0),
    matching standard GPTQ practice of calibrating on unselected samples.
    --wait_quantile below 1.0 keeps only traces at or below that quantile of
    "Wait" per 10K tokens, per results file; that is an experiment, not the
    default.

Each trace is rendered as the graders will serve it: their math_instruction and
"Problem:" framing (read from the vendored eval_config.yaml), wrapped in the
model's chat template with thinking enabled, followed by the completion and the
end-of-turn token.

Writes the JSONL plus a small manifest recording every setting and count.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRADER_CONFIG = ROOT / "tests" / "fixtures" / "grader" / "eval_config.yaml"
THINK_END = "</think>"
END_OF_TURN = "<|im_end|>"


# ----------------------------------------------------------------- selection
def wait_per_10k(text: str, completion_tokens: int) -> float:
    """Occurrences of "Wait" (the marker that rose 1.5-2.5x under quantisation)
    per 10K completion tokens. Counts "But wait" once, not twice."""
    if completion_tokens <= 0:
        return float("inf")
    return 10000.0 * len(re.findall(r"\bWait\b", text)) / completion_tokens


def repetition_rate(text: str, n: int = 12, tail_chars: int = 6000) -> float:
    """Fraction of tail n-grams that are repeats. Same definition as
    evaluation/math_common.py, copied so this tool has no eval dependency."""
    from collections import Counter

    words = re.findall(r"\S+", (text or "")[-tail_chars:])
    if len(words) < n + 20:
        return 0.0
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return sum(v - 1 for v in Counter(grams).values() if v > 1) / len(grams)


def eligible(rec: dict) -> str | None:
    """Reason a record is excluded before the hesitation filter, or None."""
    text = rec.get("text") or ""
    if not text:
        return "no text saved"
    if not rec.get("correct"):
        return "incorrect"
    if rec.get("truncated"):
        return "truncated"
    if THINK_END not in text:
        return "thinking block never closed"
    if "\\boxed" not in text.split(THINK_END, 1)[1]:
        return "no boxed answer after thinking"
    return None


def select(records: list[dict], wait_quantile: float, max_repetition: float) -> tuple[list[dict], dict]:
    """Apply every filter to one results file. Returns (kept, counts)."""
    counts: dict[str, int] = {"total": len(records)}
    pool = []
    for r in records:
        why = eligible(r)
        if why:
            counts[why] = counts.get(why, 0) + 1
            continue
        rep = repetition_rate(r["text"])
        if rep > max_repetition:
            counts["repetitive"] = counts.get("repetitive", 0) + 1
            continue
        pool.append({**r, "_wait": wait_per_10k(r["text"], r.get("completion_tokens", 0)),
                     "_repetition": rep})

    if not pool:
        counts["kept"] = 0
        return [], counts
    # Nearest-rank quantile: the smallest value with at least that fraction of
    # the pool at or below it. Ties at the cutoff are all kept.
    waits = sorted(p["_wait"] for p in pool)
    rank = max(1, math.ceil(wait_quantile * len(waits)))
    cutoff = waits[min(rank, len(waits)) - 1]
    kept = [p for p in pool if p["_wait"] <= cutoff]
    counts["hesitant"] = len(pool) - len(kept)
    counts["kept"] = len(kept)
    counts["wait_per_10k_cutoff"] = round(cutoff, 3)
    return kept, counts


# ----------------------------------------------------------------- rendering
def load_grader_instruction(path: Path) -> str:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))["math_instruction"]


def grader_prompt(problem: str, math_instruction: str) -> str:
    """evaluation/common.py build_math_prompt, graders' repo, verbatim logic."""
    return f"{math_instruction}\n\nProblem:\n{problem.strip()}"


def render(tokenizer, prompt: str, completion: str) -> str:
    """Chat-templated prompt with thinking on, then the completion, then end of turn.

    vLLM returns the completion without the opening <think> the template's
    generation prompt already emitted; check rather than assume, or the trace
    would carry a doubled or missing tag.
    """
    head = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    opens_in_head = head.rstrip().endswith("<think>")
    opens_in_completion = completion.lstrip().startswith("<think>")
    if opens_in_head == opens_in_completion:
        raise ValueError(
            f"cannot place the <think> tag: generation prompt ends with it: {opens_in_head}, "
            f"completion starts with it: {opens_in_completion}")
    return head + completion + END_OF_TURN


# ----------------------------------------------------------------- driver
def build(results_paths, problem_lookup, tokenizer, math_instruction: str,
          wait_quantile: float, max_repetition: float) -> tuple[list[dict], dict]:
    """problem_lookup(dataset_name) -> {qid: problem text}."""
    traces: list[dict] = []
    per_file: dict[str, dict] = {}
    for path in results_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        dataset = data["summary"]["dataset"]
        kept, counts = select(data["records"], wait_quantile, max_repetition)
        problems = problem_lookup(dataset)
        missing = [r["qid"] for r in kept if r["qid"] not in problems]
        if missing:
            raise KeyError(f"{Path(path).name}: {len(missing)} qids not found in dataset "
                           f"'{dataset}', e.g. {missing[:3]}")
        for r in kept:
            traces.append({
                "text": render(tokenizer, grader_prompt(problems[r["qid"]], math_instruction), r["text"]),
                "dataset": dataset,
                "qid": r["qid"],
                "completion_tokens": r.get("completion_tokens"),
                "wait_per_10k": round(r["_wait"], 3),
                "repetition_rate": round(r["_repetition"], 4),
            })
        per_file[Path(path).name] = {"dataset": dataset, **counts}
    return traces, per_file


def dataset_problems(dataset: str) -> dict[str, str]:
    # The project root, so `evaluation` resolves as a package whether this file
    # runs as a script (only tools/ is on sys.path) or is imported elsewhere.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from evaluation.math_common import load_examples

    # math500_hard filters to levels 4-5 by default, and every qid in its
    # results already passed that filter, so the default is exactly right.
    return {ex.qid: ex.question for ex in load_examples(dataset, limit=None)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", nargs="+", required=True, help="baseline results JSON files")
    ap.add_argument("--output", required=True, help="JSONL to write")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--grader_config", default=str(DEFAULT_GRADER_CONFIG))
    ap.add_argument("--wait_quantile", type=float, default=1.0,
                    help="keep traces at or below this quantile of Wait-per-10K, per results file")
    ap.add_argument("--max_repetition", type=float, default=0.05)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    instruction = load_grader_instruction(Path(args.grader_config))
    traces, per_file = build(args.results, dataset_problems, tokenizer, instruction,
                             args.wait_quantile, args.max_repetition)
    if not traces:
        raise SystemExit("no traces survived the filters")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    lengths = [len(tokenizer(t["text"])["input_ids"]) for t in traces]
    manifest = {
        "results": [Path(p).name for p in args.results],
        "tokenizer": args.tokenizer,
        "grader_config": "CS6013Fall_ProjectEval@31e1a8d configs/eval_config.yaml",
        "wait_quantile": args.wait_quantile,
        "max_repetition": args.max_repetition,
        "per_file": per_file,
        "traces": len(traces),
        "rendered_tokens": {"min": min(lengths), "median": int(statistics.median(lengths)),
                            "max": max(lengths), "total": sum(lengths)},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"wrote {len(traces)} traces to {out}")


if __name__ == "__main__":
    main()
