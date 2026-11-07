"""Math evaluation: dataset loading, answer extraction, answer equivalence.

The official harness (lavinianongbri/cs6013) only ships a GPQA loader, which
builds A/B/C/D multiple choice and compares a single letter. Maths answers are
free-form, so grading them needs real equivalence checking: "1/2", "0.5" and
"\\frac{1}{2}" are the same answer, and a grader that string-compares them will
report a healthy model as broken.

Metrics kept deliberately parallel to the official harness:
  accuracy       fraction correct
  parse_rate     fraction where a \\boxed{...} could be extracted at all
  truncation     fraction that hit the token cap (the 32K-regime proxy)

parse_rate is the primary iteration signal: it moves earlier than accuracy
under quantisation damage and is far cheaper to read at small n.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Example:
    qid: str
    question: str
    gold: str
    prompt: str
    meta: dict = field(default_factory=dict)


MATH_INSTRUCTION = (
    "Solve the following maths problem. Reason carefully, but keep the "
    "reasoning concise. After reasoning, output the final answer on its own "
    "last line using exactly this format: \\boxed{X} where X is the final "
    "answer. Do not write anything after that line."
)


# --------------------------------------------------------------- extraction

def extract_boxed_answer(text: str) -> str | None:
    r"""Return the content of the LAST \boxed{...} in `text`, or None.

    Scans backwards, like the official harness, because the model is told to
    put its answer last and thinking traces routinely contain earlier boxed
    expressions. Brace matching is explicit: a regex cannot handle the nested
    braces in \boxed{\frac{1}{2}}.
    """
    if not text:
        return None
    marker = "\\boxed"
    idx = text.rfind(marker)
    while idx != -1:
        open_brace = text.find("{", idx)
        if open_brace != -1:
            depth = 0
            for i in range(open_brace, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[open_brace + 1:i].strip()
        # Unclosed or malformed - try the previous occurrence.
        idx = text.rfind(marker, 0, idx)
    return None


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K stores the final answer after a '####' marker."""
    return answer_field.split("####")[-1].strip().replace(",", "")


# ------------------------------------------------------------ normalisation

# Each pattern is a regex matched against the answer text. To match a literal
# backslash the regex needs two, so the Python source needs r"\\...".
_STRIP_PATTERNS = [
    (r"\\left", ""), (r"\\right", ""),
    (r"\\!", ""), (r"\\,", ""), (r"\\;", ""), (r"\\ ", " "),
    (r"\\dfrac", r"\\frac"), (r"\\tfrac", r"\\frac"),
    (r"\\%", ""), (r"%", ""),
    (r"\\\$", ""), (r"\$", ""),
    (r"\\text\{([^}]*)\}", r"\1"), (r"\\mbox\{([^}]*)\}", r"\1"),
    (r"\^\{\\circ\}", ""), (r"\^\\circ", ""),
    (r"\\qquad", " "), (r"\\quad", " "),
]


def normalise(ans) -> str:
    """Canonical string form, so obviously-equal answers compare equal."""
    if ans is None:
        return ""
    s = str(ans).strip()
    for pat, rep in _STRIP_PATTERNS:
        s = re.sub(pat, rep, s)
    s = s.strip().rstrip(".").strip()
    # "x = 5" / "answer: 5" -> "5"
    if "=" in s:
        tail = s.split("=")[-1].strip()
        if tail:
            s = tail
    s = s.replace(" ", "")
    # thousands separators, but not tuple commas like (1,2)
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _to_float(s: str):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _latex_to_expr(s: str) -> str:
    r"""Best-effort LaTeX -> sympy-parsable string.

    Deliberately does NOT depend on sympy.parsing.latex, which needs the
    antlr4 runtime that is usually absent. Handles the constructs that
    actually show up in maths answers.
    """
    prev = None
    while prev != s:                      # repeat for nested \frac
        prev = s
        s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt(\d)", r"sqrt(\1)", s)
    s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s)
    s = s.replace("^", "**")
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\[a-zA-Z]+", "", s)     # drop any remaining commands
    return s


def _sympy_equal(a: str, b: str) -> bool:
    """Symbolic fallback: 1/2 == 0.5 == \\frac{1}{2}."""
    try:
        from sympy import simplify
        from sympy.parsing.sympy_parser import parse_expr
    except ImportError:
        return False
    try:
        ea, eb = parse_expr(_latex_to_expr(a)), parse_expr(_latex_to_expr(b))
        return bool(simplify(ea - eb) == 0)
    except Exception:  # noqa: BLE001 - grading must never crash the run
        return False


def answers_equal(pred, gold) -> bool:
    """Is `pred` the same answer as `gold`?  Cheap checks first."""
    if pred is None:
        return False
    p, g = normalise(pred), normalise(gold)
    if not p:
        return False
    if p == g:
        return True
    pf, gf = _to_float(p), _to_float(g)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-6 * max(1.0, abs(gf))
    return _sympy_equal(p, g)


# --------------------------------------------------------------- datasets

# Candidate HF ids per benchmark, tried in order. Mirrors move and get gated,
# so a single hard-coded id is a liability.
_AIME_IDS = {
    "aime24": ["HuggingFaceH4/aime_2024", "Maxwell-Jia/AIME_2024",
               "AI-MO/aimo-validation-aime"],
    "aime25": ["opencompass/AIME2025", "yentinglin/aime_2025",
               "MathArena/aime_2025"],
}
_QCOLS = ("problem", "question", "Problem", "Question", "prompt")
_ACOLS = ("answer", "Answer", "solution", "Solution", "expected_answer")


def _first_col(colnames, candidates):
    for c in candidates:
        if c in colnames:
            return c
    return None


def _load_any(ids, split="test"):
    """Try each candidate id until one loads. Report which one won."""
    from datasets import load_dataset

    last = None
    for ident in ids:
        for sp in (split, "train"):
            try:
                ds = load_dataset(ident, split=sp)
                print(f"[data] loaded {ident} split={sp} n={len(ds)} "
                      f"cols={ds.column_names}")
                return ds
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                last = exc
    raise RuntimeError(f"none of {ids} could be loaded; last error: {last}")


def load_examples(name: str, limit: int | None = None, seed: int = 42,
                  min_level: int | None = None,
                  max_level: int | None = None) -> list[Example]:
    """Load a maths benchmark into a uniform shape.

    `name`: 'gsm8k', 'math500', 'math500_hard', 'aime24', 'aime25', or any HF
    dataset id exposing a problem column and an answer column.

    `min_level` / `max_level` filter MATH-500 by its difficulty label. This
    matters: measured on the Week04 RTN checkpoint, levels 1-3 showed almost no
    degradation (0.953 -> 0.907, parse rate flat) while levels 4-5 carried the
    entire signal (0.842 -> 0.667, parse 0.912 -> 0.737). Evaluating on easy
    problems burns GPU time to measure nothing.
    """
    if name.endswith(".jsonl"):
        # A Week07 problem pool (tools/build_pools.py): qid, problem, answer,
        # source, tier. Relative paths resolve from the project root.
        from pathlib import Path
        import json

        path = Path(name)
        if not path.is_absolute() and not path.exists():
            path = Path(__file__).resolve().parents[1] / name
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta = {"source": r.get("source"), "tier": r.get("tier")}
                # Final-phase HMMT pool (tools/build_final_pools.py) flags.
                meta.update({k: r[k] for k in ("holdout", "in_mid50") if k in r})
                rows.append((r["qid"], r["problem"], str(r["answer"]), meta))
        return [Example(qid=qid, question=q, gold=gold,
                        prompt=f"{MATH_INSTRUCTION}\n\nProblem:\n{q}", meta=meta)
                for qid, q, gold, meta in (rows[:limit] if limit else rows)]

    from datasets import load_dataset

    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [(str(i), r["question"], gsm8k_gold(r["answer"]), {})
                for i, r in enumerate(ds)]
    elif name in ("math500", "math500_hard"):
        if name == "math500_hard" and min_level is None:
            min_level = 4
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [(str(r.get("unique_id", i)), r["problem"], str(r["answer"]),
                 {"subject": r.get("subject"), "level": r.get("level")})
                for i, r in enumerate(ds)]
    elif name in _AIME_IDS:
        ds = _load_any(_AIME_IDS[name])
        qc = _first_col(ds.column_names, _QCOLS)
        ac = _first_col(ds.column_names, _ACOLS)
        if not qc or not ac:
            raise RuntimeError(f"{name}: cannot find problem/answer columns in "
                               f"{ds.column_names}")
        rows = [(str(r.get("id", i)), r[qc], str(r[ac]), {"level": 5, "subject": name})
                for i, r in enumerate(ds)]
    else:
        ds = load_dataset(name, split="test")
        qc = _first_col(ds.column_names, _QCOLS) or "problem"
        ac = _first_col(ds.column_names, _ACOLS) or "answer"
        rows = [(str(i), r[qc], str(r[ac]), {}) for i, r in enumerate(ds)]

    if min_level is not None or max_level is not None:
        lo = min_level if min_level is not None else -10**9
        hi = max_level if max_level is not None else 10**9
        before = len(rows)
        rows = [r for r in rows if r[3].get("level") is not None
                and lo <= r[3]["level"] <= hi]
        print(f"[data] level filter [{lo},{hi}]: {before} -> {len(rows)} examples")

    if limit and limit < len(rows):
        import random
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in idx]

    return [
        Example(qid=qid, question=q, gold=gold,
                prompt=f"{MATH_INSTRUCTION}\n\nProblem:\n{q}", meta=meta)
        for qid, q, gold, meta in rows
    ]


# ----------------------------------------------------------------- metrics

# Self-interruption markers. Measured on the Week04 checkpoint, "Wait" density
# rose 1.52x on MATH-500 levels 4-5 and 2.51x on AIME versus the uncompressed
# model, while "Alternatively", "again" and "recheck" barely moved. The
# compressed model is not reasoning differently in kind - it hesitates more,
# which inflates token count ~38%, which overruns the 32K budget, which shows
# up as truncation and then as lost accuracy.
HESITATION_MARKERS = ("Wait", "But wait", "Actually", "Alternatively",
                      "Hmm", "recheck")


def hesitation_stats(records: list[dict]) -> dict:
    """Markers per 10K generated tokens. Requires --save-text.

    This is the EARLIEST and CHEAPEST signal of quantisation damage we have.
    It is visible in a few short generations, long before parse_rate moves and
    without paying for 32K-token runs.
    """
    import re

    texts = [r["text"] for r in records if r.get("text")]
    if not texts:
        return {}
    total_tok = sum(r.get("completion_tokens", 0) for r in records if r.get("text"))
    if total_tok <= 0:
        return {}
    out = {}
    for m in HESITATION_MARKERS:
        hits = sum(len(re.findall(re.escape(m), t)) for t in texts)
        out[f"per10k_{m.replace(' ', '_')}"] = 10000.0 * hits / total_tok
    return out


def repetition_rate(text: str, n: int = 12, tail_chars: int = 6000) -> float:
    """Fraction of tail n-grams that are repeats. Detects degenerate loops.

    Note: on the measured data only 2 of 23 truncated AIME generations were
    genuine loops (rate > 0.25). Most truncations are verbose-but-coherent, so do
    not assume looping without checking this.
    """
    import re
    from collections import Counter

    words = re.findall(r"\S+", (text or "")[-tail_chars:])
    if len(words) < n + 20:
        return 0.0
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    c = Counter(grams)
    return sum(v - 1 for v in c.values() if v > 1) / len(grams)


def summarise(records: list[dict]) -> dict:
    n = len(records) or 1
    parsed = [r for r in records if r.get("pred") is not None]
    withtext = [r for r in records if r.get("text")]
    out = {
        "n": len(records),
        "accuracy": sum(bool(r["correct"]) for r in records) / n,
        "parse_rate": len(parsed) / n,
        "truncation_rate": sum(bool(r.get("truncated")) for r in records) / n,
        "accuracy_given_parsed": (
            sum(bool(r["correct"]) for r in parsed) / len(parsed) if parsed else 0.0),
        "mean_completion_tokens": (
            sum(r.get("completion_tokens", 0) for r in records) / n),
    }
    if withtext:
        loops = [repetition_rate(r["text"]) for r in withtext]
        out["mean_repetition_rate"] = sum(loops) / len(loops)
        out["degenerate_loop_count"] = sum(1 for x in loops if x > 0.25)
    out.update(hesitation_stats(records))
    return out
