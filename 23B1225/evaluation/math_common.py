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

def load_examples(name: str, limit: int | None = None, seed: int = 42) -> list[Example]:
    """Load a maths benchmark into a uniform shape.

    `name` is 'gsm8k', 'math500', or any HF dataset id exposing
    'problem'/'question' plus 'answer'.
    """
    from datasets import load_dataset

    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [(str(i), r["question"], gsm8k_gold(r["answer"]), {})
                for i, r in enumerate(ds)]
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [(str(r.get("unique_id", i)), r["problem"], str(r["answer"]),
                 {"subject": r.get("subject"), "level": r.get("level")})
                for i, r in enumerate(ds)]
    else:
        ds = load_dataset(name, split="test")
        qcol = "problem" if "problem" in ds.column_names else "question"
        rows = [(str(i), r[qcol], str(r["answer"]), {}) for i, r in enumerate(ds)]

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

def summarise(records: list[dict]) -> dict:
    n = len(records) or 1
    parsed = [r for r in records if r.get("pred") is not None]
    return {
        "n": len(records),
        "accuracy": sum(bool(r["correct"]) for r in records) / n,
        "parse_rate": len(parsed) / n,
        "truncation_rate": sum(bool(r.get("truncated")) for r in records) / n,
        "accuracy_given_parsed": (
            sum(bool(r["correct"]) for r in parsed) / len(parsed) if parsed else 0.0),
        "mean_completion_tokens": (
            sum(r.get("completion_tokens", 0) for r in records) / n),
    }
