"""Tests for boxed-answer extraction and answer equivalence.

A grader bug looks exactly like a damaged model: low accuracy on plausible
outputs. These run in about a second on CPU and must pass before any eval
number is believed.

    python tests/test_math_grading.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 23B1225/ on the path so the package-style import below resolves from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.math_common import (  # noqa: E402
    answers_equal, extract_boxed_answer, gsm8k_gold, summarise,
)

FAIL = 0


def check(cond, msg):
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def test_extraction():
    print("boxed extraction:")
    cases = [
        ("The answer is \\boxed{42}.", "42"),
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),            # nested braces
        ("first \\boxed{7} then \\boxed{9}", "9"),             # LAST one wins
        ("\\boxed{\\frac{a}{b} + \\frac{c}{d}}", "\\frac{a}{b} + \\frac{c}{d}"),
        ("no box here", None),
        ("", None),
        ("\\boxed{unclosed", None),
        ("\\boxed{5} tail \\boxed{unclosed", "5"),             # falls back
        ("\\boxed{(1, 2)}", "(1, 2)"),
    ]
    for text, want in cases:
        got = extract_boxed_answer(text)
        check(got == want, f"{text[:42]!r:<48} -> {got!r}")


def test_equivalence_true():
    print("\nanswer equivalence (must be TRUE):")
    same = [
        ("42", "42"),
        ("42.0", "42"),
        ("1/2", "0.5"),
        ("\\frac{1}{2}", "0.5"),
        ("\\dfrac{3}{4}", "3/4"),
        ("1,000", "1000"),
        ("x = 5", "5"),
        ("42\\%", "42"),
        ("\\left(3\\right)", "(3)"),
        ("$17$", "17"),
        ("42.", "42"),
        ("\\text{7}", "7"),
        ("2^{3}", "8"),
        ("\\sqrt{16}", "4"),
        ("\\frac{\\frac{1}{2}}{2}", "0.25"),
    ]
    for a, b in same:
        check(answers_equal(a, b), f"{a!r} == {b!r}")


def test_equivalence_false():
    print("\nanswer equivalence (must be FALSE):")
    diff = [("42", "43"), ("1/2", "1/3"), (None, "5"), ("", "5"), ("x", "y")]
    for a, b in diff:
        check(not answers_equal(a, b), f"{a!r} != {b!r}")


def test_gsm8k():
    print("\ngsm8k gold parsing:")
    check(gsm8k_gold("blah blah\n#### 72") == "72", "'#### 72' -> '72'")
    check(gsm8k_gold("steps\n#### 1,234") == "1234", "strips thousands comma")


def test_summary():
    print("\nmetrics:")
    recs = [
        {"correct": True,  "pred": "1",  "truncated": False, "completion_tokens": 100},
        {"correct": False, "pred": "2",  "truncated": False, "completion_tokens": 200},
        {"correct": False, "pred": None, "truncated": True,  "completion_tokens": 900},
        {"correct": True,  "pred": "4",  "truncated": False, "completion_tokens": 200},
    ]
    s = summarise(recs)
    check(abs(s["accuracy"] - 0.5) < 1e-9, f"accuracy {s['accuracy']}")
    check(abs(s["parse_rate"] - 0.75) < 1e-9, f"parse_rate {s['parse_rate']}")
    check(abs(s["truncation_rate"] - 0.25) < 1e-9, f"truncation {s['truncation_rate']}")
    check(abs(s["accuracy_given_parsed"] - 2 / 3) < 1e-9,
          f"accuracy_given_parsed {s['accuracy_given_parsed']:.4f}")


if __name__ == "__main__":
    test_extraction()
    test_equivalence_true()
    test_equivalence_false()
    test_gsm8k()
    test_summary()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
