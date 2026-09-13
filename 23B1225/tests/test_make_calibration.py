"""tools/make_calibration.py: filters, prompt, rendering. No network.

A stub tokenizer stands in for Qwen's chat template, and problem text is looked
up from a stub, so this runs offline against the real baseline results files.

    python tests/test_make_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_calibration as mc  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


class StubTokenizer:
    def __init__(self, generation_prompt_opens_think: bool = True):
        self.opens = generation_prompt_opens_think

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking
        return (f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n"
                + ("<think>\n" if self.opens else ""))


def rec(qid, correct=True, truncated=False, waits=0, tokens=10000, answer=True, closed=True):
    body = " ".join(f"step{i}" for i in range(200)) + " Wait," * waits
    text = body + ("\n</think>\n\n" if closed else "") + ("\\boxed{1}" if answer else "done")
    return {"qid": qid, "correct": correct, "truncated": truncated, "text": text,
            "completion_tokens": tokens}


def test_filters() -> None:
    print("record filters:")
    records = [rec("ok0"), rec("bad", correct=False), rec("trunc", truncated=True),
               rec("open", closed=False), rec("nobox", answer=False),
               rec("loop"), rec("w1", waits=1), rec("w5", waits=5), rec("w9", waits=9)]
    records[5]["text"] = "x " * 20 + ("the same twelve words again and again in a loop here now " * 60) \
        + "\n</think>\n\\boxed{1}"
    kept, counts = mc.select(records, wait_quantile=0.5, max_repetition=0.05)
    ids = sorted(r["qid"] for r in kept)
    check(counts["incorrect"] == 1 and counts["truncated"] == 1, "incorrect and truncated dropped")
    check(counts["thinking block never closed"] == 1 and counts["no boxed answer after thinking"] == 1,
          "unclosed thinking and missing boxed answer dropped")
    check(counts.get("repetitive") == 1, "degenerate loop dropped")
    check(ids == ["ok0", "w1"] and counts["hesitant"] == 2,
          f"median Wait cutoff keeps the calmer half: kept {ids}, cutoff {counts['wait_per_10k_cutoff']}")
    all_kept, _ = mc.select(records, wait_quantile=1.0, max_repetition=0.05)
    check(len(all_kept) == 4, "quantile 1.0 keeps every otherwise-eligible trace")
    check(mc.wait_per_10k("But wait. Wait! Waiting.", 10000) == 1.0,
          "'Wait' counted as a word, case-sensitive: 'But wait' and 'Waiting' do not count")


def test_prompt_and_render() -> None:
    print("\nprompt and rendering:")
    instruction = mc.load_grader_instruction(mc.DEFAULT_GRADER_CONFIG)
    check(instruction.startswith("Answer the following mathematics problem.") and instruction.endswith("line.\n"),
          "graders' math_instruction read verbatim from the vendored config")
    p = mc.grader_prompt("  What is 1+1?\n", instruction)
    check(p == instruction + "\n\nProblem:\nWhat is 1+1?", "graders' build_math_prompt framing, problem stripped")

    out = mc.render(StubTokenizer(True), p, "thinking\n</think>\n\n\\boxed{2}")
    check(out.count("<think>") == 1 and out.endswith("\\boxed{2}<|im_end|>"),
          "one <think>, completion, end-of-turn token")
    check(raises(lambda: mc.render(StubTokenizer(True), p, "<think>thinking</think>"), ValueError),
          "refuses a doubled <think>")
    check(raises(lambda: mc.render(StubTokenizer(False), p, "thinking</think>"), ValueError),
          "refuses a missing <think>")


def test_real_results() -> None:
    print("\nagainst the real baseline results (stub tokenizer and problems):")
    paths = [ROOT / "results" / f for f in ("w05h_baseline_math500hard.json", "w05h_baseline_aime24.json",
                                            "w05h_baseline_gsm8k_smoke.json")]
    import json
    qids = {p.name: [r["qid"] for r in json.loads(p.read_text(encoding="utf-8"))["records"]] for p in paths}
    by_dataset = {"math500_hard": qids[paths[0].name], "aime24": qids[paths[1].name], "gsm8k": qids[paths[2].name]}
    traces, per_file = mc.build(paths, lambda ds: {q: f"problem {q}" for q in by_dataset[ds]},
                                StubTokenizer(True), "INSTR", 0.5, 0.05)
    kept = {k: v["kept"] for k, v in per_file.items()}
    check(kept == {"w05h_baseline_math500hard.json": 88, "w05h_baseline_aime24.json": 9,
                   "w05h_baseline_gsm8k_smoke.json": 9}, f"deterministic selection {kept}")
    check(all(t["text"].count("<think>") == 1 and t["text"].count("</think>") == 1 for t in traces),
          f"all {len(traces)} traces have exactly one thinking block")
    check(raises(lambda: mc.build(paths[:1], lambda ds: {}, StubTokenizer(True), "I", 0.5, 0.05), KeyError),
          "a qid missing from the dataset is an error, not a silent skip")


if __name__ == "__main__":
    test_filters()
    test_prompt_and_render()
    test_real_results()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
