"""tools/generate_traces.py, offline.

  1. The request matches the graders' generate_responses() argument for
     argument, checked by parsing their vendored source, not by trusting a copy.
  2. Sampling values come from their eval_config.yaml; sample 0 uses their seed.
  3. Generation records what calibration needs, resumes after a failure without
     duplicating work, and its output feeds tools/make_calibration.py directly.

    python tests/test_generate_traces.py
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import generate_traces as gt  # noqa: E402
import make_calibration as mc  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def grader_request_shape():
    """Keyword names of the graders' chat.completions.create call and of their
    extra_body dict, read from the vendored source."""
    tree = ast.parse((gt.GRADER / "evaluation" / "common.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "generate_responses")
    call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == "create")
    kwargs = {k.arg for k in call.keywords}
    seed = next(k.value.value for k in call.keywords if k.arg == "seed")
    extra = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "extra_body" for t in n.targets))
    extra_keys = {k.value for k in extra.keys}
    inner = next(v for k, v in zip(extra.keys, extra.values) if k.value == "chat_template_kwargs")
    return kwargs, extra_keys, {k.value for k in inner.keys}, seed


def test_request_shape() -> None:
    print("request matches the graders' generate_responses():")
    kwargs, extra_keys, inner_keys, seed = grader_request_shape()
    cfg = gt.load_grader_config()
    ours = gt.request_kwargs(cfg, "qwen-3.5-4b", "P", gt.GRADER_SEED, 32000)
    check(set(ours) == kwargs, f"top-level arguments {sorted(kwargs)}")
    check(set(ours["extra_body"]) == extra_keys, f"extra_body keys {sorted(extra_keys)}")
    check(set(ours["extra_body"]["chat_template_kwargs"]) == inner_keys, f"chat_template_kwargs {sorted(inner_keys)}")
    check(seed == gt.GRADER_SEED, f"graders' seed is {seed}, sample 0 uses it")
    check(ours["messages"] == [{"role": "user", "content": "P"}], "single user message")
    check((ours["temperature"], ours["top_p"], ours["extra_body"]["top_k"], ours["presence_penalty"],
           ours["extra_body"]["chat_template_kwargs"]["enable_thinking"]) == (1.0, 0.95, 20, 1.5, True),
          "sampling values read from their eval_config.yaml")
    check(int(cfg["max_new_tokens"]) == 32000, "their generation budget is 32000 tokens")


def test_module_loading(work: Path) -> None:
    print("\nloading a grader module from a file path:")
    # The shape that broke on MoLab: postponed annotations plus a dataclass.
    # The real common.py needs math_verify, so an equivalent module stands in.
    src = work / "shape_of_common.py"
    src.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from typing import Any\n\n"
        "@dataclass\n"
        "class EvalExample:\n"
        "    example_id: str\n"
        "    metadata: dict[str, Any]\n\n"
        "def build_math_prompt(problem: str, math_instruction: str) -> str:\n"
        "    return f'{math_instruction}\\n\\nProblem:\\n{problem.strip()}'\n",
        encoding="utf-8")
    try:
        mod = gt.load_grader_module(src, name="shape_of_common")
        ok = mod.EvalExample("q", {}).example_id == "q" and mod.build_math_prompt(" p ", "I") == "I\n\nProblem:\np"
        check(ok, "dataclass with postponed annotations loads, functions usable")
    except Exception as exc:  # noqa: BLE001
        check(False, f"raised {type(exc).__name__}: {exc}")

    try:
        import math_verify  # noqa: F401
        mod = gt.load_grader_module()
        check(callable(mod.answers_match) and callable(mod.build_math_prompt),
              "the real vendored common.py loads")
    except ImportError:
        print("  (skip) math_verify not installed here; the real common.py is loaded on MoLab")


class StubGrader:
    @staticmethod
    def build_math_prompt(problem, instruction):
        return f"{instruction}\n\nProblem:\n{problem.strip()}"

    @staticmethod
    def extract_boxed_answer(text):
        i = text.rfind("\\boxed{")
        return None if i < 0 else text[i + 7:text.find("}", i)]

    main_thread_calls = 0

    @staticmethod
    def answers_match(prediction, gold):
        # Mirrors math_verify: its signal.alarm timeout only works on the main
        # thread, and the graders' wrapper turns the failure into False.
        import threading
        if threading.current_thread() is not threading.main_thread():
            return (False, None, [], gold, [])
        StubGrader.main_thread_calls += 1
        return (prediction == gold, prediction, [], gold, [])


class StubClient:
    """Answers correctly, except: seed 44 on problem 'b' hits the length cap,
    and requests listed in fail_once raise the first time."""

    def __init__(self, fail_once=()):
        self.fail_once = set(fail_once)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        prompt = kw["messages"][0]["content"]
        qid = prompt.rsplit("\n", 1)[-1].split()[-1]
        self.calls.append((qid, kw["seed"]))
        if (qid, kw["seed"]) in self.fail_once:
            self.fail_once.discard((qid, kw["seed"]))
            raise RuntimeError("simulated dropped connection")
        truncated = qid == "b" and kw["seed"] == 44
        body = " ".join(f"t{i}" for i in range(60))
        text = f"  {body}\n</think>\n\n" + ("still thinking" if truncated else "\\boxed{7}") + "\n"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                     finish_reason="length" if truncated else "stop")],
            usage=SimpleNamespace(completion_tokens=900, prompt_tokens=80))


def test_generation(work: Path) -> None:
    print("\ngeneration, resume, and hand-off to make_calibration:")
    cfg = gt.load_grader_config()
    examples = [("a", "problem a", "7", {"level": 5}), ("b", "problem b", "7", {"level": 4})]
    partial = work / "out.partial.jsonl"

    first = StubClient(fail_once={("a", 43)})
    recs = gt.generate(examples, first, StubGrader, cfg, model="m", samples=4, max_new_tokens=32000,
                       concurrency=4, partial=partial)
    check(len(recs) == 7, f"first run: 7 of 8 saved, the failed request skipped ({len(recs)})")

    second = StubClient()
    recs = gt.generate(examples, second, StubGrader, cfg, model="m", samples=4, max_new_tokens=32000,
                       concurrency=4, partial=partial)
    check(second.calls == [("a", 43)], f"rerun sends only the missing request {second.calls}")
    check(len(recs) == 8 and len({(r['qid'], r['sample']) for r in recs}) == 8,
          "8 unique records after resume, no duplicates")
    check(sorted({r["seed"] for r in recs}) == [42, 43, 44, 45], "seeds 42..45")
    check(sum(r["correct"] for r in recs) == 7 and StubGrader.main_thread_calls > 0,
          "every correct answer graded correct: grading ran on the main thread")

    stale = partial.read_text(encoding="utf-8").splitlines()
    wrong = json.loads(stale[0])
    wrong["correct"] = not wrong["correct"]
    partial.write_text("\n".join([json.dumps(wrong)] + stale[1:]) + "\n", encoding="utf-8")
    regraded = gt.generate(examples, StubClient(), StubGrader, cfg, model="m", samples=4,
                           max_new_tokens=32000, concurrency=4, partial=partial)
    fixed = next(r for r in regraded if (r["qid"], r["sample"]) == (wrong["qid"], wrong["sample"]))
    check(fixed["correct"] != wrong["correct"], "a resumed record with a stale grade is re-graded")

    # A torn last line (killed mid-write / copied mid-append) is skipped and regenerated.
    good = partial.read_text(encoding="utf-8").splitlines()
    partial.write_text("\n".join(good[:-1]) + "\n" + good[-1][: len(good[-1]) // 2], encoding="utf-8")
    torn_key = (json.loads(good[-1])["qid"], json.loads(good[-1])["sample"])
    third = StubClient()
    recs3 = gt.generate(examples, third, StubGrader, cfg, model="m", samples=4, max_new_tokens=32000,
                        concurrency=4, partial=partial)
    check(len(third.calls) == 1 and (third.calls[0][0], third.calls[0][1] - 42) == torn_key
          and len(recs3) == 8, f"torn last line: skipped, only that request resent {third.calls}")

    # --first_sample: extend a run with new seeds, never repeating earlier ones.
    ext = work / "ext.partial.jsonl"
    fourth = StubClient()
    recs4 = gt.generate(examples, fourth, StubGrader, cfg, model="m", samples=3, max_new_tokens=32000,
                        concurrency=4, partial=ext, first_sample=1)
    check(sorted({s for _, s in fourth.calls}) == [43, 44, 45]
          and sorted({r["sample"] for r in recs4}) == [1, 2, 3],
          "first_sample=1, samples=3: samples 1..3, seeds 43..45 (seed 42 not resent)")
    a4 = SimpleNamespace(samples=3, model="m", max_new_tokens=32000, first_sample=1)
    s4 = gt.summarise(recs4, "pool", cfg, a4, len(examples))
    check(s4["complete"] and s4["seeds"] == [43, 44, 45], "summary: complete, seeds 43..45")

    b44 = next(r for r in recs if r["qid"] == "b" and r["seed"] == 44)
    check(b44["truncated"] and b44["finish_reason"] == "length" and not b44["correct"],
          "a length-capped completion is recorded as truncated")
    check(all(not r["text"].startswith(" ") and r["completion_tokens"] == 900 for r in recs),
          "text stripped as the graders strip it; token usage recorded")
    check(all(r["meta"] for r in recs) and all(r["gold"] == "7" for r in recs), "gold and metadata carried")

    args = SimpleNamespace(samples=4, model="m", max_new_tokens=32000)
    summary = gt.summarise(recs, "math500_hard", cfg, args, len(examples))
    check(summary["complete"] and summary["truncation_rate"] == 1 / 8, "summary marks the run complete")
    kept, counts = mc.select(recs, wait_quantile=1.0, max_repetition=0.05)
    check(counts["kept"] == 7 and counts.get("incorrect") == 1,
          f"make_calibration reads the records directly: {counts}")


class ContextLengthError(Exception):
    """What openai.BadRequestError looks like for the vLLM 400 seen in Run 1A."""
    status_code = 400


class RejectingClient(StubClient):
    """("b", 42) can never be served; ("a", 42) fails once with a DIFFERENT 400."""

    def __init__(self):
        super().__init__()
        self.other_400_sent = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_or_reject))

    def _create_or_reject(self, **kw):
        qid = kw["messages"][0]["content"].rsplit("\n", 1)[-1].split()[-1]
        if (qid, kw["seed"]) == ("b", 42):
            self.calls.append((qid, kw["seed"]))
            raise ContextLengthError(
                "Error code: 400 - This model's maximum context length is 33000 tokens. However, "
                "you requested 32000 output tokens and your prompt contains at least 1001 input "
                "tokens (parameter=input_tokens, value=1001)")
        if (qid, kw["seed"]) == ("a", 42) and not self.other_400_sent:
            self.other_400_sent = True
            self.calls.append((qid, kw["seed"]))
            raise ContextLengthError("Error code: 400 - some other bad request")
        return self.create(**kw)


def test_permanent_rejection(work: Path) -> None:
    print("\na request the server can never serve (prompt + max_tokens > context):")
    cfg = gt.load_grader_config()
    examples = [("a", "problem a", "7", {}), ("b", "problem b", "7", {})]
    partial = work / "reject.partial.jsonl"
    client = RejectingClient()
    recs = gt.generate(examples, client, StubGrader, cfg, model="m", samples=2,
                       max_new_tokens=32000, concurrency=2, partial=partial)
    skipped = [r for r in recs if r.get("skipped")]
    check(len(skipped) == 1 and (skipped[0]["qid"], skipped[0]["sample"]) == ("b", 0)
          and skipped[0]["skipped"] == "context_length",
          "the context-length 400 is recorded once, as skipped")
    check(not any((r["qid"], r["sample"]) == ("a", 0) for r in recs),
          "a different 400 is NOT treated as permanent: left for a retry")
    client2 = RejectingClient()
    client2.other_400_sent = True
    recs = gt.generate(examples, client2, StubGrader, cfg, model="m", samples=2,
                       max_new_tokens=32000, concurrency=2, partial=partial)
    check(("b", 42) not in client2.calls, "rerun does not resend the skipped request")
    check(client2.calls == [("a", 42)], f"rerun sends only the retryable one: {client2.calls}")
    args = SimpleNamespace(samples=2, model="m", max_new_tokens=32000)
    s = gt.summarise(recs, "x", cfg, args, len(examples))
    check(s["complete"] and s["n"] == 3 and s["skipped"] == 1
          and s["skipped_requests"] == [["b", 0, "context_length"]],
          f"complete with 3 generated + 1 skipped: n={s['n']} skipped={s['skipped']}")
    check(s["accuracy"] == 1.0 and s["truncation_rate"] < 1,
          "metrics exclude the skipped request (it is not a wrong answer)")
    kept, counts = mc.select(recs, wait_quantile=1.0, max_repetition=0.05)
    check(all(not r.get("skipped") for r in kept), "make_calibration never keeps a skipped record")
    sys.path.insert(0, str(ROOT / "evaluation"))
    import analyze_runs
    out = work / "reject.json"
    out.write_text(json.dumps({"summary": s, "records": recs}), encoding="utf-8")
    check(len(analyze_runs.load_records([str(out)])) == 3, "analyze_runs drops the skipped record")


def test_pools_and_shards() -> None:
    """The Week07 pools load through load_examples, and --tiers / --shard
    split them into disjoint pieces that cover exactly the selection."""
    print("\nWeek07 pools: loading, tiers, shards")
    sys.path.insert(0, str(ROOT / "evaluation"))
    from math_common import load_examples

    for pool, n in (("data/pools/dev_eval.jsonl", 123), ("data/pools/train.jsonl", None)):
        exs = load_examples(pool)
        check(len(exs) > 0 and (n is None or len(exs) == n), f"{pool}: {len(exs)} problems")
        check(len({e.qid for e in exs}) == len(exs), f"{pool}: qids unique")
        check(all(e.question and e.gold for e in exs), f"{pool}: every problem has text and a gold")
    train = [(e.qid, e.question, e.gold, e.meta) for e in load_examples("data/pools/train.jsonl")]
    t1 = gt.select_problems(train, "1", None)
    check(t1 and all(e[3]["tier"] == 1 for e in t1), f"--tiers 1 keeps tier 1 only ({len(t1)})")
    t12 = gt.select_problems(train, "1,2", None)
    check(len(t12) == sum(e[3]["tier"] in (1, 2) for e in train), "--tiers 1,2")
    shards = [gt.select_problems(train, "1", f"{i}/3") for i in range(3)]
    ids = [e[0] for s in shards for e in s]
    check(len(ids) == len(set(ids)) == len(t1), "3 shards are disjoint and cover tier 1")
    try:
        gt.select_problems(train, None, "3/3")
        check(False, "--shard 3/3 should be rejected")
    except SystemExit:
        check(True, "--shard i/n rejects i >= n")


if __name__ == "__main__":
    test_request_shape()
    test_pools_and_shards()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        test_module_loading(Path(d))
        test_generation(Path(d))
        test_permanent_rejection(Path(d))
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
