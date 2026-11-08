#!/usr/bin/env python3
"""E8: how short can base reasoning get before accuracy drops? (thinking budget)

    python tools/think_budget.py --traces results/fint_base_hmmt.json \\
        --tokenizer <base dir> --caps 4096,8192,12288,16384,24576 --samples 0,1,2,3 \\
        --output results/fint_e8_think_budget.json --report results/fin_e8_think_budget

FINAL_PLAN.md E8. Run inside the graders' venv against a vLLM server serving the
BASE model with the graders' line (as tools/generate_traces.py). No new reasoning
is generated: each P0.2 base sample (graders' request, seed 42 + k, 32K tokens)
is replayed up to a thinking budget of C tokens, then forced to answer:

  * if the sample closed its thinking (</think>) before C tokens, nothing
    changes - its recorded result stands (a budget would not have touched it);
  * otherwise its first C completion tokens are kept, the budget phrase Qwen
    documents for Qwen3 thinking budgets is appended
        "\\n\\nConsidering the limited time by the user, I have to give the
         solution based on the thinking directly now.\\n</think>\\n\\n"
    and the model continues from there (raw-token /v1/completions, the
    graders' sampling, same seed, up to --max_answer tokens). The graded text
    is the kept reasoning + phrase + continuation, exactly what the graders'
    extract_boxed_answer would read.

So accuracy at cap C = what this model would score if its thinking were cut at
C tokens. It bounds what a "be concise" method (M-A) can reach by stopping
early, and shows where accuracy starts to fall. presence_penalty only counts
the continuation's own tokens (the server sees the kept reasoning as prompt);
that is the one difference from a model that stopped by itself.

Progress goes to <output>.partial.jsonl; a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "evaluation"))

FORCE = ("\n\nConsidering the limited time by the user, I have to give the solution based on "
         "the thinking directly now.\n</think>\n\n")
POOL = ROOT / "data" / "pools" / "final" / "hmmt_eval.jsonl"


def strip_end(comp_ids: list[int], im_end: int) -> list[int]:
    """Drop the end-of-turn render() appends (<|im_end|> and what follows it)."""
    tail = comp_ids[-3:]
    if im_end in tail:
        return comp_ids[:len(comp_ids) - len(tail) + tail.index(im_end)]
    return comp_ids


def plan(comp_ids: list[int], think_end: int, im_end: int, cap: int) -> tuple[str, list[int] | None]:
    """('natural', None) if </think> lies inside the first `cap` tokens, else
    ('forced', the kept first `cap` completion tokens)."""
    ids = strip_end(comp_ids, im_end)
    if think_end in ids and ids.index(think_end) < cap:
        return "natural", None
    return "forced", ids[:cap]


def think_tokens(comp_ids: list[int], think_end: int) -> int:
    return comp_ids.index(think_end) if think_end in comp_ids else len(comp_ids)


def request_body(cfg: dict, prompt_ids: list[int], seed: int, max_tokens: int) -> dict:
    return {"model": "qwen-3.5-4b", "prompt": prompt_ids, "max_tokens": max_tokens,
            "temperature": cfg["temperature"], "top_p": cfg["top_p"], "top_k": cfg["top_k"],
            "min_p": cfg.get("min_p", 0.0), "presence_penalty": cfg.get("presence_penalty", 1.5),
            "repetition_penalty": cfg.get("repetition_penalty", 1.0), "seed": seed}


def report(records: list[dict], base: dict, caps: list[int], pool: dict) -> dict:
    """records: one per (qid, sample, cap). base: {(qid, sample): original record}."""
    from analyze_runs import bootstrap_mean

    out = {"caps": {}, "n_samples": len(base)}
    keys = sorted(base)
    acc32 = statistics.fmean(bool(base[k]["correct"]) for k in keys)
    out["original_32k"] = {"accuracy": acc32,
                           "truncation": statistics.fmean(bool(base[k]["truncated"]) for k in keys)}
    by = {(r["qid"], r["sample"], r["cap"]): r for r in records}
    for cap in caps:
        rs = [by[(q, s, cap)] for q, s in keys if (q, s, cap) in by]
        if len(rs) < len(keys):
            out["caps"][str(cap)] = {"incomplete": f"{len(rs)}/{len(keys)}"}
            continue
        forced = [r for r in rs if r["mode"] == "forced"]
        nat = [r for r in rs if r["mode"] == "natural"]
        # Paired per problem against the original 32K samples.
        probs = sorted({q for q, _ in keys})
        diffs = []
        for q in probs:
            a = [float(by[(q, s, cap)]["correct"]) for qq, s in keys if qq == q]
            b = [float(base[(q, s)]["correct"]) for qq, s in keys if qq == q]
            diffs.append(statistics.fmean(a) - statistics.fmean(b))
        hold = [r for r in rs if pool.get(r["qid"], {}).get("holdout")]
        seeds = sorted({s for _, s in keys})
        per_seed = [statistics.fmean(float(r["correct"]) for r in rs if r["sample"] == s) for s in seeds]
        out["caps"][str(cap)] = {
            "accuracy": statistics.fmean(float(r["correct"]) for r in rs),
            "delta_vs_32k": statistics.fmean(diffs), "delta_ci95": bootstrap_mean(diffs),
            "problems_better": sum(d > 0 for d in diffs), "problems_worse": sum(d < 0 for d in diffs),
            "forced_share": len(forced) / len(rs),
            "acc_natural": statistics.fmean(float(r["correct"]) for r in nat) if nat else None,
            "acc_forced": statistics.fmean(float(r["correct"]) for r in forced) if forced else None,
            "forced_parse_rate": (statistics.fmean(r.get("pred") is not None for r in forced)
                                  if forced else None),
            "forced_answer_truncated": (statistics.fmean(bool(r.get("answer_truncated")) for r in forced)
                                        if forced else None),
            "mean_think_tokens": statistics.fmean(r["think_tokens"] for r in rs),
            "mean_answer_tokens_forced": (statistics.fmean(r["answer_tokens"] for r in forced)
                                          if forced else None),
            "holdout_accuracy": statistics.fmean(float(r["correct"]) for r in hold) if hold else None,
            "per_seed_accuracy": per_seed,
        }
    return out


def write_md(rep: dict, path: Path) -> None:
    L = ["# E8 thinking budget: base model forced to answer after C thinking tokens", "",
         f"{rep['n_samples']} base samples (P0.2, graders' request). Original 32K accuracy "
         f"{rep['original_32k']['accuracy']:.3f}, truncation {rep['original_32k']['truncation']:.3f}.", "",
         "| cap | accuracy | delta vs 32K [95% CI] | better/worse probs | forced | acc natural | "
         "acc forced | forced parse | mean think tok | holdout acc |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.3f}"                       # noqa: E731
    for cap, c in rep["caps"].items():
        if "incomplete" in c:
            L.append(f"| {cap} | incomplete {c['incomplete']} |||||||||")
            continue
        L.append(f"| {cap} | {c['accuracy']:.3f} | {c['delta_vs_32k']:+.3f} [{c['delta_ci95'][0]:+.3f}, "
                 f"{c['delta_ci95'][1]:+.3f}] | {c['problems_better']}/{c['problems_worse']} | "
                 f"{c['forced_share']:.2f} | {f(c['acc_natural'])} | {f(c['acc_forced'])} | "
                 f"{f(c['forced_parse_rate'])} | {c['mean_think_tokens']:.0f} | {f(c['holdout_accuracy'])} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traces", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--caps", default="4096,8192,12288,16384,24576")
    ap.add_argument("--samples", default="0,1,2,3")
    ap.add_argument("--max_answer", type=int, default=4096)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True, help="writes <report>.json and .md")
    a = ap.parse_args()

    import requests
    from transformers import AutoTokenizer

    from generate_traces import grade, load_grader_config, load_grader_module
    from make_calibration import DEFAULT_GRADER_CONFIG, grader_prompt, load_grader_instruction
    from proxy_kl import IM_END, THINK_END, tokenize_trace

    cfg, grader = load_grader_config(), load_grader_module()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    te, ie = tok.convert_tokens_to_ids(THINK_END), tok.convert_tokens_to_ids(IM_END)
    force_ids = tok(FORCE, add_special_tokens=False)["input_ids"]
    instruction = load_grader_instruction(DEFAULT_GRADER_CONFIG)
    pool = {r["qid"]: r for r in map(json.loads, POOL.read_text(encoding="utf-8").splitlines()) if r}
    caps = [int(c) for c in a.caps.split(",")]
    samples = {int(s) for s in a.samples.split(",")}

    base = {(r["qid"], r["sample"]): r
            for r in json.loads(Path(a.traces).read_text(encoding="utf-8"))["records"]
            if r["sample"] in samples and not r.get("skipped") and r["qid"] in pool}
    partial = Path(a.output).with_suffix(".partial.jsonl")
    done = {}
    if partial.exists():
        for l in partial.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[(r["qid"], r["sample"], r["cap"])] = r

    jobs, n_nat = [], 0
    for (q, s), r in sorted(base.items()):
        ids, start = tokenize_trace(tok, grader_prompt(pool[q]["problem"], instruction), r["text"])
        comp = ids[start:]
        tt = think_tokens(comp, te)
        for cap in sorted(caps):                      # ascending: shared prefixes hit vLLM's cache
            if (q, s, cap) in done:
                continue
            mode, kept = plan(comp, te, ie, cap)
            if mode == "natural":
                rec = {"qid": q, "sample": s, "cap": cap, "mode": mode, "correct": bool(r["correct"]),
                       "pred": r.get("pred"), "think_tokens": tt, "answer_tokens": None}
                done[(q, s, cap)] = rec
                with open(partial, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec) + "\n")
                n_nat += 1
            else:
                jobs.append((q, s, cap, ids[:start] + kept + force_ids, kept))
    print(f"[e8] {len(base)} samples x {len(caps)} caps: {len(done)} done ({n_nat} natural now), "
          f"{len(jobs)} forced continuations to generate", flush=True)

    url = f"http://localhost:{a.port}/v1/completions"

    def one(job):
        q, s, cap, prompt_ids, kept = job
        mt = min(a.max_answer, 32768 - len(prompt_ids) - 8)
        for attempt in range(3):
            try:
                resp = requests.post(url, json=request_body(cfg, prompt_ids, 42 + s, mt), timeout=3600)
                resp.raise_for_status()
                j = resp.json()
                ch = j["choices"][0]
                return job, ch["text"], ch.get("finish_reason"), j["usage"]["completion_tokens"]
            except Exception:                                        # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(5)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                (q, s, cap, _p, kept), cont, fin, ntok = fut.result()
            except Exception as e:                                   # noqa: BLE001
                print(f"  FAILED: {type(e).__name__}: {e}  (rerun to retry)")
                continue
            assert threading.current_thread() is threading.main_thread()
            text = tok.decode(kept) + FORCE + cont
            g = grade({"text": text.strip(), "gold": base[(q, s)]["gold"]}, grader)
            rec = {"qid": q, "sample": s, "cap": cap, "mode": "forced", "correct": g["correct"],
                   "pred": g["pred"], "think_tokens": len(kept), "answer_tokens": ntok,
                   "answer_truncated": fin == "length", "continuation": cont}
            done[(q, s, cap)] = rec
            with open(partial, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)

    records = list(done.values())
    Path(a.output).write_text(json.dumps({"caps": caps, "samples": sorted(samples), "force": FORCE,
                                          "records": records}, ensure_ascii=False), encoding="utf-8")
    rep = report(records, base, caps, pool)
    rp = Path(a.report)
    rp.with_suffix(".json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    write_md(rep, rp.with_suffix(".md"))
    print(rp.with_suffix(".md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
