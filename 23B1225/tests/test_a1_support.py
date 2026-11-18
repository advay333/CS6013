"""Support code of the M-A1 notebook (notebooks/final_pa1_concise_molab.py), offline.

    python tests/test_a1_support.py

  * tools/partial_sync.py: only whole lines reach HF (a half-written line never
    does), unchanged files are not re-sent, upload errors never stop the job,
    the final push on exit catches the last lines, and restore() brings back the
    HF copy only when it is ahead; a restored file resumes generate_traces.py
    with nothing resent but the missing requests.
  * tools/build_a1_pools.py: only HMMT-level problems (AIME 6-15, omni_math
    difficulty >= 5, CMIMC/SMT/BRUMO/AIME 2024); eval problems removed by qid,
    normalised text and as reworded near-duplicates; the COMMITTED generation pool
    holds no hmmt_eval / midterm-50 problem; the SFT exclusion list is hmmt_eval
    minus midterm-50, and build_sft with the notebook's flags keeps exactly the
    midterm-50 traces.
  * tools/trained_projection.py on the real compress -> restore chain.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_a1_pools as BP  # noqa: E402
import generate_traces as gt  # noqa: E402
import partial_sync as PS  # noqa: E402
from build_pools import normalise_text  # noqa: E402
from test_generate_traces import StubClient, StubGrader  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    FAIL += 0 if cond else 1


def test_sync(work: Path) -> None:
    print("partial_sync:")
    p = work / "run.partial.jsonl"
    remote = work / "remote" / p.name
    remote.parent.mkdir()
    sent = []

    def upload(snap: Path):
        sent.append(snap.read_bytes())
        remote.write_bytes(snap.read_bytes())

    s = PS.PartialSync(p, upload, every_s=3600, log=lambda *_: None)
    check(not s.push(), "nothing to send while the file does not exist")
    p.write_bytes(b'{"a": 1}\n{"b": 2}\n{"c": ')                       # a line mid-append
    check(s.push() and sent[-1] == b'{"a": 1}\n{"b": 2}\n', "only whole lines are uploaded")
    check(not s.push() and len(sent) == 1, "unchanged: not re-sent")
    with open(p, "ab") as f:
        f.write(b'3}\n')
    check(s.push() and sent[-1].count(b"\n") == 3, "the completed line goes up next time")

    def broken(_):
        raise ConnectionError("hub down")
    logs = []
    b = PS.PartialSync(p, broken, every_s=3600, log=logs.append)
    check(not b.push() and "failed" in logs[-1], "an upload error is reported, not raised")

    q = work / "loop.partial.jsonl"
    got = []
    with PS.PartialSync(q, lambda snap: got.append(snap.read_bytes()), every_s=0.05,
                        log=lambda *_: None):
        q.write_bytes(b'{"x": 1}\n')
        time.sleep(0.4)
        with open(q, "ab") as f:
            f.write(b'{"y": 2}\n')
    check(got and got[-1] == b'{"x": 1}\n{"y": 2}\n', "background ticks + final push on exit")

    # restore(): the HF copy only wins when it is ahead.
    fresh = work / "fresh" / p.name
    n = PS.restore(fresh, lambda: remote, log=lambda *_: None)
    check(n == 3 and fresh.read_bytes() == remote.read_bytes(), "wiped disk: HF copy restored")
    with open(fresh, "ab") as f:
        f.write(b'{"d": 4}\n')
    n = PS.restore(fresh, lambda: remote, log=lambda *_: None)
    check(n == 4, "local ahead of HF: local kept")

    def missing():
        raise FileNotFoundError("404")
    check(PS.restore(work / "none.jsonl", missing, log=lambda *_: None) == 0, "no HF copy: starts empty")


def test_resume_through_hf(work: Path) -> None:
    print("\ngenerate_traces resumes from an HF-restored partial:")
    cfg = gt.load_grader_config()
    ex = [("a", "problem a", "7", {}), ("b", "problem b", "7", {})]
    part = work / "g.partial.jsonl"
    hf = work / "hf_copy.jsonl"
    first = StubClient(fail_once={("b", 44), ("b", 45)})       # the "session dies" on two requests
    with PS.PartialSync(part, lambda snap: hf.write_bytes(snap.read_bytes()), every_s=3600,
                        log=lambda *_: None):
        gt.generate(ex, first, StubGrader, cfg, model="m", samples=3, max_new_tokens=16384,
                    concurrency=2, partial=part, first_sample=1)
    wiped = work / "wiped" / part.name
    PS.restore(wiped, lambda: hf, log=lambda *_: None)
    second = StubClient()
    recs = gt.generate(ex, second, StubGrader, cfg, model="m", samples=3, max_new_tokens=16384,
                       concurrency=2, partial=wiped, first_sample=1)
    check(sorted(second.calls) == [("b", 44), ("b", 45)] and len(recs) == 6,
          f"after a wipe only the 2 missing requests are sent {sorted(second.calls)}")


def test_pools() -> None:
    print("\nbuild_a1_pools:")
    evals = [{"qid": "hmmt_feb_2024/3", "problem": "Find the number of positive integers n <= 100 "
              "such that n^2 + 1 is divisible by 5 and n is odd."},
             {"qid": "hmmt_feb_2023/1", "problem": "Compute the area of the triangle with vertices "
              "(0,0), (4,0) and (0,3) in the coordinate plane, then double it."}]
    hard = {"difficulty": 7.0}
    train = [
        {"qid": "cmimc_2025/1", "problem": "Find the number of positive integers n<=100 such that n^2+1 "
         "is divisible by 5, and n is odd!", "source": "cmimc_2025", "tier": 1, "meta": {}},       # eval text
        {"qid": "omni/1", "problem": "Compute the area of the triangle having vertices (0,0), (4,0) "
         "and (0,3) in the coordinate plane, then double it.", "source": "omni_math", "tier": 2,
         "meta": hard},                                                                       # near-dup
        {"qid": "aime_1983_2024/1990-12", "problem": "How many primes are below 50?",
         "source": "aime_1983_2024", "tier": 1, "meta": {}},                                  # AIME #12: keep
        {"qid": "aime_1983_2024/2000-I-3", "problem": "What is 3+4?", "source": "aime_1983_2024",
         "tier": 1, "meta": {}},                                                              # AIME #3: easy
        {"qid": "omni/2", "problem": "Sum of the first 10 odd numbers?", "source": "omni_math", "tier": 2,
         "meta": {"difficulty": 5.5}},                                                        # keep (d5)
        {"qid": "omni/3", "problem": "Sum of 2 and 2?", "source": "omni_math", "tier": 2,
         "meta": {"difficulty": 4.5}},                                                        # easy
        {"qid": "olym/1", "problem": "Show that 2+2=4.", "source": "olympiadbench_en", "tier": 2, "meta": {}},
        {"qid": "smt_2025/4", "problem": "A hard SMT problem about tilings of a 3 by n board.",
         "source": "smt_2025", "tier": 1, "meta": {}},                                        # keep
    ]
    keep, dropped = BP.build(train, evals, 0.6)
    check([r["qid"] for r in keep] == ["aime_1983_2024/1990-12", "omni/2", "smt_2025/4"],
          f"HMMT-level kept {[r['qid'] for r in keep]}")
    check(dropped == {"eval text": 1, "near-duplicate of an eval problem": 1,
                      "below HMMT level / not used": 3}, f"drops {dropped}")
    check(BP.aime_number("aime_1983_2024/2000-I-5") == 5 and BP.aime_number("aime_1983_2024/1986-9") == 9,
          "AIME problem number parsed from both qid forms")

    hm, mid = BP.read(BP.HMMT_EVAL), BP.read(BP.MID50)
    ev_q = {r["qid"] for r in hm + mid}
    ev_t = {normalise_text(r["problem"]) for r in hm + mid}
    rows = BP.read(BP.OUT / "a1_gen_H.jsonl")
    leaks = [r["qid"] for r in rows if r["qid"] in ev_q or normalise_text(r["problem"]) in ev_t]
    check(len(rows) > 2000 and all(BP.hmmt_level(r) for r in rows),
          f"committed a1_gen_H.jsonl: {len(rows)} rows, all HMMT-level")
    check(not leaks, f"generation pool holds no hmmt_eval / midterm-50 problem ({leaks[:3]})")
    ex = BP.read(BP.OUT / "a1_sft_exclude.jsonl")
    mq = {r["qid"] for r in mid}
    check(len(ex) == 103 and not ({r["qid"] for r in ex} & mq) and sum(r["holdout"] for r in ex) == 26,
          "a1_sft_exclude = hmmt_eval minus midterm-50 (103, of which 26 holdout)")

    # rest pool: drop finished-shard problems and problems with a usable trace (<= cap).
    pool = [{"qid": q, "problem": q} for q in ("p1", "p2", "p3", "p4", "p5")]
    have = [{"qid": "p2", "correct": True, "truncated": False, "completion_tokens": 9000},
            {"qid": "p3", "correct": True, "truncated": False, "completion_tokens": 30000},   # over cap
            {"qid": "p4", "correct": False, "truncated": True, "completion_tokens": 24576}]
    rest = BP.rest_pool(pool, have, {"p1"}, 24000)
    check([r["qid"] for r in rest] == ["p3", "p4", "p5"],
          f"rest pool: finished shard and covered problems dropped {[r['qid'] for r in rest]}")
    rp = BP.read(BP.OUT / "a1_gen_H_rest.jsonl")
    hq = {r["qid"] for r in BP.read(BP.OUT / "a1_gen_H.jsonl")}
    check(1000 < len(rp) < len(hq) and {r["qid"] for r in rp} <= hq,
          f"committed a1_gen_H_rest.jsonl: {len(rp)} problems, a subset of a1_gen_H")

    # build_sft with the notebook's flags: midterm-50 traces kept (holdout ones too), every
    # other hmmt_eval problem dropped.
    sys.path.insert(0, str(ROOT / "training"))
    import build_sft as BS
    problems = {r["qid"]: r["problem"] for r in hm}
    hold = {r["qid"] for r in hm if r["holdout"]}
    pick = {"mid_hold": next(q for q in mq if q in hold), "mid": next(q for q in mq if q not in hold),
            "hold": next(q for q in hold if q not in mq), "other": next(q for q in problems if q not in mq | hold)}
    recs = [{"qid": q, "sample": 0, "correct": True, "truncated": False, "completion_tokens": 900,
             "text": "x </think> \\boxed{1}"} for q in pick.values()]
    exq, ext = BS.excluded_set([ex])            # --include_holdout: the holdout is not added
    chosen, _ = BS.select_traces(recs, problems, "shortest", 1, 24000, exq, ext)
    check(sorted(r["qid"] for r in chosen) == sorted([pick["mid_hold"], pick["mid"]]),
          "build_sft --include_holdout --exclude_pool a1_sft_exclude: only midterm-50 traces kept")
    test_sft_cross_file(BS, problems, pick["other"])


def test_sft_cross_file(BS, problems: dict, q: str) -> None:
    """A2 (2026-11-18) mixes base / A1 bf16 / A1 20% trace files whose sample indices overlap:
    a later file's sample 0 must not hide an earlier file's shorter sample 0."""
    print("\nbuild_sft across model files:")

    def rec(f, s, n, text):
        return {"qid": q, "sample": s, "correct": True, "truncated": False, "completion_tokens": n,
                "text": text + " </think> \\boxed{1}", "_file": f}

    recs = [rec("base.json", 0, 9000, "base short"), rec("a1bf16.json", 0, 15000, "a1 long"),
            rec("a1sub20.json", 1, 12000, "a1 mid"), rec("copy.json", 0, 9000, "base short")]
    chosen, _ = BS.select_traces(recs[:3], problems, "shortest", 1, 24000, set(), set())
    check(len(chosen) == 1 and chosen[0]["completion_tokens"] == 9000,
          "same sample index in two files: the shorter (earlier-file) trace still wins")
    rev, _ = BS.select_traces(list(reversed(recs[:3])), problems, "shortest", 1, 24000, set(), set())
    check(rev[0]["completion_tokens"] == 9000, "independent of file order")
    allc, _ = BS.select_traces(recs, problems, "all_correct", 1, 24000, set(), set())
    check(len(allc) == 3, f"identical text in two files counted once, distinct traces kept ({len(allc)})")
    cal = [dict(r, qid=f"p{i}", completion_tokens=n) for i, (r, n) in
           enumerate(zip(recs * 10, [5000, 13000, 20000, 12000] * 10))]
    got = BS.pick_calibration(cal, 8, 12000, 42)
    check(len(got) == 8 and all(r["completion_tokens"] >= 12000 for r in got),
          "calibration: n traces, all >= min_completion")
    check([r["qid"] for r in got] == [r["qid"] for r in BS.pick_calibration(list(reversed(cal)), 8, 12000, 42)],
          "calibration pick is deterministic and independent of input order")
    check(len(BS.pick_calibration(cal, 1000, 12000, 42)) == 30, "fewer when fewer qualify")
    check(str(BS.sibling("results/x_lr0.0002.pt", ".manifest.json")) ==
          str(Path("results/x_lr0.0002.manifest.json")), "manifest name keeps dots in the stem")


def test_projection(work: Path) -> None:
    """Real chain on the tiny model: a trained-like low-rank delta merged into the base,
    compressed (Compression_20 pipeline, RTN), restored by the Restorer."""
    print("\ntrained_projection: artifact from the trained weights vs from base:")
    import shutil

    import torch
    from safetensors.torch import load_file, save_file

    sub = ROOT / "Final" / "Compression_20" / "Submission01"
    sys.path.insert(0, str(sub))
    import trained_projection as TP
    from decompression.restore import Restorer
    from test_pipeline_tiny import TinyPipeline, make_config
    from tiny_qwen import build_tiny_checkpoint

    base = build_tiny_checkpoint(work / "base")
    merged = work / "merged"
    shutil.copytree(base, merged)
    sd = load_file(str(merged / "model.safetensors"))
    keys = sorted(k for k in sd if k.endswith("mlp.down_proj.weight") and "visual" not in k)[:2]
    g = torch.Generator().manual_seed(1)
    for k in keys:
        w = sd[k].float()
        d = torch.randn(w.shape[0], 2, generator=g) @ torch.randn(2, w.shape[1], generator=g)
        # 0.2% of ||W||: below the tiny recipe's ~0.4% quantisation error, as on the real
        # model (LoRA delta ~0.5% vs ~5-10% error at ~3 bpw).
        sd[k] = (w + 0.002 * float(w.norm()) / float(d.norm()) * d).to(sd[k].dtype)
    save_file(sd, str(merged / "model.safetensors"), metadata={"format": "pt"})

    for name, src in (("trained", merged), ("base", base)):
        TinyPipeline(make_config(work, src, f"art_{name}")).flow()
        Restorer("tiny", str(work / f"art_{name}"), str(work / f"res_{name}")).flow()
    good = TP.coefficients(base, merged, work / "res_trained", keys)
    bad = TP.coefficients(base, merged, work / "res_base", keys)
    print("   trained:", good, "\n   base:   ", bad)
    check(all(v["coef"] > 0.8 for v in good.values()), "artifact from the trained weights: coef ~ 1")
    check(all(abs(v["coef"]) < 0.3 for v in bad.values()), "artifact from base: coef ~ 0")
    check(all(v["rel_quant_err"] > v["rel_delta"] for v in good.values()),
          "and the training delta is smaller than the quantisation error (why a distance test fails)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_sync(Path(d))
        test_resume_through_hf(Path(d))
        test_projection(Path(d))
    test_pools()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
