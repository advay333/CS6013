# MoLab runbook - CS6013 Week 06, PHASE 1 VALIDATION: GPTQv2 on the real model.
#
# This is NOT the submission run. It answers four questions that cannot be
# answered on a laptop, before Phase 2 (AWQ) is built on top of this code:
#
#   Q1  Does the two-stream driver survive the 4B at all?  It carries TWO
#       activation streams and a second [in, in] matrix per target. Estimated
#       peak ~22 GB of 96, but it has never run above a 4-layer toy model.
#   Q2  How long does it take?  Three forward passes per layer instead of two,
#       and with compare_v1 on, two kernel passes per tensor. GPTQ was ~6 min.
#   Q3  What errors does it actually produce?  The validation ceilings were
#       re-derived from corruption signatures and are deliberately loose. This
#       run prints the real per-label maxima so they can be tightened on
#       evidence instead of guessed downward.
#   Q4  DOES GPTQv2 BEAT GPTQ HERE?  `compare_v1` runs alpha=0 on the identical
#       Hessian and stream for every tensor, so this is a like-for-like reading,
#       cleaner than two separate runs. If v2 does not win, the agreed
#       contingency triggers: AWQ attaches to the `gptq` technique instead and
#       the gptqv2 folder is dropped.
#
# Order, each step gated on the one before:
#   A. environment    our submission venv (bare `uv sync`, as the graders run it)
#   B. tests          the suite, in that venv
#   C. 0.6B smoke     structural problems surface in ~2 min, not ~25
#   D. 4B GPTQv2 40%  the real run, timed, with peak GPU memory sampled
#   E. report         per-label errors, v2-vs-v1, size_frac  <- SEND THIS BACK
#   F. decompress     plus a coherence check; catches catastrophe cheaply
#   G. 20% int3       optional, same code different recipe. Tests the int3 path
#                     and the new int3 ceiling. Doubles GPU time; run it only if
#                     D and E look right.
#
# No eval here. The paired eval against the base model is the end-of-week run,
# once AWQ is in and there is a final candidate to score.
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def sh(cmd, cwd=None, check=False, quiet=False, env=None):
    """Run a shell command; print output. marimo has no ! magic."""
    print(f"$ {cmd}")
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet:
        print(p.stdout)
    print(f"(exit {p.returncode}, {time.time() - t0:.0f}s)")
    if check and p.returncode != 0:
        raise RuntimeError(f"exit {p.returncode}: {cmd}")
    return p.stdout


class GpuSampler(threading.Thread):
    """Poll nvidia-smi for peak memory while a long job runs. Q1 needs a
    number, not a guess, and torch.cuda.max_memory_allocated is unavailable
    from here because the run is a separate process."""

    def __init__(self, period=5.0):
        super().__init__(daemon=True)
        self.period, self.peak_mib, self._stop = period, 0, threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                    shell=True, text=True, capture_output=True).stdout.strip()
                self.peak_mib = max(self.peak_mib, max(int(x) for x in out.splitlines()))
            except Exception:
                pass
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        self.join(timeout=10)
        return self.peak_mib


def run_logged(cmd, log, cwd=None, env=None, sample_gpu=True):
    """Long jobs: everything to a log file, print only the tail. A 4B GPTQv2
    run prints thousands of lines; the notebook should not hold them."""
    print(f"$ {cmd}\n  (log: {log})")
    sampler = GpuSampler() if sample_gpu else None
    if sampler:
        sampler.start()
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    peak = sampler.stop() if sampler else 0
    print(f"(exit {p.returncode}, {mins:.1f} min"
          + (f", peak GPU {peak / 1024:.1f} GiB)" if peak else ")"))
    return {"rc": p.returncode, "minutes": round(mins, 2), "peak_gib": round(peak / 1024, 2)}


def tail(log, n=60, grep=None):
    lines = open(log, errors="replace").read().splitlines()
    if grep:
        lines = [l for l in lines if any(g in l for g in grep)]
    for l in lines[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


# Include every prefix the run uses, or a warning is invisible. That is how the
# missing-processor-configs bug hid for a whole week in Week05.
GREP = ("[pipeline]", "[size]", "[validation]", "[loading]", "[vision]", "[artifact]",
        "[calib-v2]", "[calib]", "[gptqv2] {", "[gptqv2] captured", "[rtn]", "    ",
        "done in", "Error", "error", "Traceback", "WARN")

sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
SUB40 = WORK / "Week06" / "Compression_40" / "Submission01"
SUB20 = WORK / "Week06" / "Compression_20" / "Submission01"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
ART = WORK / "artifacts"          # checkpoints live here; never inside a submission
sh("git log -1 --oneline", cwd=REPO)

assert (SUB40 / "compression" / "techniques" / "gptqv2" / "gptqv2.py").exists(), \
    "Week06 gptqv2 technique missing - is the branch pushed?"
assert (SUB40 / "compression" / "techniques" / "gptqv2" / "calibration_data"
        / "math_traces.jsonl").exists(), "calibration traces missing from gptqv2"
print("Week06 folders and gptqv2 technique present")

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

# ---------------------------------------------------------------- cell 3: A. environment
# uv commands need marimo's own uv variables stripped, or uv resolves the wrong
# Python (see the Week05 calibration notebook).
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
sh(f"{sys.executable} -m pip install -q -U uv")
sh(f"{UV_ENV} uv python install 3.12", check=True)

# A BARE `uv sync`, exactly what the graders' eval.sh runs. This also re-checks
# that the Week06 pyproject still resolves in a fresh clone.
sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB40, check=True)
SPY = str(SUB40 / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import sys, torch, transformers, safetensors; print(sys.version.split()[0], "
   f"'| torch', torch.__version__, '| transformers', transformers.__version__, "
   f"'| cuda ok', torch.cuda.is_available())\"")
# Expect: 3.12.x | torch 2.11.0+cu129 | transformers 5.16.1 | cuda ok True

# ---------------------------------------------------------------- cell 4: B. tests
# gptqmodel is a development-only oracle and is deliberately NOT in the
# submission's pyproject, so test_gptq_vs_reference skips here and the
# reference block of test_gptqv2 skips. Everything else must say ALL PASS.
for _t in ("test_codecs_roundtrip", "test_contracts", "test_validation", "test_packing",
           "test_pipeline_tiny", "test_grader_zeroing_compat", "test_rtn_equivalence",
           "test_gptq", "test_gptq_technique", "test_gptqv2", "test_gptqv2_technique"):
    print(f"{_t:<28}", sh(f"{SPY} tests/{_t}.py 2>&1 | tail -1", quiet=True).strip())

# ---------------------------------------------------------------- cell 5: C. 0.6B smoke
# Qwen3-0.6B is not size-representative of the 4B, so the size assertion is
# disabled with --target_pct 0 (Week05 bug 11). What this catches is structural:
# the driver, the hooks, the two streams, the artifact, the round trip.
SMOKE = ART / "w06_smoke06"
_r = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3-0.6B --checkpoint_path none "
                f"--output_path {SMOKE}/compressed --technique gptqv2 --target_pct 0",
                "logs/w06_smoke06_v2_compress.log", cwd=SUB40)
tail("logs/w06_smoke06_v2_compress.log", 40, grep=GREP)
assert _r["rc"] == 0, "0.6B gptqv2 compress failed; read the log before going further"

_r = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B "
                f"--checkpoint_path {SMOKE}/compressed --output_path {SMOKE}/restored",
                "logs/w06_smoke06_v2_decompress.log", cwd=SUB40, sample_gpu=False)
tail("logs/w06_smoke06_v2_decompress.log", 15)
assert _r["rc"] == 0, "0.6B decompress failed"

# ---------------------------------------------------------------- cell 6: D. 4B GPTQv2 at 40%
# The real run. --technique gptqv2 is explicit: compress.py still defaults to
# gptq, because the default must reproduce whatever we finally submit and that
# is not decided until Phase 3.
#
# Watch it from a terminal:
#   tail -f ~/CS6013/23B1225/logs/w06_gptqv2_40_compress.log
#
# Per-layer lines look like:
#   [gptqv2] layer  7 mlp.down_proj   int8_g128  gptqv2  v2-rtn=-0.0132  v2-v1=-0.0041  asym=0.0213
# v2-v1 NEGATIVE means the asymmetry term helped on that tensor. asym is
# ||dXXT||/||H||: it must be 0.0000 on layer 0 and grow with depth.
V2_40 = ART / "w06_gptqv2_40"
RUN40 = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                   f"--output_path {V2_40}/compressed --technique gptqv2",
                   "logs/w06_gptqv2_40_compress.log", cwd=SUB40)
tail("logs/w06_gptqv2_40_compress.log", 60, grep=GREP)
sh(f"du -sh {V2_40}/compressed; ls -la {V2_40}/compressed")
print(json.dumps(RUN40))

# ---------------------------------------------------------------- cell 7: E. the report
# THIS IS THE CELL TO SEND BACK. Everything Q1-Q4 needs, in one block.
def report(compressed, run_stats, label):
    meta = json.loads((Path(compressed) / "compression_config.json").read_text())
    diag, summary = meta["diagnostics"]["per_tensor"], meta["diagnostics"]["summary"]
    print(f"===== {label} =====")
    print(f"Q1 peak GPU   : {run_stats['peak_gib']} GiB")
    print(f"Q2 wall time  : {run_stats['minutes']} min")
    print(f"   size_frac  : {100 * meta['size']['size_frac']:.3f}%  "
          f"(target denominator {meta['size']['denominator_gib']} GiB)")
    print(f"   technique  : {meta['technique']['name']}  alpha "
          f"{meta['technique']['config'].get('alpha')}  "
          f"calib {meta['technique']['config'].get('calib_batches')} batches / "
          f"{meta['technique']['config'].get('calib_tokens'):,} tokens")

    print("\nQ3 relative reconstruction error by storage label (ceilings are loose "
          "on purpose; these are what to tighten them to):")
    for _lab, _s in meta["validation"]["rel_error_by_label"].items():
        print(f"     {_lab:<6} n={_s['n']:>4}  median {_s['median']:.4f}  "
              f"max {_s['max']:.4f}  ceiling {_s['ceiling']}  "
              f"headroom {_s['ceiling'] / max(_s['max'], 1e-9):.1f}x")

    print(f"\nQ4 GPTQv2 vs GPTQ, identical Hessians and streams: {summary.get('v2_minus_v1')}")
    print(f"   referee    : {summary['gptqv2_chosen']} tensors took GPTQv2, "
          f"{summary['rtn_chosen']} fell back to RTN, "
          f"{summary['gptqv2_exceptions']} exceptions")
    print(f"   asymmetry  : {summary.get('asymmetry')}")

    # Depth is the whole premise: dXXT is zero at layer 0 and should grow.
    _by_depth = {}
    for _k, _d in diag.items():
        if _d.get("asymmetry") is None:
            continue
        _i = int(_k.split("layers.")[1].split(".")[0])
        _by_depth.setdefault(_i, []).append(_d["asymmetry"])
    print("\n   asymmetry by layer (must be 0.0000 at layer 0 and grow with depth):")
    for _i in sorted(_by_depth):
        if _i % 4 == 0 or _i == max(_by_depth):
            _v = _by_depth[_i]
            print(f"     layer {_i:>2}  mean {sum(_v) / len(_v):.4f}  max {max(_v):.4f}")

    _wins = [(_d["gptqv2_score"] - _d["gptq_score"], _k) for _k, _d in diag.items()
             if _d.get("gptq_score") is not None and _d.get("gptqv2_score") is not None]
    if _wins:
        _wins.sort()
        print(f"\n   best 5 tensors for GPTQv2 (v2 - v1, negative is better):")
        for _delta, _k in _wins[:5]:
            print(f"     {_delta:+.5f}  {_k.replace('model.language_model.', '')}")
        # Layer 0 is necessarily +0.00000: dXXT is zero there, so v2 IS v1.
        # Excluding it makes the worst list say something.
        _deep = [(_delta, _k) for _delta, _k in _wins
                 if int(_k.split("layers.")[1].split(".")[0]) > 0]
        print(f"   worst 5 BEYOND layer 0 (layer 0 is exactly 0 by construction, "
              f"{sum(1 for d, _ in _wins if d == 0.0)} tensors):")
        for _delta, _k in _deep[-5:]:
            print(f"     {_delta:+.5f}  {_k.replace('model.language_model.', '')}")
        _hurt = sum(1 for _delta, _ in _deep if _delta > 0)
        print(f"   of {len(_deep)} tensors beyond layer 0: {len(_deep) - _hurt} improved, "
              f"{_hurt} got worse")
    return meta


META40 = report(V2_40 / "compressed", RUN40, "GPTQv2 40% (w4g64_mixed)")

# ---------------------------------------------------------------- cell 8: F. decompress + coherence
_r = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B "
                f"--checkpoint_path {V2_40}/compressed --output_path {V2_40}/restored",
                "logs/w06_gptqv2_40_decompress.log", cwd=SUB40)
tail("logs/w06_gptqv2_40_decompress.log", 20)
assert _r["rc"] == 0, "decompress failed"

# Cheap catastrophe check: a coherent answer, greedy, no thinking. This is not
# an eval - it catches "the model is destroyed", nothing subtler.
GEN = (
    "import sys, torch; from transformers import AutoTokenizer, AutoModelForImageTextToText\n"
    "tok = AutoTokenizer.from_pretrained(sys.argv[1])\n"
    "m = AutoModelForImageTextToText.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()\n"
    "msgs = [{'role': 'user', 'content': 'What is 17 * 23? Answer briefly.'}]\n"
    "enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,\n"
    "                              return_tensors='pt', return_dict=True)\n"
    "ids = enc['input_ids'].cuda()\n"
    "out = m.generate(ids, max_new_tokens=48, do_sample=False)\n"
    "print(repr(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))\n")
Path("logs/w06_gen.py").write_text(GEN)
sh(f"{SPY} logs/w06_gen.py {V2_40}/restored")
# Expect something containing 391. Gibberish here means stop and report.

# ---------------------------------------------------------------- cell 9: G. 20% int3 (optional)
# Same code, w3g128_flat.json instead, priced at 19.356%. Worth running because
# it exercises the int3 path and the int3 ceiling - the provisional 0.60 would
# have aborted a valid run, which is what prompted the whole ceiling rework.
# Doubles GPU time. Only run this once cell 7 looks right.
DO_20 = False

if DO_20:
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB20, check=True)
    SPY20 = str(SUB20 / ".venv" / "bin" / "python")
    V2_20 = ART / "w06_gptqv2_20"
    RUN20 = run_logged(f"{SPY20} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path none --output_path {V2_20}/compressed "
                       f"--technique gptqv2", "logs/w06_gptqv2_20_compress.log", cwd=SUB20)
    tail("logs/w06_gptqv2_20_compress.log", 60, grep=GREP)
    report(V2_20 / "compressed", RUN20, "GPTQv2 20% (w3g128_flat)")
    _r = run_logged(f"{SPY20} decompress.py --model_name Qwen-3.5-4B "
                    f"--checkpoint_path {V2_20}/compressed --output_path {V2_20}/restored",
                    "logs/w06_gptqv2_20_decompress.log", cwd=SUB20)
    sh(f"{SPY20} logs/w06_gen.py {V2_20}/restored")

# ---------------------------------------------------------------- cell 10: what to send back
# Paste back, in this order:
#   1. cell 4  - the test lines (every one should say ALL PASS or SKIP)
#   2. cell 6  - the tail, especially [validation] and [size]
#   3. cell 7  - the whole report block. This is the important one.
#   4. cell 8  - the generated answer
#   5. cell 9  - if you ran it
#
# What each answer changes:
#   peak GPU near 96 GiB      -> the driver needs to hold fewer streams
#   wall time over ~45 min    -> set compare_v1 false for production runs
#   int4/int8 max well under  -> tighten the ceilings to ~2x the observed max
#     the ceiling
#   v2_minus_v1 median >= 0   -> GPTQv2 is not earning its keep on the real
#                                model. Contingency: AWQ attaches to the gptq
#                                technique and gptqv2 is dropped. Say so and
#                                Phase 2 changes target.
#   asymmetry 0 beyond layer 0-> the fp stream is contaminated; a real bug
print("Send back cells 4, 6, 7, 8 (and 9 if run).")


"""
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_codecs_roundtrip.py 2>&1 | tail -1
(exit 0, 2s)
test_codecs_roundtrip        ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_contracts.py 2>&1 | tail -1
(exit 0, 2s)
test_contracts               ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_validation.py 2>&1 | tail -1
(exit 0, 2s)
test_validation              ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_packing.py 2>&1 | tail -1
(exit 0, 6s)
test_packing                 ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_pipeline_tiny.py 2>&1 | tail -1
(exit 0, 8s)
test_pipeline_tiny           ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_grader_zeroing_compat.py 2>&1 | tail -1
(exit 0, 15s)
test_grader_zeroing_compat   ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_rtn_equivalence.py 2>&1 | tail -1
(exit 0, 6s)
test_rtn_equivalence         ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_gptq.py 2>&1 | tail -1
(exit 0, 2s)
test_gptq                    ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_gptq_technique.py 2>&1 | tail -1
(exit 0, 6s)
test_gptq_technique          ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_gptqv2.py 2>&1 | tail -1
(exit 0, 3s)
test_gptqv2                  ALL PASS
$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python tests/test_gptqv2_technique.py 2>&1 | tail -1
(exit 0, 8s)
test_gptqv2_technique        1 FAILURE(S)

$ /home/marimo/CS6013/23B1225/Week06/Compression_40/Submission01/.venv/bin/python compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none --output_path /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_40/compressed --technique gptqv2
  (log: logs/w06_gptqv2_40_compress.log)
(exit 0, 9.3 min, peak GPU 21.2 GiB)
[gptqv2] layer 26 mlp.down_proj                int8_g128 gptqv2  v2-rtn=-0.0885  v2-v1=-0.0835  asym=0.0071
[gptqv2] layer 26/31 done in   15.6s  elapsed    6.7 min  eta    1.2 min
[gptqv2] layer 27 self_attn.q_proj             int4_g64  gptqv2  v2-rtn=-69.8707  v2-v1=-2.5231  asym=0.0078
[gptqv2] layer 27 self_attn.k_proj             int4_g64  gptqv2  v2-rtn=-12.7507  v2-v1=-0.2292  asym=0.0078
[gptqv2] layer 27 self_attn.v_proj             int4_g64  gptqv2  v2-rtn=-21.3957  v2-v1=-0.6499  asym=0.0078
[gptqv2] layer 27 self_attn.o_proj             int4_g64  gptqv2  v2-rtn=-2.8622  v2-v1=-0.0554  asym=0.0080
[gptqv2] layer 27 mlp.gate_proj                int4_g64  gptqv2  v2-rtn=-93.7420  v2-v1=-2.7716  asym=0.0068
[gptqv2] layer 27 mlp.up_proj                  int4_g64  gptqv2  v2-rtn=-37.3417  v2-v1=-1.3969  asym=0.0068
[gptqv2] layer 27 mlp.down_proj                int8_g128 gptqv2  v2-rtn=-0.0911  v2-v1=-0.0845  asym=0.0066
[gptqv2] layer 27/31 done in   12.8s  elapsed    6.9 min  eta    1.0 min
[gptqv2] layer 28 linear_attn.out_proj         int4_g64  gptqv2  v2-rtn=-1.1951  v2-v1=-0.0226  asym=0.0063
[gptqv2] layer 28 linear_attn.in_proj_qkv      int8_g128 gptqv2  v2-rtn=-5.1994  v2-v1=-4.5876  asym=0.0074
[gptqv2] layer 28 linear_attn.in_proj_z        int4_g64  gptqv2  v2-rtn=-75.2477  v2-v1=-2.0221  asym=0.0074
[gptqv2] layer 28 mlp.gate_proj                int4_g64  gptqv2  v2-rtn=-94.9586  v2-v1=-2.8117  asym=0.0076
[gptqv2] layer 28 mlp.up_proj                  int4_g64  gptqv2  v2-rtn=-41.6106  v2-v1=-1.4929  asym=0.0076
[gptqv2] layer 28 mlp.down_proj                int8_g128 gptqv2  v2-rtn=-0.0982  v2-v1=-0.0911  asym=0.0082
[gptqv2] layer 28/31 done in   15.5s  elapsed    7.2 min  eta    0.7 min
[gptqv2] layer 29 linear_attn.out_proj         int4_g64  gptqv2  v2-rtn=-0.9314  v2-v1=-0.0220  asym=0.0101
[gptqv2] layer 29 linear_attn.in_proj_qkv      int8_g128 gptqv2  v2-rtn=-3.4197  v2-v1=-2.9686  asym=0.0067
[gptqv2] layer 29 linear_attn.in_proj_z        int4_g64  gptqv2  v2-rtn=-66.8915  v2-v1=-1.7069  asym=0.0067
[gptqv2] layer 29 mlp.gate_proj                int4_g64  gptqv2  v2-rtn=-105.2851  v2-v1=-2.8981  asym=0.0073
[gptqv2] layer 29 mlp.up_proj                  int4_g64  gptqv2  v2-rtn=-48.2595  v2-v1=-1.6158  asym=0.0073
[gptqv2] layer 29 mlp.down_proj                int8_g128 gptqv2  v2-rtn=-0.1272  v2-v1=-0.1158  asym=0.0056
[gptqv2] layer 29/31 done in   15.3s  elapsed    7.4 min  eta    0.5 min
[gptqv2] layer 30 linear_attn.out_proj         int4_g64  gptqv2  v2-rtn=-3.3826  v2-v1=-0.0672  asym=0.0094
[gptqv2] layer 30 linear_attn.in_proj_qkv      int8_g128 gptqv2  v2-rtn=-3.5576  v2-v1=-3.0542  asym=0.0064
[gptqv2] layer 30 linear_attn.in_proj_z        int4_g64  gptqv2  v2-rtn=-59.7109  v2-v1=-1.4557  asym=0.0064
[gptqv2] layer 30 mlp.gate_proj                int4_g64  gptqv2  v2-rtn=-90.6957  v2-v1=-2.5771  asym=0.0075
[gptqv2] layer 30 mlp.up_proj                  int4_g64  gptqv2  v2-rtn=-49.4128  v2-v1=-1.5641  asym=0.0075
[gptqv2] layer 30 mlp.down_proj                int8_g128 gptqv2  v2-rtn=-0.2494  v2-v1=-0.2337  asym=0.0152
[gptqv2] layer 30/31 done in   15.5s  elapsed    7.7 min  eta    0.2 min
[gptqv2] layer 31 self_attn.q_proj             int4_g64  gptqv2  v2-rtn=-76.4751  v2-v1=-2.9922  asym=0.0085
[gptqv2] layer 31 self_attn.k_proj             int4_g64  gptqv2  v2-rtn=-11.5675  v2-v1=-0.2940  asym=0.0085
[gptqv2] layer 31 self_attn.v_proj             int4_g64  gptqv2  v2-rtn=-22.1134  v2-v1=-0.8950  asym=0.0085
[gptqv2] layer 31 self_attn.o_proj             int4_g64  gptqv2  v2-rtn=-8.8784  v2-v1=-0.1262  asym=0.0072
[gptqv2] layer 31 mlp.gate_proj                int4_g64  gptqv2  v2-rtn=-79.9815  v2-v1=-2.5370  asym=0.0068
[gptqv2] layer 31 mlp.up_proj                  int4_g64  gptqv2  v2-rtn=-47.8573  v2-v1=-1.6681  asym=0.0068
[gptqv2] layer 31 mlp.down_proj                int8_g128 gptqv2  v2-rtn=-0.8204  v2-v1=-0.7788  asym=0.0151
[gptqv2] layer 31/31 done in   12.8s  elapsed    7.9 min  eta    0.0 min
[gptqv2] {'targets': 200, 'gptqv2_chosen': 200, 'rtn_chosen': 0, 'gptqv2_exceptions': 0, 'v2_minus_v1': {'n': 200, 'median': -0.39292, 'best': -4.587559, 'worst': 0.0, 'improved': 194}, 'asymmetry': {'median': 0.007, 'ma
[validation] relative reconstruction error by storage label:
    int4  n= 144  median 0.1141  max 0.1459  ceiling 0.5
    int8  n=  57  median 0.0143  max 0.0308  ceiling 0.15
    raw   n= 225  median 0.0000  max 0.0022  ceiling 0.0066
[validation] worst tensors:
    0.1459  int4  model.language_model.layers.29.linear_attn.out_proj.weight
    0.1450  int4  model.language_model.layers.26.linear_attn.out_proj.weight
    0.1429  int4  model.language_model.layers.27.self_attn.k_proj.weight
    0.1416  int4  model.language_model.layers.28.linear_attn.out_proj.weight
    0.1381  int4  model.language_model.layers.30.linear_attn.out_proj.weight
    0.1356  int4  model.language_model.layers.25.linear_attn.out_proj.weight
    0.1348  int4  model.language_model.layers.27.self_attn.v_proj.weight
    0.1319  int4  model.language_model.layers.24.linear_attn.out_proj.weight
    0.1317  int4  model.language_model.layers.31.self_attn.o_proj.weight
    0.1316  int4  model.language_model.layers.23.self_attn.k_proj.weight
[size] text 3,184,265,728 bytes  vision 667,028,480 bytes  size_frac 36.801%  (graders' denominator 8.0585 GiB)
Fetching 7 files:   0%|          | 0/7 [00:00<?, ?it/s]
[artifact] copied base assets verbatim: ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.jinja', 'preprocessor_config.json', 'video_preprocessor_config.json']
[pipeline] saved to /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_40/compressed
[pipeline] post-save OK: size_frac 36.801% measured from disk with the graders' rule
$ du -sh /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_40/compressed; ls -la /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_40/compressed
3.7G	/home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_40/compressed
total 3783804
drwxr-xr-x 1 root root        280 Sep 21 13:11 .
drwxr-xr-x 1 root root         60 Sep 21 13:11 ..
-rw-r--r-- 1 root root       7756 Sep 21 13:02 chat_template.jinja
-rw-r--r-- 1 root root     261318 Sep 21 13:11 compression_config.json
-rw-r--r-- 1 root root       2829 Sep 21 13:11 config.json
-rw-r--r-- 1 root root        116 Sep 21 13:11 generation_config.json
-rw-r--r-- 1 root root    3353259 Sep 21 13:02 merges.txt
-rw------- 1 root root 3851438400 Sep 21 13:11 model.safetensors
-rw-r--r-- 1 root root        390 Sep 21 13:02 preprocessor_config.json
-rw-r--r-- 1 root root   12807982 Sep 21 13:02 tokenizer.json
-rw-r--r-- 1 root root      16710 Sep 21 13:02 tokenizer_config.json
-rw-r--r-- 1 root root        385 Sep 21 13:02 video_preprocessor_config.json
-rw-r--r-- 1 root root    6722759 Sep 21 13:02 vocab.json

(exit 0, 0s)
{"rc": 0, "minutes": 9.31, "peak_gib": 21.18}

===== GPTQv2 40% (w4g64_mixed) =====
Q1 peak GPU   : 21.18 GiB
Q2 wall time  : 9.31 min
   size_frac  : 36.801%  (target denominator 8.0585 GiB)
   technique  : gptqv2  alpha 0.25  calib 128 batches / 456,023 tokens

Q3 relative reconstruction error by storage label (ceilings are loose on purpose; these are what to tighten them to):
     int4   n= 144  median 0.1141  max 0.1459  ceiling 0.5  headroom 3.4x
     int8   n=  57  median 0.0143  max 0.0308  ceiling 0.15  headroom 4.9x
     raw    n= 225  median 0.0000  max 0.0022  ceiling 0.0066  headroom 3.0x

Q4 GPTQv2 vs GPTQ, identical Hessians and streams: {'n': 200, 'median': -0.39292, 'best': -4.587559, 'worst': 0.0, 'improved': 194}
   referee    : 200 tensors took GPTQv2, 0 fell back to RTN, 0 exceptions
   asymmetry  : {'median': 0.007, 'max': 0.0264}

   asymmetry by layer (must be 0.0000 at layer 0 and grow with depth):
     layer  0  mean 0.0000  max 0.0000
     layer  4  mean 0.0065  max 0.0195
     layer  8  mean 0.0082  max 0.0240
     layer 12  mean 0.0095  max 0.0264
     layer 16  mean 0.0100  max 0.0207
     layer 20  mean 0.0094  max 0.0148
     layer 24  mean 0.0080  max 0.0118
     layer 28  mean 0.0074  max 0.0082
     layer 31  mean 0.0087  max 0.0151

   best 5 tensors for GPTQv2 (v2 - v1, negative is better):
     -4.58756  layers.28.linear_attn.in_proj_qkv.weight
     -3.70307  layers.25.linear_attn.in_proj_qkv.weight
     -3.54082  layers.24.linear_attn.in_proj_qkv.weight
     -3.46861  layers.20.linear_attn.in_proj_qkv.weight
     -3.39025  layers.26.linear_attn.in_proj_qkv.weight
   worst 5 BEYOND layer 0 (layer 0 is exactly 0 by construction, 6 tensors):
     -0.00045  layers.1.mlp.down_proj.weight
     -0.00039  layers.4.linear_attn.out_proj.weight
     -0.00024  layers.3.self_attn.o_proj.weight
     -0.00014  layers.2.linear_attn.out_proj.weight
     -0.00009  layers.1.linear_attn.out_proj.weight
   of 194 tensors beyond layer 0: 194 improved, 0 got worse

'391\n'

$ env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME -u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic uv sync --python 3.12
Using CPython 3.12.14
Creating virtual environment at: .venv
Resolved 56 packages in 425ms
Installed 55 packages in 369ms
 + accelerate==1.14.0
 + annotated-doc==0.0.5
 + anyio==4.15.1
 + certifi==2026.7.22
 + click==8.5.0
 + cuda-bindings==12.9.8
 + cuda-pathfinder==1.8.2
 + cuda-toolkit==12.9.1
 + filelock==4.0.1
 + fsspec==2026.9.0
 + h11==0.16.0
 + hf-xet==1.6.0
 + httpcore==1.0.9
 + httpx==0.28.1
 + huggingface-hub==1.29.0
 + idna==3.20
 + jinja2==3.1.6
 + markdown-it-py==4.2.0
 + markupsafe==3.0.3
 + mdurl==0.1.2
 + mpmath==1.3.0
 + networkx==3.6.1
 + numpy==2.2.6
 + nvidia-cublas-cu12==12.9.1.4
 + nvidia-cuda-cupti-cu12==12.9.79
 + nvidia-cuda-nvrtc-cu12==12.9.86
 + nvidia-cuda-runtime-cu12==12.9.79
 + nvidia-cudnn-cu12==9.17.1.4
 + nvidia-cufft-cu12==11.4.1.4
 + nvidia-cufile-cu12==1.14.1.1
 + nvidia-curand-cu12==10.3.10.19
 + nvidia-cusolver-cu12==11.7.5.82
 + nvidia-cusparse-cu12==12.5.10.65
 + nvidia-cusparselt-cu12==0.7.1
 + nvidia-nccl-cu12==2.28.9
 + nvidia-nvjitlink-cu12==12.9.86
 + nvidia-nvshmem-cu12==3.4.5
 + nvidia-nvtx-cu12==12.9.79
 + packaging==26.3
 + psutil==7.2.2
 + pygments==2.21.0
 + pyyaml==6.0.3
 + regex==2026.9.10
 + rich==15.0.0
 + safetensors==0.8.0
 + setuptools==81.0.0
 + shellingham==1.5.4
 + sympy==1.14.0
 + tokenizers==0.23.1
 + torch==2.11.0+cu129
 + tqdm==4.70.1
 + transformers==5.16.1
 + triton==3.6.0
 + typer==0.27.2
 + typing-extensions==4.16.0

(exit 0, 1s)
$ /home/marimo/CS6013/23B1225/Week06/Compression_20/Submission01/.venv/bin/python compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none --output_path /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_20/compressed --technique gptqv2
  (log: logs/w06_gptqv2_20_compress.log)
(exit 0, 19.8 min, peak GPU 21.8 GiB)
[gptqv2] layer 26 mlp.up_proj                  int3_g128 gptqv2  v2-rtn=-197.1077  v2-v1=-12.4414  asym=0.0304
[gptqv2] layer 26 mlp.down_proj                int3_g128 gptqv2  v2-rtn=-6.4666  v2-v1=-0.6644  asym=0.0414
[gptqv2] layer 26/31 done in   31.6s  elapsed   13.7 min  eta    2.5 min
[gptqv2] layer 27 self_attn.q_proj             int3_g128 gptqv2  v2-rtn=-401.6128  v2-v1=-25.3735  asym=0.0337
[gptqv2] layer 27 self_attn.k_proj             int3_g128 gptqv2  v2-rtn=-69.9690  v2-v1=-2.2294  asym=0.0337
[gptqv2] layer 27 self_attn.v_proj             int3_g128 gptqv2  v2-rtn=-126.0298  v2-v1=-5.6463  asym=0.0337
[gptqv2] layer 27 self_attn.o_proj             int3_g128 gptqv2  v2-rtn=-14.1763  v2-v1=-0.4931  asym=0.0340
[gptqv2] layer 27 mlp.gate_proj                int3_g128 gptqv2  v2-rtn=-517.9727  v2-v1=-24.0158  asym=0.0294
[gptqv2] layer 27 mlp.up_proj                  int3_g128 gptqv2  v2-rtn=-211.6901  v2-v1=-12.1728  asym=0.0294
[gptqv2] layer 27 mlp.down_proj                int3_g128 gptqv2  v2-rtn=-8.5133  v2-v1=-0.6786  asym=0.0375
[gptqv2] layer 27/31 done in   28.7s  elapsed   14.1 min  eta    2.0 min
[gptqv2] layer 28 linear_attn.out_proj         int3_g128 gptqv2  v2-rtn=-6.4509  v2-v1=-0.1809  asym=0.0289
[gptqv2] layer 28 linear_attn.in_proj_qkv      int3_g128 gptqv2  v2-rtn=-836.5009  v2-v1=-41.9233  asym=0.0288
[gptqv2] layer 28 linear_attn.in_proj_z        int3_g128 gptqv2  v2-rtn=-410.3893  v2-v1=-18.2804  asym=0.0288
[gptqv2] layer 28 mlp.gate_proj                int3_g128 gptqv2  v2-rtn=-540.0685  v2-v1=-23.9273  asym=0.0299
[gptqv2] layer 28 mlp.up_proj                  int3_g128 gptqv2  v2-rtn=-238.0338  v2-v1=-12.6946  asym=0.0299
[gptqv2] layer 28 mlp.down_proj                int3_g128 gptqv2  v2-rtn=-9.5792  v2-v1=-0.7162  asym=0.0398
[gptqv2] layer 28/31 done in   32.2s  elapsed   14.7 min  eta    1.5 min
[gptqv2] layer 29 linear_attn.out_proj         int3_g128 gptqv2  v2-rtn=-4.9013  v2-v1=-0.2072  asym=0.0540
[gptqv2] layer 29 linear_attn.in_proj_qkv      int3_g128 gptqv2  v2-rtn=-610.2444  v2-v1=-26.3805  asym=0.0269
[gptqv2] layer 29 linear_attn.in_proj_z        int3_g128 gptqv2  v2-rtn=-373.5409  v2-v1=-15.3508  asym=0.0269
[gptqv2] layer 29 mlp.gate_proj                int3_g128 gptqv2  v2-rtn=-598.0097  v2-v1=-25.6547  asym=0.0308
[gptqv2] layer 29 mlp.up_proj                  int3_g128 gptqv2  v2-rtn=-271.8200  v2-v1=-14.2403  asym=0.0308
[gptqv2] layer 29 mlp.down_proj                int3_g128 gptqv2  v2-rtn=-15.0391  v2-v1=-0.9524  asym=0.0315
[gptqv2] layer 29/31 done in   31.9s  elapsed   15.2 min  eta    1.0 min
[gptqv2] layer 30 linear_attn.out_proj         int3_g128 gptqv2  v2-rtn=-18.1897  v2-v1=-0.6531  asym=0.0418
[gptqv2] layer 30 linear_attn.in_proj_qkv      int3_g128 gptqv2  v2-rtn=-665.2823  v2-v1=-28.6448  asym=0.0271
[gptqv2] layer 30 linear_attn.in_proj_z        int3_g128 gptqv2  v2-rtn=-334.2975  v2-v1=-14.0928  asym=0.0271
[gptqv2] layer 30 mlp.gate_proj                int3_g128 gptqv2  v2-rtn=-519.8278  v2-v1=-23.5321  asym=0.0340
[gptqv2] layer 30 mlp.up_proj                  int3_g128 gptqv2  v2-rtn=-272.9336  v2-v1=-14.1717  asym=0.0340
[gptqv2] layer 30 mlp.down_proj                int3_g128 gptqv2  v2-rtn=-20.9091  v2-v1=-1.7367  asym=0.0583
[gptqv2] layer 30/31 done in   32.3s  elapsed   15.8 min  eta    0.5 min
[gptqv2] layer 31 self_attn.q_proj             int3_g128 gptqv2  v2-rtn=-435.1849  v2-v1=-26.3978  asym=0.0355
[gptqv2] layer 31 self_attn.k_proj             int3_g128 gptqv2  v2-rtn=-63.4803  v2-v1=-2.5724  asym=0.0355
[gptqv2] layer 31 self_attn.v_proj             int3_g128 gptqv2  v2-rtn=-121.9744  v2-v1=-7.5422  asym=0.0355
[gptqv2] layer 31 self_attn.o_proj             int3_g128 gptqv2  v2-rtn=-50.7062  v2-v1=-1.1352  asym=0.0381
[gptqv2] layer 31 mlp.gate_proj                int3_g128 gptqv2  v2-rtn=-453.0581  v2-v1=-24.9964  asym=0.0306
[gptqv2] layer 31 mlp.up_proj                  int3_g128 gptqv2  v2-rtn=-265.7811  v2-v1=-17.2918  asym=0.0306
[gptqv2] layer 31 mlp.down_proj                int3_g128 gptqv2  v2-rtn=-62.3924  v2-v1=-7.5423  asym=0.0737
[gptqv2] layer 31/31 done in   28.8s  elapsed   16.2 min  eta    0.0 min
[gptqv2] {'targets': 200, 'gptqv2_chosen': 200, 'rtn_chosen': 0, 'gptqv2_exceptions': 0, 'v2_minus_v1': {'n': 200, 'median': -3.442221, 'best': -41.923309, 'worst': 0.0, 'improved': 194}, 'asymmetry': {'median': 0.0305,
[validation] relative reconstruction error by storage label:
    int3  n= 201  median 0.2614  max 0.3185  ceiling 0.8
    raw   n= 225  median 0.0000  max 0.0022  ceiling 0.0066
[validation] worst tensors:
    0.3185  int3  model.language_model.layers.27.self_attn.k_proj.weight
    0.3051  int3  model.language_model.layers.27.self_attn.v_proj.weight
    0.3021  int3  model.language_model.layers.31.mlp.down_proj.weight
    0.2982  int3  model.language_model.layers.23.self_attn.k_proj.weight
    0.2971  int3  model.language_model.layers.31.self_attn.k_proj.weight
    0.2938  int3  model.language_model.layers.0.mlp.down_proj.weight
    0.2906  int3  model.language_model.layers.31.self_attn.o_proj.weight
    0.2873  int3  model.language_model.layers.30.mlp.down_proj.weight
    0.2858  int3  model.language_model.layers.31.self_attn.v_proj.weight
    0.2855  int3  model.language_model.layers.23.self_attn.v_proj.weight
[size] text 1,674,851,328 bytes  vision 667,028,480 bytes  size_frac 19.356%  (graders' denominator 8.0585 GiB)
Fetching 7 files:   0%|          | 0/7 [00:00<?, ?it/s]
[artifact] copied base assets verbatim: ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.jinja', 'preprocessor_config.json', 'video_preprocessor_config.json']
[pipeline] saved to /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_20/compressed
[pipeline] post-save OK: size_frac 19.356% measured from disk with the graders' rule
===== GPTQv2 20% (w3g128_flat) =====
Q1 peak GPU   : 21.77 GiB
Q2 wall time  : 19.76 min
   size_frac  : 19.356%  (target denominator 8.0585 GiB)
   technique  : gptqv2  alpha 0.25  calib 128 batches / 456,023 tokens

Q3 relative reconstruction error by storage label (ceilings are loose on purpose; these are what to tighten them to):
     int3   n= 201  median 0.2614  max 0.3185  ceiling 0.8  headroom 2.5x
     raw    n= 225  median 0.0000  max 0.0022  ceiling 0.0066  headroom 3.0x

Q4 GPTQv2 vs GPTQ, identical Hessians and streams: {'n': 200, 'median': -3.442221, 'best': -41.923309, 'worst': 0.0, 'improved': 194}
   referee    : 200 tensors took GPTQv2, 0 fell back to RTN, 0 exceptions
   asymmetry  : {'median': 0.0305, 'max': 0.1073}

   asymmetry by layer (must be 0.0000 at layer 0 and grow with depth):
     layer  0  mean 0.0000  max 0.0000
     layer  4  mean 0.0230  max 0.0626
     layer  8  mean 0.0334  max 0.0861
     layer 12  mean 0.0426  max 0.1039
     layer 16  mean 0.0480  max 0.0968
     layer 20  mean 0.0395  max 0.0613
     layer 24  mean 0.0357  max 0.0529
     layer 28  mean 0.0310  max 0.0398
     layer 31  mean 0.0400  max 0.0737

   best 5 tensors for GPTQv2 (v2 - v1, negative is better):
     -41.92331  layers.28.linear_attn.in_proj_qkv.weight
     -33.22887  layers.25.linear_attn.in_proj_qkv.weight
     -32.95755  layers.20.linear_attn.in_proj_qkv.weight
     -32.34688  layers.24.linear_attn.in_proj_qkv.weight
     -30.76343  layers.21.linear_attn.in_proj_qkv.weight
   worst 5 BEYOND layer 0 (layer 0 is exactly 0 by construction, 6 tensors):
     -0.00376  layers.1.mlp.down_proj.weight
     -0.00320  layers.4.linear_attn.out_proj.weight
     -0.00212  layers.3.self_attn.o_proj.weight
     -0.00109  layers.2.linear_attn.out_proj.weight
     -0.00077  layers.1.linear_attn.out_proj.weight
   of 194 tensors beyond layer 0: 194 improved, 0 got worse
$ /home/marimo/CS6013/23B1225/Week06/Compression_20/Submission01/.venv/bin/python decompress.py --model_name Qwen-3.5-4B --checkpoint_path /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_20/compressed --output_path /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_20/restored
  (log: logs/w06_gptqv2_20_decompress.log)
(exit 0, 5.0 min)
$ /home/marimo/CS6013/23B1225/Week06/Compression_20/Submission01/.venv/bin/python logs/w06_gen.py /home/marimo/CS6013/23B1225/artifacts/w06_gptqv2_20/restored

Loading weights:   0%|          | 0/723 [00:00<?, ?it/s]
Loading weights:  44%|████▍     | 318/723 [00:00<00:00, 3165.18it/s]
Loading weights: 100%|██████████| 723/723 [00:00<00:00, 4819.05it/s]
'To calculate $17 \\times 23$:\n\n1.  Multiply 17 by 20: $17 \\times 20 = 340$\n2.  Multiply 17 by '

(exit 0, 9s)

"""