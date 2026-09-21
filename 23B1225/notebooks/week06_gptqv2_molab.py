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
