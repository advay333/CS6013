# MoLab runbook - CS6013 Week 05, HARDER EVAL.
#
# marimo is a PURE PYTHON notebook: no `!command`, no `%cd`, no `%pip`.
# It also forbids assigning the same NAME in two different cells, which is
# why the two server handles below are server_base and server_rtn.
# Everything goes through subprocess and os.chdir. Paste each block into its
# own cell, run one, read the output, then decide.
#
# Hardware: RTX PRO 6000 Blackwell, ~96 GB, sm_120, CUDA 13. bf16 is native,
# so `--dtype auto` serves our bf16 restore with no override.
#
# WHY THIS EVAL CHANGED
# ---------------------
# The Week04 baseline comparison (n=100, MATH-500, full 32K budget) showed:
#
#   metric              baseline   rtn40
#   accuracy              0.890    0.770
#   parse_rate            0.940    0.840
#   accuracy | parsed     0.947    0.917   <- reasoning barely moved
#   truncation_rate       0.080    0.160
#
# 9.2 of the 12 lost points are TERMINATION failure, only 2.8 are reasoning.
# All 16 unparsed completions used exactly 32000 tokens. The model has not
# forgotten how to do maths; it has forgotten how to stop.
#
# And the damage is entirely in the hard tail:
#   levels 1-3 (n=43): 0.953 -> 0.907, parse rate flat.   NO SIGNAL.
#   levels 4-5 (n=57): 0.842 -> 0.667, parse 0.912 -> 0.737.
#   GSM8K: 0.930 -> 0.920, parse 1.000 both, zero truncation. SATURATED.
#
# So: GSM8K is demoted to a smoke check, the primary benchmark becomes
# MATH-500 levels 4-5, and AIME is added as a stretch tier. The primary
# iteration metric is TRUNCATION RATE on the hard subset - it moves first,
# it is the actual failure, and it is readable at small n.

# ---------------------------------------------------------------- cell 1: helpers
import os
import subprocess
import sys
import time
from pathlib import Path

import requests


def sh(cmd, cwd=None, check=False, quiet=False):
    """Run a shell command and stream output. marimo has no ! magic."""
    print(f"$ {cmd}")
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet:
        print(p.stdout)
    if check and p.returncode != 0:
        raise RuntimeError(f"exit {p.returncode}: {cmd}")
    return p.stdout


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free "
       "--format=csv,noheader")
    sh("nvidia-smi --query-compute-apps=pid,used_memory,process_name "
       "--format=csv,noheader || echo '(no compute apps)'")


def kill_stale():
    """Reap orphaned vLLM processes still holding GPU memory.

    serve() returns None when the engine dies, so stop() never runs and the
    process lingers. Run this before every retry.
    """
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def diagnose_log(log="logs/vllm.log", tail=250):
    """Find the REAL failure. vLLM re-raises a generic 'Engine core
    initialization failed' from the API server; the cause is hundreds of lines
    up, tagged with the EngineCore pid."""
    lines = open(log, errors="replace").readlines()
    print(f"--- {log}: {len(lines)} lines ---")
    keys = ("EngineCore", "ERROR", "Error:", "Traceback", "Exception",
            "not supported", "Unsupported", "out of memory", "ValueError",
            "RuntimeError", "ImportError", "AssertionError")
    noise = ("Engine core initialization failed", "See root cause above")
    hits = [(i, l) for i, l in enumerate(lines)
            if any(k in l for k in keys) and not any(n in l for n in noise)]
    print(f"--- {len(hits)} candidate root-cause lines ---")
    for i, l in hits[:60]:
        print(f"{i:>6}| {l.rstrip()[:200]}")
    first = next((i for i, l in hits if "EngineCore" in l), None)
    if first is not None:
        print("")
        print(f"--- context around first EngineCore line {first} ---")
        for l in lines[max(0, first - 10):first + 60]:
            print(l.rstrip()[:200])
    print("")
    print(f"--- last {tail} lines ---")
    for l in lines[-tail:]:
        print(l.rstrip()[:200])


def serve(model_path, name="Qwen/Qwen3.5-4B", max_len=33000, port=8000,
          log="logs/vllm.log", extra=None, wait_s=1800, env=None,
          gpu_util=0.80):
    """Launch vLLM detached and block until /health answers.

    Three settings here are load-bearing, each learned the hard way:
      VLLM_USE_FLASHINFER_SAMPLER=0 - FlashInfer JIT-compiles its sampling
        kernel and needs nvcc, which this image lacks. Without this the engine
        dies at the final warmup step, AFTER loading the model successfully.
      gpu_util=0.80 - the fraction is of TOTAL VRAM, not free. 0.90 asks for
        85.5 GiB of 95 and fails whenever anything else holds memory.
      --dtype auto - correct on Blackwell; bf16 is native here.
    """
    cmd = [VPY, "-m", "vllm.entrypoints.openai.api_server",
           "--model", str(model_path), "--served-model-name", name,
           "--tensor-parallel-size", "1",
           "--dtype", "auto",
           "--max-model-len", str(max_len),
           "--gpu-memory-utilization", str(gpu_util),
           "--port", str(port)] + (extra or [])
    run_env = dict(os.environ)
    run_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if env:
        run_env.update(env)
    print(" ".join(cmd))
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=run_env)
    for i in range(wait_s // 10):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"server up after ~{i * 10}s")
                return p
        except Exception:
            pass
        if p.poll() is not None:
            print("SERVER DIED")
            diagnose_log(log)
            return None
        time.sleep(10)
    print("timed out; inspect", log)
    return p


def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    time.sleep(5)
    print("server stopped")


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
print(sys.version)

# ---------------------------------------------------------------- cell 2: env, repo, token
# The venv already exists from the last session; this is idempotent.
VENV = Path.home() / "vllmenv"
VPY = str(VENV / "bin" / "python")
if not Path(VPY).exists():
    sh(f"{sys.executable} -m venv {VENV}")          # NOT --system-site-packages
    sh(f"{VPY} -m pip install -q -U pip setuptools wheel")
    sh(f"{VPY} -m pip install vllm datasets openai")
sh(f"{VPY} -c \"import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)\"")

REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)
print("cwd:", os.getcwd())

# Subprocesses inherit os.environ, NOT notebook globals. Export the token.
os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

sh(f"{VPY} tests/test_packing.py | tail -2")
sh(f"{VPY} tests/test_math_grading.py | tail -2")
# Both must say ALL PASS before any number below is worth believing.

# ---------------------------------------------------------------- cell 3: the eval protocol
# One function, so every run uses identical settings. Pairing REQUIRES that
# --dataset, --limit and --seed match across runs, or compare_runs.py will
# find no overlapping question ids.

CONC = 32          # KV cache showed 66x headroom at 33K; 16 was over-cautious
CAP = 32000        # the official token budget. Do not lower it: the failure
                   # we are chasing IS running out of budget.


def evaluate(tag, dataset, limit, min_level=None, cap=CAP, conc=CONC):
    """Run one benchmark against the live server and write results/<tag>.json."""
    out = f"results/{tag}.json"
    cmd = (f"{VPY} evaluation/run_math_eval.py --dataset {dataset} "
           f"--limit {limit} --max-new-tokens {cap} --concurrency {conc} "
           f"--seed 42 --save-text --output {out}")
    if min_level is not None:
        cmd += f" --min-level {min_level}"
    sh(cmd)
    return out


def full_suite(prefix):
    """Smoke check, then the benchmark that actually discriminates, then the
    stretch tier. Stop after the primary if time is short."""
    evaluate(f"{prefix}_gsm8k_smoke", "gsm8k", 20)          # regression only
    evaluate(f"{prefix}_math500hard", "math500_hard", 200)  # PRIMARY
    evaluate(f"{prefix}_aime24", "aime24", 30)              # stretch
    return prefix


# --save-text is on deliberately. It makes the files big, but a truncated
# generation is the thing we are studying and the only way to tell a
# repetition loop from honest long reasoning is to read one.

# ---------------------------------------------------------------- cell 4: HARD BASELINE
# The existing results/w05_baseline_math500.json is a DIFFERENT sample (all
# levels, n=100). It cannot be paired against a levels-4-5 run. We need a new
# baseline on the exact protocol every candidate will be measured on.
kill_stale()
server_base = serve("Qwen/Qwen3.5-4B")
full_suite("w05h_baseline")
stop(server_base)

# Expected wall clock: gsm8k smoke ~2 min, math500_hard n=200 ~35-45 min
# (hard problems ran 9-16K tokens each), aime24 ~15 min. Call it an hour.

# ---------------------------------------------------------------- cell 5: HARD rtn40 (the Week04 submission)
# Re-measure the shipped checkpoint on the harder protocol, so every future
# recipe has both an uncompressed ceiling and a known-bad floor to beat.
from huggingface_hub import snapshot_download

W04 = "advay333/23B1225-Week04-Compression-40-Submission01"
if not (WORK / "ckpt_w04_compressed").exists():
    snapshot_download(W04, local_dir=str(WORK / "ckpt_w04_compressed"))
if not (WORK / "restored_w04").exists():
    sh(f"{VPY} decompress.py --model_name Qwen/Qwen3.5-4B "
       f"--checkpoint_path {WORK / 'ckpt_w04_compressed'} "
       f"--output_path {WORK / 'restored_w04'}",
       cwd=WORK / "Week04" / "Compression_40" / "Submission01")

kill_stale()
server_rtn = serve(WORK / "restored_w04")
full_suite("w05h_rtn40")
stop(server_rtn)

# ---------------------------------------------------------------- cell 6: the comparison that matters
# Paired. Both runs cover identical question ids, so McNemar applies and is far
# stronger than independent-sample intervals - on the n=100 run the naive
# interval was +-10.3 points and looked inconclusive while McNemar gave
# p = 0.000488.
sh(f"{VPY} evaluation/compare_runs.py "
   f"results/w05h_baseline_math500hard.json results/w05h_rtn40_math500hard.json")

sh(f"{VPY} evaluation/compare_runs.py "
   f"results/w05h_baseline_aime24.json results/w05h_rtn40_aime24.json")

# READ THE OUTPUT FOR:
#   1. truncation_rate delta   - the primary signal. If a new recipe does not
#                                move this, it has not fixed the real problem.
#   2. the decomposition       - termination vs reasoning. They need different
#                                fixes, so never accept the summed number.
#   3. "EVERY parse failure is a truncation" - if that line prints, the model
#                                is failing to stop, not failing to think.

# ---------------------------------------------------------------- cell 7: read an actual failure
# Numbers say the model does not terminate. This says WHY. Print the tail of a
# truncated generation and look: is it looping on a phrase, restarting the
# problem, or genuinely still working?
import json

recs = json.load(open("results/w05h_rtn40_math500hard.json"))["records"]
bad = [r for r in recs if r["pred"] is None][:3]
print(f"{len(bad)} of {len(recs)} unparsed; showing the last 1200 chars of each\n")
for r in bad:
    print("=" * 70)
    print(f"qid={r['qid']} level={r['meta'].get('level')} "
          f"tokens={r['completion_tokens']} truncated={r['truncated']}")
    print("..." + r.get("text", "")[-1200:])
    print()

# ---------------------------------------------------------------- cell 8: candidate recipes (after GPTQ lands)
# Template for measuring any new checkpoint on the identical protocol.
#
# CAND = "w05h_gptq40"
# sh(f"{VPY} compress.py --model_name Qwen/Qwen3.5-4B "
#    f"--checkpoint_path {WORK/'base'} --output_path {WORK/'ckpt_'+CAND} "
#    f"--recipe compression/configs/w4g64_mixed.json",
#    cwd=WORK/"Week05"/"Compression_40"/"Submission01")
# sh(f"{VPY} decompress.py --model_name Qwen/Qwen3.5-4B "
#    f"--checkpoint_path {WORK/'ckpt_'+CAND} --output_path {WORK/'restored_'+CAND}",
#    cwd=WORK/"Week05"/"Compression_40"/"Submission01")
# kill_stale(); server_cand = serve(WORK/("restored_"+CAND))
# full_suite(CAND); stop(server_cand)
# sh(f"{VPY} evaluation/compare_runs.py "
#    f"results/w05h_baseline_math500hard.json results/{CAND}_math500hard.json")
#
# UPLOAD THE COMPRESSED CHECKPOINT TO HF BEFORE EVALUATING IT. If the session
# dies mid-eval you keep the artifact and lose only the measurement.
