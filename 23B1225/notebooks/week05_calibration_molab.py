# MoLab runbook - CS6013 Week 05, GPTQ CALIBRATION TRACES.
#
# Goal: base-model reasoning traces generated in the SAME environment the
# graders test in, on every hard problem we can reach, 4 samples each:
#   MATH-500 levels 4-5 (262) + AIME 2024 (30) + AIME 2025 (30) = 322 problems
#   x 4 samples = 1288 completions, up to 32K tokens each.
#
# "Same environment" means:
#   * their pinned venv, built from their pyproject with `uv sync --extra cuda129`
#     (vLLM 0.22.0, torch 2.11.0 cu129, transformers 5.16.1, math-verify)
#   * their vLLM flags from eval.sh: --dtype bfloat16 --language-model-only
#     --max-model-len 33000 (1000 prompt + 32000 generation)
#   * their prompt, request arguments, response stripping and answer grading,
#     imported from their own code by tools/generate_traces.py
# Only memory knobs differ (gpu util, max-num-seqs), for throughput. They do
# not change what the model computes.
#
# BEFORE RUNNING: commit and push the working tree, so the clone below has
# tools/generate_traces.py and tests/fixtures/grader/.
#
# marimo is pure Python: no `!`, no `%`. Every name is assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests


def sh(cmd, cwd=None, check=False, quiet=False):
    """Run a shell command and print its output. marimo has no ! magic."""
    print(f"$ {cmd}")
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet:
        print(p.stdout)
    if check and p.returncode != 0:
        raise RuntimeError(f"exit {p.returncode}: {cmd}")
    return p.stdout


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")
    sh("nvidia-smi --query-compute-apps=pid,used_memory,process_name "
       "--format=csv,noheader || echo '(no compute apps)'")


def kill_stale():
    """Reap orphaned vLLM processes still holding GPU memory."""
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def diagnose_log(log, tail=200):
    """vLLM re-raises a generic error from the API server; the real cause is
    further up, tagged with the EngineCore pid."""
    lines = open(log, errors="replace").readlines()
    keys = ("EngineCore", "ERROR", "Error:", "Traceback", "Exception", "out of memory",
            "ValueError", "RuntimeError", "ImportError", "AssertionError")
    noise = ("Engine core initialization failed", "See root cause above")
    hits = [(i, l) for i, l in enumerate(lines) if any(k in l for k in keys)
            and not any(n in l for n in noise)]
    print(f"--- {log}: {len(lines)} lines, {len(hits)} candidate root-cause lines ---")
    for i, l in hits[:60]:
        print(f"{i:>6}| {l.rstrip()[:200]}")
    print(f"--- last {tail} lines ---")
    for l in lines[-tail:]:
        print(l.rstrip()[:200])


def serve_like_graders(python, model="Qwen/Qwen3.5-4B", port=8000, log="logs/vllm_traces.log",
                       gpu_util=0.80, max_num_seqs=64, wait_s=1800, extra_env=None):
    """The graders' eval.sh launch line, with only the memory knobs changed."""
    cmd = [python, "-m", "vllm.entrypoints.openai.api_server",
           "--model", model,
           "--served-model-name", "qwen-3.5-4b",
           "--tensor-parallel-size", "1",
           "--dtype", "bfloat16",
           "--max-model-len", "33000",
           "--language-model-only",
           "--port", str(port),
           "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    env.update(extra_env or {})
    print(" ".join(cmd))
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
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


def stop_server(p):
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

# ---------------------------------------------------------------- cell 2: our repo
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)
sh("git log -1 --oneline", cwd=REPO)
assert (WORK / "tools" / "generate_traces.py").exists(), "push the working tree first"

# The base model is public; a token only raises rate limits. Define HF_TOKEN in
# a scratch cell if you have one. NEVER paste it into this file.
if "HF_TOKEN" in globals():
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

# ---------------------------------------------------------------- cell 3: the graders' environment
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
GRADER_COMMIT = "31e1a8d"
if not GRADER_REPO.exists():
    sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
sh("git fetch -q && git checkout -q " + GRADER_COMMIT + " && git log -1 --oneline", cwd=GRADER_REPO)

sh(f"{sys.executable} -m pip install -q -U uv")

# marimo runs inside its own uv environment, and the variables it exports
# (VIRTUAL_ENV, UV_PYTHON, ...) make uv resolve MoLab's Python 3.13. The graders
# pin ==3.12.*, so strip those variables for these commands, install a managed
# 3.12, and sync against it explicitly.
sh("env | grep -E '^(UV_|VIRTUAL_ENV|PYTHONHOME|PYTHONPATH)' || echo '(no uv/python env vars)'")
UV_ENV = "env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME -u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic"
sh(f"{UV_ENV} uv python install 3.12", check=True)
sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
sh(f"{GPY} -c \"import sys, vllm, torch, transformers, math_verify; "
   f"print(sys.version.split()[0], '| vllm', vllm.__version__, '| torch', torch.__version__, "
   f"'| transformers', transformers.__version__, '| cuda ok', torch.cuda.is_available())\"")
# Expect: 3.12.x | vllm 0.22.0 | torch 2.11.0+cu129 | transformers 5.16.1 | cuda ok True

# Our vendored copies must be byte-identical to what we just checked out.
for _rel in ("evaluation/common.py", "eval_config.yaml", "eval.sh", "pyproject.toml"):
    _src = "configs/eval_config.yaml" if _rel == "eval_config.yaml" else _rel
    _same = (GRADER_REPO / _src).read_bytes() == (WORK / "tests/fixtures/grader" / _rel).read_bytes()
    print(f"vendored {_rel:<22} identical to {GRADER_COMMIT}: {_same}")

# ---------------------------------------------------------------- cell 3b: the CUDA 13 runtime vLLM needs
# PyPI vllm 0.22.0 is compiled against CUDA 13 (it depends on cu13 packages, as
# does PyPI torch 2.11.0). The graders' pyproject swaps torch for the cu129
# build. libcudart.so.13 IS in their venv (site-packages/nvidia/cu13/lib, pulled
# in by vLLM's cu13 dependencies), but torch cu129 only preloads its CUDA 12
# libraries, so the loader never looks there and vllm._C cannot load. Measured
# on MoLab: the runtime install below is a no-op; the fix is LD_LIBRARY_PATH
# alone, for the server process. No package is added or changed.
#
# In the ldd output, libtorch*.so and libc10*.so stay "not found" even after
# the fix. That is expected: `import torch` loads them into the process before
# vllm._C, which ldd cannot know. The import test is the check that matters.
VLLM_C = sh(f"{GPY} -c \"import importlib.util, pathlib; "
            f"print(next(pathlib.Path(importlib.util.find_spec('vllm').origin).parent.glob('_C*.so')))\"",
            quiet=True).strip().splitlines()[-1]
print("vllm extension:", VLLM_C)
sh(f"ldd {VLLM_C} | grep 'not found' || echo '(nothing missing)'")
sh(f"find {GRADER_REPO / '.venv'} -name 'libcudart.so*'")
sh("ldconfig -p | grep libcudart || echo '(no system libcudart)'")

sh(f"{UV_ENV} uv pip install --python {GPY} 'nvidia-cuda-runtime==13.0.*'", check=True)
CU13_LIBS = sorted({str(p.parent) for p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
print("CUDA 13 runtime dirs:", CU13_LIBS)
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13_LIBS + [os.environ.get("LD_LIBRARY_PATH", "")])}

sh(f"LD_LIBRARY_PATH={SERVER_ENV['LD_LIBRARY_PATH']} ldd {VLLM_C} | grep 'not found' || echo '(nothing missing)'")
sh(f"LD_LIBRARY_PATH={SERVER_ENV['LD_LIBRARY_PATH']} {GPY} -c \"import torch, vllm._C; "
   f"print('vllm._C loads | torch cuda', torch.version.cuda, '| device', torch.cuda.get_device_name(0))\"")
# Expect "(nothing missing)" and "vllm._C loads". If ldd still lists a missing
# lib, send the output before going further.

# ---------------------------------------------------------------- cell 4: offline tests, in their venv
sh(f"{GPY} tests/test_generate_traces.py | tail -3")
sh(f"{GPY} tests/test_make_calibration.py | tail -3")
# Both must say ALL PASS.

# ---------------------------------------------------------------- cell 5: serve the base model
kill_stale()
server_traces = serve_like_graders(GPY, extra_env=SERVER_ENV)

# ---------------------------------------------------------------- cell 6: smoke run
# Two AIME problems, one sample each. Check the record by eye before the long run.
sh(f"{GPY} tools/generate_traces.py --dataset aime24 --samples 1 --limit 2 "
   f"--output results/smoke_traces.json")
smoke = json.load(open("results/smoke_traces.json"))
for _r in smoke["records"]:
    print({_k: _r[_k] for _k in ("qid", "seed", "correct", "finish_reason", "completion_tokens", "pred", "gold")})
    print("   text head:", repr(_r["text"][:160]))
    print("   text tail:", repr(_r["text"][-160:]))
for _p in ("results/smoke_traces.json", "results/smoke_traces.partial.jsonl"):
    Path(_p).unlink(missing_ok=True)

# ---------------------------------------------------------------- cell 7: the full run
# Resumable: if the session dies, rerun cells 1-3 and 5, then this cell. Every
# finished completion is already in results/*.partial.jsonl and is skipped.
# Extrapolating from the baseline runs' wall clock, expect roughly two hours.
TRACE_RUNS = [("aime24", "w05t_base_aime24"),
              ("aime25", "w05t_base_aime25"),
              ("math500_hard", "w05t_base_math500hard")]
for _dataset, _tag in TRACE_RUNS:
    sh(f"{GPY} tools/generate_traces.py --dataset {_dataset} --samples 4 "
       f"--concurrency 64 --output results/{_tag}.json")

# ---------------------------------------------------------------- cell 8: check completeness, stop
all_complete = True
for _dataset, _tag in TRACE_RUNS:
    _s = json.load(open(f"results/{_tag}.json"))["summary"]
    all_complete &= _s["complete"]
    print(f"{_tag:<26} n={_s['n']:>4}  complete={_s['complete']}  acc={_s['accuracy']:.3f}  "
          f"trunc={_s['truncation_rate']:.3f}  mean_tok={_s['mean_completion_tokens']:.0f}")
if all_complete:
    stop_server(server_traces)
    for _dataset, _tag in TRACE_RUNS:
        Path(f"results/{_tag}.partial.jsonl").unlink(missing_ok=True)
    print("done. Commit results/w05t_base_*.json (not the .partial.jsonl files) and push.")
else:
    print("INCOMPLETE: rerun cell 7; the server is still up")

# ---------------------------------------------------------------- cell 9: what the filters would keep
# For the filter decision. Nothing is written into the submission folder here.
sys.path.insert(0, str(WORK / "tools"))
import make_calibration as mcal

for _dataset, _tag in TRACE_RUNS:
    _recs = json.load(open(f"results/{_tag}.json"))["records"]
    for _q in (1.0, 0.75, 0.5):
        _kept, _counts = mcal.select(_recs, wait_quantile=_q, max_repetition=0.05)
        print(f"{_tag:<26} wait_quantile={_q:<4}  kept {len(_kept):>4}/{len(_recs)}  "
              f"problems covered {len({_x['qid'] for _x in _kept}):>3}  {_counts}")
