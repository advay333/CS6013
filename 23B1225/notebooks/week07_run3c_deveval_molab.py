# MoLab runbook - CS6013 Week 07, RUN 3C: generation eval of the Run 3B winner on the dev set.
#
# WHY (WEEK07_PLAN.md section 5.1): the proxy (Run 3B) is teacher-forced; our
# 20% failures were TERMINATION (outputs too long, truncated at 32K), and the
# proxy's termination signal lq(</think>) is one noisy position per trace that
# has been checked against real generation length only once. This run
# generates with the graders' exact requests on the 123 held-out dev problems
# (AIME 2025/26, HMMT Feb 2025/26), 2 samples each (seeds 42, 43), and compares
# with base's dev traces paired by problem AND seed (base samples 0, 1 used the
# same two seeds): accuracy, parse rate, truncation, the termination/reasoning
# decomposition, and a sign test on length.
#
# Not a gate on submitting unless the candidate is clearly worse than Week06;
# it is the evidence the report needs, and it tells us whether the shorter /
# longer direction holds.
#
# Needs: the candidate's checkpoint - this disk's Run 3B restored/ dir, or the
# private research repo (Run 3B cell 8; then HF_TOKEN in a scratch cell).
# GPU, the whole card. ~1.1-1.3 h generation (bandwidth bound, ~1.8-2K tok/s
# at 96 sequences) + ~15 min graders' venv if new + ~5 min decompress.
#
#   1   helpers
#   2   repo + WHICH CANDIDATE (set CAND)
#   3   environments: submission venv (decompress), graders' venv (vLLM)
#   4   the candidate's restored checkpoint (local, or download + decompress)
#   5   serve it with the graders' flags
#   6   generate: dev, 2 samples
#   7   stop; paired analysis vs base                          <- SEND BACK
#   8   upload the traces to HF (optional); what to commit
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import shutil
import subprocess
import sys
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


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv")


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo + candidate
# CAND: the Run 3B variant to evaluate (the report's lower-KL one unless its
# termination signal says otherwise). Must be a key of Run 3B's VARIANTS.
CAND = "C1_alloc"

REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
ART = WORK / "artifacts"
sh("git log -1 --oneline", cwd=REPO)
if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
TAG = f"w07r3c_{CAND}"
print("candidate:", CAND, "| tag:", TAG)

# ---------------------------------------------------------------- cell 3: environments
import requests  # noqa: E402

UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
SUB = WORK / "Week07" / "Compression_20" / "Submission01"
if not (SUB / ".venv" / "bin" / "python").exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True)
SPY = str(SUB / ".venv" / "bin" / "python")

# The graders' venv has vLLM built for CUDA 13 while their torch is cu129;
# libcudart.so.13 is inside the venv but not on the loader path
# (CLAUDE_CONTEXT section 7).
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"{UV_ENV} uv python install 3.12", check=True)
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}",
           check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"


def kill_stale():
    """Stale engines hold VRAM and the next server then fails to allocate."""
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(python, model, extra_env, log, port=8000, gpu_util=0.90,
                       max_num_seqs=96, wait_s=1800):
    """The graders' eval.sh launch line; only the memory knobs differ. 96
    sequences: 256 filled the KV cache and thrashed in Run 1A (5.8K -> 1K tok/s)."""
    cmd = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
           "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
           "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")   # FlashInfer JIT needs nvcc
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    env.update(extra_env)
    print(" ".join(cmd))
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for i in range(wait_s // 10):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"server up after ~{i * 10}s")
                return p
        except Exception:
            pass
        if p.poll() is not None:
            print("SERVER DIED")
            tail(log, 80)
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


# ---------------------------------------------------------------- cell 4: the candidate checkpoint
# Run 3B's restored dir on this disk, else: download the compressed checkpoint
# from the private research repo and decompress it with the submission's code.
RESEARCH_REPO = "advay333/23B1225-cs6013-research"
CAND_DIR = ART / f"w07r3b_{CAND}"
RESTORED = CAND_DIR / "restored"
if not (RESTORED / "config.json").exists():
    from huggingface_hub import snapshot_download

    assert os.environ.get("HF_TOKEN"), "the research repo is private: set HF_TOKEN"
    _snap = snapshot_download(RESEARCH_REPO, allow_patterns=[f"week07_run3b/{CAND}/*"],
                              token=os.environ["HF_TOKEN"])
    _comp = CAND_DIR / "compressed"
    if _comp.exists():
        shutil.rmtree(_comp)
    shutil.copytree(Path(_snap) / "week07_run3b" / CAND, _comp)
    with open(f"logs/{TAG}_decompress.log", "a") as _f:
        _rc = subprocess.run(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path "
                             f"{_comp} --output_path {RESTORED}", shell=True, cwd=SUB,
                             stdout=_f, stderr=subprocess.STDOUT).returncode
    tail(f"logs/{TAG}_decompress.log", 8)
    assert _rc == 0, "decompress failed"
_meta = json.loads((CAND_DIR / "compressed" / "compression_config.json").read_text())
SIZE_FRAC = _meta["size"]["size_frac"]
print(f"{CAND}: size {100 * SIZE_FRAC:.3f}%  recipe "
      f"{Path(_meta['technique']['config']['recipe_path']).name}  calibration "
      f"{_meta['technique']['config']['calibration']}")

# ---------------------------------------------------------------- cell 5: serve
GPU_UTIL = 0.90                 # 0.80 is the known-safe fallback
kill_stale()
SERVER = serve_like_graders(GPY, RESTORED, SERVER_ENV, log=f"logs/{TAG}_vllm.log",
                            gpu_util=GPU_UTIL)
assert SERVER is not None, f"vLLM failed to serve {CAND}; read logs/{TAG}_vllm.log"

# ---------------------------------------------------------------- cell 6: generate
# 123 problems x 2 seeds (42, 43). Resumes: rerun the cell after an interruption.
# The .partial.jsonl next to the output is always current (the log is block-buffered).
OUT = f"results/w07t_{CAND}_dev.json"          # gitignored (w07t_*): traces go to HF
_t0 = time.time()
with open(f"logs/{TAG}_traces.log", "a") as _f:
    GEN_RC = subprocess.run(
        f"{GPY} tools/generate_traces.py --dataset data/pools/dev_eval.jsonl --samples 2 "
        f"--concurrency 96 --label {CAND} --output {OUT}", shell=True,
        stdout=_f, stderr=subprocess.STDOUT).returncode
GEN_MIN = round((time.time() - _t0) / 60, 1)
tail(f"logs/{TAG}_traces.log", 12)
assert GEN_RC == 0 and Path(OUT).exists(), "generation incomplete: rerun this cell to resume"
assert json.load(open(OUT))["summary"]["complete"], "generation incomplete: rerun this cell"

# ---------------------------------------------------------------- cell 7: analysis
# SEND THIS BLOCK BACK.
stop_server(SERVER)
TRACES_REPO = "advay333/23B1225-cs6013-traces"


def fetch_trace(name):
    """A Run 1A trace file: this disk if present, else the public HF repo."""
    from huggingface_hub import hf_hub_download
    f = WORK / "results" / name
    if not f.exists():
        shutil.copy(hf_hub_download(TRACES_REPO, f"week07_run1/{name}", repo_type="dataset"), f)
    return str(f)


_base = " ".join(f"--model base={fetch_trace(f'w07t_base_dev_s{_i}of2.json')}" for _i in range(2))
# Paired by seed: base samples 0 and 1 are the same requests (seeds 42, 43).
sh(f"{GPY} evaluation/analyze_runs.py {_base} --model {CAND}={OUT} --size {CAND}={SIZE_FRAC} "
   f"--ref base --samples 0,1 --out results/w07_run3c_{CAND}", check=True)
# (No --plots: the graders' venv may lack matplotlib. Plots can be made locally
# from the committed records.)
ANALYSIS = json.load(open(f"results/w07_run3c_{CAND}.json"))
for _lab in ("base", CAND):
    _m = ANALYSIS["metrics"][_lab]
    print(f"{_lab:<10} acc {_m['accuracy']:.3f} {_m['ci95']}  parse {_m['parse_rate']:.3f}  "
          f"trunc {_m['truncation_rate']:.3f}  acc|parsed {_m['accuracy_given_parsed']:.3f}  "
          f"mean tok {_m['mean_tokens']:.0f}  median {_m['median_tokens']:.0f}")
    print("           by source:", {_k: round(_v, 3) for _k, _v in _m["accuracy_by_source"].items()})
print(json.dumps(ANALYSIS["paired"][CAND], indent=1))
print(f"generation: {GEN_MIN} min")
# Read: delta_accuracy (+CI, p), loss_termination vs loss_reasoning, and the
# length sign test. Week06 20%: ~85% of the loss was termination, outputs longer.

# ---------------------------------------------------------------- cell 8: upload traces / commit
# The traces are large and gitignored; they go to the public traces repo.
DO_UPLOAD_TRACES = True
if DO_UPLOAD_TRACES and os.environ.get("HF_TOKEN"):
    from huggingface_hub import HfApi

    HfApi(token=os.environ["HF_TOKEN"]).upload_file(
        path_or_fileobj=OUT, path_in_repo=f"week07_run3/{Path(OUT).name}", repo_id=TRACES_REPO,
        repo_type="dataset", commit_message=f"Week07 Run 3C: {CAND} dev traces")
    print("uploaded", f"{TRACES_REPO}/week07_run3/{Path(OUT).name}")
# Commit: results/w07_run3c_<CAND>.{json,md}, logs/w07r3c_*.log.   Not: results/w07t_* (gitignored), artifacts/.
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
