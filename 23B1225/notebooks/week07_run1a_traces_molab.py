# MoLab runbook - CS6013 Week 07, RUN 1A: base-model traces on the Week07 pools.
#
# WHY (WEEK07_PLAN.md, MoLab Run 1): everything downstream needs the base
# model's own completions on the new problem pools -
#   * dev_eval, 8 samples per problem: base's reference accuracy / length on the
#     held-out AIME/HMMT 2025-26 set, the paired baseline for every later eval,
#     and the token streams the proxy (notebook 1B) scores models on;
#   * train tiers 1-3, 1 sample per problem: the calibration / distillation
#     data (correct, completed traces are selected later by make_calibration).
# Same requests as the graders (tools/generate_traces.py: their prompt, their
# sampling, seed 42 + k), served with their vLLM launch line.
#
# Run this notebook FIRST, then notebook 1B (it needs this notebook's dev
# traces). Each has the whole GPU: this one stops its vLLM server in cell 10.
#
#   1   helpers
#   2   repo (pull; checks the Week07 tools are pushed) + the HF traces repo
#   3   graders' venv + vLLM helpers
#   4   serve the base model (whole GPU)
#   5   generation helper (timing, throughput, run log, upload to HF)
#   6   dev_eval, 8 samples                 ~1000 generations   <- 1B needs this
#   7   train tier 1                        ~1200
#   8   train tier 2                        ~2900
#   9   train tier 3 (optional: DO_TIER3)   ~2000
#   10  stop the server + summary + upload check   <- SEND BACK
#   11  what to commit (summaries and logs only)
#
# Time: unknown until cell 6 measures throughput - that number is itself a
# Run 1 result. Rough guess 3-5 h for everything. Every cell RESUMES: rerunning
# skips finished generations (the .partial.jsonl files), so a dropped session
# loses nothing. Cells 7-9 can be stopped and resumed any time.
#
# WHERE THE TRACES GO: the Hugging Face DATASET repo
# advay333/23B1225-cs6013-traces (PRIVATE for now; made public later, when
# compress.py starts downloading its calibration set from it). Each shard is
# uploaded the moment it completes. GitHub gets only summaries and logs - the
# raw traces (~300 MB) would otherwise sit in the git history forever.
# Needs HF_TOKEN with WRITE access, defined in a scratch cell, never in a file.
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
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
    lines = open(log, errors="replace").read().splitlines()
    for l in lines[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
sh("git log -1 --oneline", cwd=REPO)

for _f in ("data/pools/dev_eval.jsonl", "data/pools/train.jsonl", "data/pools/manifest.json"):
    assert (WORK / _f).exists(), f"{_f} missing - push the Week07 Phase 1-3 commit first"
assert "def select_problems" in (WORK / "tools/generate_traces.py").read_text(), \
    "tools/generate_traces.py has no --tiers/--shard - push the Week07 Phase 1-3 commit"
POOLS = json.loads((WORK / "data/pools/manifest.json").read_text())["counts"]
print("pools:", POOLS)          # expect dev_eval 123, train 6171 (tiers 1231 / 2940 / 2000)

# The traces repo. Private until compress.py needs it public.
from huggingface_hub import HfApi

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRACES_DIR = "week07_run1"        # folder inside the dataset repo
HF = HfApi(token=os.environ["HF_TOKEN"])
HF.create_repo(TRACES_REPO, repo_type="dataset", private=True, exist_ok=True)
print("traces repo:", TRACES_REPO, "| private:", HF.repo_info(TRACES_REPO, repo_type="dataset").private)

# ---------------------------------------------------------------- cell 3: graders' venv + vLLM helpers
# The graders' venv has vLLM built for CUDA 13 while their torch is cu129;
# libcudart.so.13 lives inside the venv but not on the loader path, so the
# server process needs LD_LIBRARY_PATH pointed at it (CLAUDE_CONTEXT section 7).
import requests

UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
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
print("graders' python:", GPY, "| CUDA 13 runtime:", CU13)
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"


def kill_stale():
    """Stale engines hold VRAM and the next server then fails to allocate."""
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(python, model, extra_env, port=8000, log="logs/w07r1_vllm_base.log",
                       gpu_util=0.90, max_num_seqs=256, wait_s=1800):
    """The graders' eval.sh launch line; only the memory knobs differ.
    --gpu-memory-utilization is a fraction of TOTAL VRAM. Week06 used 0.80
    (known safe); this run has the card to itself, so 0.90 and 256 sequences
    for throughput. If the server fails to start, rerun cell 4 with
    GPU_UTIL = 0.80."""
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


# ---------------------------------------------------------------- cell 4: serve the base model
# The uncompressed base from the hub (vLLM downloads it on first use).
GPU_UTIL = 0.90
kill_stale()
SERVER = serve_like_graders(GPY, "Qwen/Qwen3.5-4B", SERVER_ENV, gpu_util=GPU_UTIL)
assert SERVER is not None, "vLLM failed to serve the base model; read logs/w07r1_vllm_base.log"
gpu_free()

# ---------------------------------------------------------------- cell 5: generation helper
CONCURRENCY = 256          # = the server's --max-num-seqs
RUNLOG = WORK / "results" / "w07r1_trace_runs.json"


def push_trace(path):
    """Upload one finished trace file to the HF dataset repo and confirm the
    remote copy has the local size. Returns True when it is safely there."""
    path = Path(path)
    remote = f"{TRACES_DIR}/{path.name}"
    HF.upload_file(path_or_fileobj=str(path), path_in_repo=remote, repo_id=TRACES_REPO,
                   repo_type="dataset", commit_message=f"Week07 Run 1: {path.name}")
    info = HF.get_paths_info(TRACES_REPO, [remote], repo_type="dataset")
    ok = bool(info) and info[0].size == path.stat().st_size
    print(f"  {'uploaded' if ok else 'UPLOAD SIZE MISMATCH'}: {TRACES_REPO}/{remote} "
          f"({path.stat().st_size / 2 ** 20:.1f} MB)")
    return ok


def gen(tag, dataset, samples, tiers=None, shard=None):
    """One generate_traces.py run -> results/w07t_<tag>.json, with its wall
    time and throughput appended to results/w07r1_trace_runs.json. Resumes.
    A COMPLETE shard is uploaded to the HF traces repo straight away."""
    out = f"results/w07t_{tag}.json"
    log = f"logs/w07r1_traces_{tag}.log"
    cmd = (f"{GPY} tools/generate_traces.py --dataset {dataset} --samples {samples} "
           f"--concurrency {CONCURRENCY} --label base --output {out}")
    if tiers:
        cmd += f" --tiers {tiers}"
    if shard:
        cmd += f" --shard {shard}"
    print(f"$ {cmd}\n  (log: {log})")
    t0 = time.time()
    with open(log, "a") as f:
        rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
    secs = time.time() - t0
    tail(log, 12)
    if rc != 0 or not Path(out).exists():
        print(f"!! {tag}: exit {rc} - rerun this cell to resume")
        return None
    d = json.load(open(out))
    s = d["summary"]
    new_tok = sum(r["completion_tokens"] for r in d["records"])
    entry = {"tag": tag, "dataset": dataset, "tiers": tiers, "shard": shard, "samples": samples,
             "records": s["n"], "complete": s["complete"], "accuracy": s["accuracy"],
             "parse_rate": s["parse_rate"], "truncation_rate": s["truncation_rate"],
             "mean_tokens": s["mean_completion_tokens"], "wall_s": round(secs),
             "tokens_per_s_upper": round(new_tok / max(secs, 1)),
             "file_mb": round(Path(out).stat().st_size / 2 ** 20, 1)}
    entry["uploaded"] = push_trace(out) if s["complete"] else False
    if not s["complete"]:
        print(f"!! {tag}: incomplete ({s['n']} records) - not uploaded; rerun this cell to resume")
    runs = json.loads(RUNLOG.read_text()) if RUNLOG.exists() else []
    runs.append(entry)
    RUNLOG.write_text(json.dumps(runs, indent=1))
    print(json.dumps(entry))
    return entry


# ---------------------------------------------------------------- cell 6: dev_eval, 8 samples
# 123 problems x 8 seeds (42..49); sample 0 is exactly the graders' request.
# Two problem shards so each file stays ~30 MB. Notebook 1B needs BOTH.
# The first shard's tokens_per_s_upper is the throughput figure for planning.
DEV = {}
for _i in range(2):
    DEV[_i] = gen(f"base_dev_s{_i}of2", "data/pools/dev_eval.jsonl", 8, shard=f"{_i}/2")

# ---------------------------------------------------------------- cell 7: train tier 1
# Historic AIME, AMC, 2024-25 competitions: the most hidden-set-like training data.
T1 = {}
for _i in range(2):
    T1[_i] = gen(f"base_train_t1_s{_i}of2", "data/pools/train.jsonl", 1, tiers="1",
                 shard=f"{_i}/2")

# ---------------------------------------------------------------- cell 8: train tier 2
# OlympiadBench + Omni-MATH >= 5. Four shards (~2900 generations).
T2 = {}
for _i in range(4):
    T2[_i] = gen(f"base_train_t2_s{_i}of4", "data/pools/train.jsonl", 1, tiers="2",
                 shard=f"{_i}/4")

# ---------------------------------------------------------------- cell 9: train tier 3 (optional)
# DAPO sample. Lowest priority: skip if time is short (set False), the others
# already give far more calibration data than Week06 used.
DO_TIER3 = True
T3 = {}
if DO_TIER3:
    for _i in range(2):
        T3[_i] = gen(f"base_train_t3_s{_i}of2", "data/pools/train.jsonl", 1, tiers="3",
                     shard=f"{_i}/2")

# ---------------------------------------------------------------- cell 10: stop + summary
# SEND THIS BLOCK BACK.
stop_server(SERVER)
gpu_free()

print(f"{'tag':<26}{'recs':>6}{'done':>6}{'acc':>7}{'parse':>7}{'trunc':>7}{'tok':>7}"
      f"{'wall':>7}{'tok/s':>7}{'MB':>6}")
_seen = {}
for _e in json.loads(RUNLOG.read_text()):
    _seen[_e["tag"]] = _e                      # last run of each tag wins
for _e in _seen.values():
    print(f"{_e['tag']:<26}{_e['records']:>6}{str(_e['complete'])[0]:>6}{_e['accuracy']:>7.3f}"
          f"{_e['parse_rate']:>7.3f}{_e['truncation_rate']:>7.3f}{_e['mean_tokens']:>7.0f}"
          f"{_e['wall_s'] // 60:>6}m{_e['tokens_per_s_upper']:>7}{_e['file_mb']:>6}")

# Base on the held-out dev set, per source, from the records (8 samples each).
_dev_files = " ".join(f"--model base=results/w07t_base_dev_s{_i}of2.json" for _i in range(2))
sh(f"{GPY} evaluation/analyze_runs.py {_dev_files} --out results/w07_base_dev_analysis")
for _src, _acc in json.load(open("results/w07_base_dev_analysis.json"))["metrics"]["base"][
        "accuracy_by_source"].items():
    print(f"  dev {_src:<16} base accuracy {_acc:.3f}")

# Calibration yield: how many traces each tier would contribute under the
# Week06 filters (correct, completed, closed thinking, boxed, no loop).
sys.path.insert(0, str(WORK / "tools"))
from make_calibration import select as _select  # noqa: E402

for _tier in ("t1", "t2", "t3"):
    _files = sorted(Path("results").glob(f"w07t_base_train_{_tier}_s*.json"))
    if not _files:
        continue
    _recs = [_r for _f in _files for _r in json.load(open(_f))["records"]]
    _kept, _counts = _select(_recs, wait_quantile=1.0, max_repetition=0.05)
    _tok = sum(_r.get("completion_tokens", 0) for _r in _kept)
    print(f"  calibration yield {_tier}: {_counts.get('kept', 0)} of {len(_recs)} traces "
          f"({_tok / 1e6:.1f}M completion tokens)  {_counts}")

# Upload check: every COMPLETE local shard must be on the hub with its local
# size; anything missing (a failed upload) is pushed again here.
try:
    _remote = {_p.path: getattr(_p, "size", None) for _p in
               HF.list_repo_tree(TRACES_REPO, path_in_repo=TRACES_DIR, repo_type="dataset")}
except Exception as _e:            # folder not there yet: nothing was uploaded
    print("  nothing on the hub yet:", type(_e).__name__)
    _remote = {}
UPLOAD_OK = True
for _f in sorted(Path("results").glob("w07t_base_*.json")):
    if not json.load(open(_f))["summary"]["complete"]:
        print(f"  NOT COMPLETE, not uploaded: {_f.name}")
        UPLOAD_OK = False
        continue
    if _remote.get(f"{TRACES_DIR}/{_f.name}") != _f.stat().st_size:
        UPLOAD_OK = push_trace(_f) and UPLOAD_OK
print(f"\ntraces on the hub: {len(list(Path('results').glob('w07t_base_*.json')))} local files "
      f"checked -> {'ALL UPLOADED' if UPLOAD_OK else 'SOMETHING MISSING - read above'}")

# ---------------------------------------------------------------- cell 11: what to commit
# You commit and push - summaries and logs ONLY. Commit:
#   23B1225/results/w07r1_trace_runs.json         wall times, throughput, upload flags
#   23B1225/results/w07_base_dev_analysis.{json,md}
#   23B1225/logs/w07r1_*.log
# Do NOT commit (all gitignored as results/w07t_*):
#   results/w07t_base_*.json, *.partial.jsonl     the traces live on the HF dataset
#                                                 repo advay333/23B1225-cs6013-traces
#   artifacts/                                    (never `git add -A`)
# Keep the local trace files on this disk too: notebook 1B reads them from here
# (and downloads them from the hub only if they are gone).
sh("ls -la --block-size=M results/w07t_base_*.json | awk '{print $5, $9}'")
sh("git check-ignore -q results/w07t_base_dev_s0of2.json && echo 'traces are gitignored: OK' "
   "|| echo '!! traces are NOT gitignored - do not commit them'", cwd=WORK)
sh("git status --porcelain -- results logs | head -40", cwd=WORK)
