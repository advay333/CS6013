# MoLab runbook - CS6013 Week 07, RUN 3G: the submitted 20% models, restored from HF, on the dev set.
#
# WHY: Run 3C measured the RESEARCH build C1 (train-only calibration). What we
# actually submitted are two different artifacts:
#   W07_S01_20  Track 2: C1's recipe (a20_sweep), calibration C + dev traces
#   W07_S02_20  Track 1: allocated with entropy-coded costs (a20t1_rans, 75%
#               of the decoder at int4 vs 42%), same calibration, rANS-coded
# This run restores each EXACTLY as the graders do - public HF repo, the
# submission folder's own decompress.py after a bare `uv sync` - and generates
# with the graders' requests on the 123 dev problems (AIME/HMMT 2025-26),
# 2 samples (seeds 42, 43), paired with base by problem AND seed, like Run 3C.
# It answers: does Track 1's extra int4 fix any of the termination loss
# (3C: ~75% of C1's -0.077 was termination)?
#
# CAVEAT - NOT HELD OUT. Both submissions calibrated on C + DEV traces
# (decision 10-04: the final build trains on everything). 64 calibration
# sequences were drawn from a pool that is 23% dev traces, i.e. ~15 dev
# problems were seen as calibration text. Their dev accuracy is therefore
# somewhat OPTIMISTIC. The S02-vs-S01 comparison is fair (same calibration);
# a comparison with C1 (3C, held out) leans in the submissions' favour.
#
# Optional: the two Week06 20% submissions (set RUN below) for the comparison
# Week06 never had on hard problems - Week06's calibration did not use dev
# (it did contain AIME 2025: those 30 problems are not held out for it).
#
# Needs: the submissions uploaded (Runs 3D, 3E) and the repo pulled. No token
# (public repos; HF_TOKEN only to upload the traces at the end). GPU, the
# whole card. Time per model: ~5-12 min restore (S02's rANS decode is
# slower), ~70 min generation -> ~2.7 h for the two Week07 models.
#
#   1   helpers
#   2   repo + WHICH MODELS (RUN)
#   3   environments: graders' venv (vLLM); bare uv sync per submission folder
#   4   restore each from HF with its own decompress.py (timed)
#   5   generate each: serve, dev x 2 seeds, stop (resumable)
#   6   paired analysis vs base, and Track 1 vs Track 2   <- SEND BACK
#   7   upload traces to HF (optional); what to commit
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
sh("free -g | head -2; df -h $HOME | tail -1")      # ~25 GB free per model

# ---------------------------------------------------------------- cell 2: repo + models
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
if "HF_TOKEN" in globals():       # optional (cell 7); never in this file
    os.environ["HF_TOKEN"] = HF_TOKEN

# label -> (public HF repo, submission folder whose decompress.py restores it)
MODELS = {
    "W07_S01_20": ("advay333/23B1225-Week07-Compression20-Submission01",
                   "Week07/Compression_20/Submission01"),
    "W07_S02_20": ("advay333/23B1225-Week07-Compression20-Submission02",
                   "Week07/Compression_20/Submission02"),
    "W06_S01_20": ("advay333/23B1225-Week06-Compression20-Submission01",
                   "Week06/Compression_20/Submission01"),
    "W06_S02_20": ("advay333/23B1225-Week06-Compression20-Submission02",
                   "Week06/Compression_20/Submission02"),
    # 40% (the C1 comparison in cell 6 is then just a reference line).
    "W06_S01_40": ("advay333/23B1225-Week06-Compression40-Submission01",
                   "Week06/Compression_40/Submission01"),
    "W06_S02_40": ("advay333/23B1225-Week06-Compression40-Submission02",
                   "Week06/Compression_40/Submission02"),
}
# Run one after another, whole GPU each (~75 min per model). Default: the
# Week06 20% submissions, compared in cell 6 with Run 3C's C1 (this week's
# Track 2 recipe, held out). S02_20 alone is the sharper test (best
# close-thinking signal of all our 20% models); S01_20 adds the one with a
# leaderboard score (2.84). The Week07 submissions ("W07_S01_20",
# "W07_S02_20") can be added once uploaded.
RUN = ["W06_S02_20", "W06_S01_20"]
assert set(RUN) <= set(MODELS), RUN
# Output names carry the weeks in RUN: a later run must never overwrite an
# earlier one's results (the Week07 run once replaced the Week06 tables).
TAG = "-".join(_l.lower() for _l in RUN)
print("models:", RUN)

# ---------------------------------------------------------------- cell 3: environments
import requests  # noqa: E402

UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
sh(f"{sys.executable} -m pip install -q -U uv")
sh(f"{UV_ENV} uv python install 3.12", check=True)
# A BARE `uv sync` in each submission folder - exactly eval.sh step 3.
SPY = {}
for _lab in RUN:
    _sub = WORK / MODELS[_lab][1]
    _lock_tracked = subprocess.run(f"git ls-files --error-unmatch {_sub / 'uv.lock'}",
                                   shell=True, cwd=REPO, capture_output=True).returncode == 0
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=_sub, check=True)
    SPY[_lab] = str(_sub / ".venv" / "bin" / "python")
    # A bare `uv sync` in a folder WITHOUT a lock writes a new uv.lock (the
    # graders' does too, in their clone). It is not part of the submission:
    # remove it so it can never be committed (Week07 dropped uv.lock on purpose).
    if not _lock_tracked and (_sub / "uv.lock").exists():
        (_sub / "uv.lock").unlink()
        print(f"{_lab}: removed the uv.lock this sync generated (none was submitted)")
    # Submitted folders are LOCKED: no tracked file may change (a shipped
    # uv.lock must not be rewritten), and nothing else may appear.
    _dirty = sh(f"git status --porcelain -- {_sub}", cwd=REPO, quiet=True).strip()
    assert not _dirty, f"{_lab}: uv sync changed a submitted folder:\n{_dirty}"

GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}",
           check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
if not CU13:
    # A venv without the CUDA 13 runtime is an incomplete sync (interrupted,
    # or made without --extra cuda129): sync again rather than give up.
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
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


# ---------------------------------------------------------------- cell 4: restore from HF
# The PUBLIC repo, downloaded anonymously (as the graders do), restored with
# that submission's own decompress.py and the graders' invalid model name.
# The repo commit is recorded: these are the artifacts that were scored.
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

RESTORED, INFO = {}, {}
RUNLOG = WORK / "results" / "w07r3g_restore.json"
_prev = json.loads(RUNLOG.read_text()) if RUNLOG.exists() else {}
for _lab in RUN:
    _repo, _subdir = MODELS[_lab]
    _dir = ART / f"w07r3g_{_lab}"
    RESTORED[_lab] = _dir / "restored"
    _sha = HfApi().model_info(_repo, token=False).sha
    if not (RESTORED[_lab] / "config.json").exists() or _prev.get(_lab, {}).get("hf_sha") != _sha:
        shutil.rmtree(_dir, ignore_errors=True)
        snapshot_download(_repo, revision=_sha, local_dir=str(_dir / "compressed"), token=False)
        _t0 = time.time()
        with open(f"logs/w07r3g_{_lab}_decompress.log", "w") as _f:
            _rc = subprocess.run(f"{SPY[_lab]} decompress.py --model_name Qwen-3.5-4B "
                                 f"--checkpoint_path {_dir}/compressed --output_path "
                                 f"{RESTORED[_lab]}", shell=True, cwd=WORK / _subdir,
                                 stdout=_f, stderr=subprocess.STDOUT).returncode
        tail(f"logs/w07r3g_{_lab}_decompress.log", 6)
        assert _rc == 0, f"{_lab}: decompress failed"
        _prev[_lab] = {"decompress_min": round((time.time() - _t0) / 60, 2)}
    _meta = json.loads((_dir / "compressed" / "compression_config.json").read_text())
    _codecs = {}
    for _e in _meta["entries"].values():
        _codecs[_e["codec"]] = _codecs.get(_e["codec"], 0) + 1
    INFO[_lab] = {**_prev.get(_lab, {}), "hf_repo": _repo, "hf_sha": _sha,
                  "size_frac": _meta["size"]["size_frac"],
                  "recipe": Path(_meta["technique"]["config"].get("recipe_path", "")).name,
                  "calibration": _meta["technique"]["config"].get("calibration"),
                  "codecs": _codecs}
    print(f"{_lab}: {json.dumps(INFO[_lab])}")
RUNLOG.write_text(json.dumps({**_prev, **INFO}, indent=1))

# ---------------------------------------------------------------- cell 5: generate
# One model at a time, whole GPU. 123 problems x seeds 42, 43. Resumes: rerun
# the cell after an interruption (finished models are skipped).
GPU_UTIL = 0.90                 # 0.80 is the known-safe fallback
OUT, GEN_MIN = {}, {}
for _lab in RUN:
    OUT[_lab] = f"results/w07t_{_lab}_dev.json"          # gitignored: traces go to HF
    if Path(OUT[_lab]).exists() and json.load(open(OUT[_lab]))["summary"]["complete"]:
        print(f"{_lab}: already complete")
        continue
    kill_stale()
    _server = serve_like_graders(GPY, RESTORED[_lab], SERVER_ENV,
                                 log=f"logs/w07r3g_{_lab}_vllm.log", gpu_util=GPU_UTIL)
    assert _server is not None, f"vLLM failed to serve {_lab}; read logs/w07r3g_{_lab}_vllm.log"
    _t0 = time.time()
    try:
        with open(f"logs/w07r3g_{_lab}_traces.log", "a") as _f:
            _rc = subprocess.run(
                f"{GPY} tools/generate_traces.py --dataset data/pools/dev_eval.jsonl "
                f"--samples 2 --concurrency 96 --label {_lab} --output {OUT[_lab]}",
                shell=True, stdout=_f, stderr=subprocess.STDOUT).returncode
    finally:
        stop_server(_server)
    GEN_MIN[_lab] = round((time.time() - _t0) / 60, 1)
    tail(f"logs/w07r3g_{_lab}_traces.log", 6)
    assert _rc == 0 and json.load(open(OUT[_lab]))["summary"]["complete"], \
        f"{_lab}: generation incomplete - rerun this cell to resume"
print("generation minutes:", GEN_MIN)

# ---------------------------------------------------------------- cell 6: analysis
# SEND THIS BLOCK BACK.
TRACES_REPO = "advay333/23B1225-cs6013-traces"


def fetch(remote_dir, name):
    """A trace file: this disk if present, else the public traces repo (None if absent)."""
    from huggingface_hub import hf_hub_download
    f = WORK / "results" / name
    if not f.exists():
        try:
            shutil.copy(hf_hub_download(TRACES_REPO, f"{remote_dir}/{name}", repo_type="dataset"), f)
        except Exception as exc:  # noqa: BLE001
            print(f"  ({name} not available: {type(exc).__name__})")
            return None
    return str(f)


_args = " ".join(f"--model base={fetch('week07_run1', f'w07t_base_dev_s{_i}of2.json')}"
                 for _i in range(2))
_c1 = fetch("week07_run3", "w07t_C1_alloc_dev.json")       # Run 3C's research build
if _c1:
    _args += f" --model C1_alloc={_c1}"
_args += "".join(f" --model {_lab}={OUT[_lab]} --size {_lab}={INFO[_lab]['size_frac']}"
                 for _lab in RUN)
# Paired by seed: base samples 0 and 1 are the same requests (seeds 42, 43).
sh(f"{GPY} evaluation/analyze_runs.py {_args} --ref base --samples 0,1 "
   f"--out results/w07_run3g_{TAG}_vs_base", check=True)
ANALYSIS = json.load(open(f"results/w07_run3g_{TAG}_vs_base.json"))
if _c1:
    # Every model against C1 directly (paired by problem and seed): is this
    # week's recipe better than what we submitted before, on hard problems?
    sh(f"{GPY} evaluation/analyze_runs.py --model C1_alloc={_c1} "
       + "".join(f" --model {_lab}={OUT[_lab]}" for _lab in RUN)
       + f" --ref C1_alloc --samples 0,1 --out results/w07_run3g_{TAG}_vs_C1", check=True)
    for _lab, _p in json.load(open(f"results/w07_run3g_{TAG}_vs_C1.json"))["paired"].items():
        print(f"{_lab:<11} vs C1: d {_p['delta_accuracy']:+.3f} "
              f"{[round(_x, 3) for _x in _p['delta_ci95']]} p {_p['p_sign_flip']:.3f}  "
              f"better/worse problems {_p['problems_better']}/{_p['problems_worse']}  "
              f"term {_p['loss_termination']:+.3f}  reas {_p['loss_reasoning']:+.3f}  "
              f"longer/shorter {_p['length_longer']}/{_p['length_shorter']}")
if "W07_S01_20" in RUN and "W07_S02_20" in RUN:
    # Track 1 against Track 2 directly: same calibration, same pruning - only
    # the recipe (and lossless entropy coding) differ.
    sh(f"{GPY} evaluation/analyze_runs.py --model W07_S01_20={OUT['W07_S01_20']} "
       f"--model W07_S02_20={OUT['W07_S02_20']} --ref W07_S01_20 --samples 0,1 "
       f"--out results/w07_run3g_t1_vs_t2", check=True)
    print(json.dumps(json.load(open("results/w07_run3g_t1_vs_t2.json"))["paired"]["W07_S02_20"],
                     indent=1))

for _lab, _m in ANALYSIS["metrics"].items():
    print(f"{_lab:<11} acc {_m['accuracy']:.3f} {[round(_x, 3) for _x in _m['ci95']]}  "
          f"parse {_m['parse_rate']:.3f}  trunc {_m['truncation_rate']:.3f}  "
          f"acc|parsed {_m['accuracy_given_parsed']:.3f}  mean tok {_m['mean_tokens']:.0f}")
for _lab, _p in ANALYSIS["paired"].items():
    print(f"{_lab:<11} vs base: d {_p['delta_accuracy']:+.3f} "
          f"{[round(_x, 3) for _x in _p['delta_ci95']]} p {_p['p_sign_flip']:.3f}  "
          f"term {_p['loss_termination']:+.3f}  reas {_p['loss_reasoning']:+.3f}  "
          f"longer/shorter {_p['length_longer']}/{_p['length_shorter']}")
print("restore:", {_l: {_k: INFO[_l].get(_k) for _k in ("size_frac", "decompress_min", "hf_sha")}
                   for _l in RUN})
print("generation minutes:", GEN_MIN)
print("REMINDERS: C1 (3C) is held out. W07 submissions calibrated on C + dev traces - "
      "their dev numbers are optimistic; S02 vs S01 is like for like. W06 calibrated on "
      "AIME 2025 traces: its 30 AIME 2025 dev problems are not held out for it.")

# ---------------------------------------------------------------- cell 7: upload traces / commit
DO_UPLOAD_TRACES = True
if DO_UPLOAD_TRACES and os.environ.get("HF_TOKEN"):
    _api = HfApi(token=os.environ["HF_TOKEN"])
    for _lab in RUN:
        _api.upload_file(path_or_fileobj=OUT[_lab], path_in_repo=f"week07_run3/{Path(OUT[_lab]).name}",
                         repo_id=TRACES_REPO, repo_type="dataset",
                         commit_message=f"Week07 Run 3G: {_lab} dev traces")
        print("uploaded", f"{TRACES_REPO}/week07_run3/{Path(OUT[_lab]).name}")
# Commit: results/w07_run3g_*.{json,md}, results/w07r3g_restore.json, logs/w07r3g_*.log
# Not: results/w07t_* (gitignored), artifacts/.
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
