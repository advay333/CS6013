# MoLab runbook - CS6013 final phase, P0.2: the base model on the HMMT pool, 8 seeds.
#
# WHY (FINAL_PLAN.md P0.2 + E1): every later decision is a comparison against the
# base model on HMMT, and we do not yet know (a) base accuracy on the new pool,
# (b) how noisy one graders'-style run is (the leaderboard is ONE seed-42 run on 50
# problems; this measures that run's spread directly, 8 times), (c) how much
# accuracy truncation costs and how many short correct solutions exist to train on.
#
# Pool: data/pools/final/hmmt_eval.jsonl - HMMT Feb 2023/24/25/26 + Nov 2025, 153
# problems; flags `holdout` (35, kept out of SFT during method selection) and
# `in_mid50` (the graders' 50 midterm problems).
# Requests: exactly the graders' (tools/generate_traces.py: their prompt, sampling,
# presence_penalty 1.5, 32K tokens, seed 42 + k), served with their vLLM line.
#
# REUSE: Week07 Run 1A already generated base traces with the identical request on
# 123 of these problems (Feb 2025/2026 x 8 seeds, Feb 2024 / Nov 2025 x seed 42).
# Cell 4 copies them into the partial file, so only the missing 660 generations run
# (Feb 2023 x 8, Feb 2024 / Nov 2025 seeds 43-49). Same model, same request, same
# seeds -> the records are interchangeable.
#
#   1   helpers
#   2   repo + HF traces repo
#   3   graders' venv + vLLM helpers
#   4   seed the partial file with the reusable Week07 records
#   5   serve the base model
#   6   generate the rest (resumes)                        ~660 generations, ~3 h
#   7   stop the server; report; upload             <- SEND BACK the printed report
#   8   what to commit
#
# Every cell resumes: rerunning cell 6 skips finished generations.
# Needs HF_TOKEN (write) in a scratch cell, never in this file.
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
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo + traces repo
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results"):
    os.makedirs(_d, exist_ok=True)
sh("git log -1 --oneline", cwd=REPO)

POOL = "data/pools/final/hmmt_eval.jsonl"
for _f in (POOL, "data/pools/final/manifest.json", "tools/hmmt_report.py"):
    assert (WORK / _f).exists(), f"{_f} missing - push the P0.1 commit first"
print("pool:", json.loads((WORK / "data/pools/final/manifest.json").read_text(encoding="utf-8"))["counts"])
# expect hmmt_eval 153, holdout 35, mid50 50

from huggingface_hub import HfApi, hf_hub_download

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRACES_DIR = "final_p02"
HF = HfApi(token=os.environ["HF_TOKEN"])

# ---------------------------------------------------------------- cell 3: graders' venv + vLLM helpers
import requests

UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not GRADER_REPO.exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)


def _cu13():
    return sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})


if not (GRADER_REPO / ".venv" / "bin" / "python").exists() or not _cu13():
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = _cu13()
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
print("graders' python:", GPY, "| CUDA 13 runtime:", CU13)


def kill_stale():
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(model, port=8000, log="logs/fin_p02_vllm_base.log", gpu_util=0.90,
                       max_num_seqs=96, wait_s=1800):
    """The graders' launch line; only the memory knobs differ. 96 sequences: Week07
    Run 1A measured a steady ~1.9k tok/s at 96 vs KV-cache thrashing at 256."""
    cmd = [GPY, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
           "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
           "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
    env["PATH"] = str(Path(GPY).parent) + os.pathsep + env.get("PATH", "")
    env.update(SERVER_ENV)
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


# ---------------------------------------------------------------- cell 4: seed the partial file
# Week07 Run 1A records with the identical request, for problems in this pool.
# Only records whose problem text equals the pool's are reused (the pool pins
# MathArena hmmt_feb_2026 at the revision Run 1A used; this is the check).
OUT = "results/fint_base_hmmt.json"
PARTIAL = Path(OUT).with_suffix(".partial.jsonl")
SAMPLES = 8
_pool = {r["qid"]: r for r in map(json.loads, Path(POOL).read_text(encoding="utf-8").splitlines()) if r}
_old_pools = {}
for _f in ("data/pools/dev_eval.jsonl", "data/pools/train.jsonl"):
    for _r in map(json.loads, Path(_f).read_text(encoding="utf-8").splitlines()):
        _old_pools[_r["qid"]] = _r
_have = set()
if PARTIAL.exists():
    _have = {(json.loads(_l)["qid"], json.loads(_l)["sample"]) for _l in PARTIAL.read_text(encoding="utf-8").splitlines()
             if _l.strip()}
REUSED = 0
for _name in ("w07t_base_dev_s0of2.json", "w07t_base_dev_s1of2.json",
              "w07t_base_train_t1_s0of2.json", "w07t_base_train_t1_s1of2.json"):
    _p = Path("results") / _name
    if not _p.exists():
        _p = Path(hf_hub_download(TRACES_REPO, f"week07_run1/{_name}", repo_type="dataset"))
    _d = json.loads(_p.read_text(encoding="utf-8"))
    assert _d["summary"]["sampling"]["presence_penalty"] == 1.5 and _d["summary"]["max_new_tokens"] == 32000
    with open(PARTIAL, "a", encoding="utf-8", newline="\n") as _fh:
        for _r in _d["records"]:
            _q = _r["qid"]
            if (_q not in _pool or _r["sample"] >= SAMPLES or (_q, _r["sample"]) in _have
                    or _old_pools.get(_q, {}).get("problem") != _pool[_q]["problem"]):
                continue
            _r["meta"] = {"source": _pool[_q]["source"], "tier": None,
                          "holdout": _pool[_q]["holdout"], "in_mid50": _pool[_q]["in_mid50"],
                          "reused_from": f"week07_run1/{_name}"}
            _fh.write(json.dumps(_r, ensure_ascii=False) + "\n")
            _have.add((_q, _r["sample"]))
            REUSED += 1
print(f"reused {REUSED} new records this run; partial file now holds {len(_have)} "
      f"of {len(_pool) * SAMPLES}")     # expect 564 of 1224 on the first run

# ---------------------------------------------------------------- cell 5: serve the base model
kill_stale()
SERVER = serve_like_graders("Qwen/Qwen3.5-4B")
assert SERVER is not None, "vLLM failed; read logs/fin_p02_vllm_base.log (retry with gpu_util=0.80)"
gpu_free()

# ---------------------------------------------------------------- cell 6: generate the rest
_log = "logs/fin_p02_traces_base.log"
_cmd = (f"{GPY} tools/generate_traces.py --dataset {POOL} --samples {SAMPLES} "
        f"--concurrency 96 --label base --output {OUT}")
print(f"$ {_cmd}\n  (log: {_log})")
_t0 = time.time()
with open(_log, "a") as _f:
    GEN_RC = subprocess.run(_cmd, shell=True, stdout=_f, stderr=subprocess.STDOUT).returncode
GEN_MIN = round((time.time() - _t0) / 60, 1)
tail(_log, 15)
print(f"exit {GEN_RC}, {GEN_MIN} min" + ("" if GEN_RC == 0 else "  -> rerun this cell to resume"))

# ---------------------------------------------------------------- cell 7: stop; report; upload
# SEND THE PRINTED REPORT BACK.
stop_server(SERVER)
_d = json.loads(Path(OUT).read_text(encoding="utf-8"))
assert _d["summary"]["complete"], "incomplete - rerun cells 5 and 6"
sh(f"{sys.executable} tools/hmmt_report.py --traces {OUT} --out results/fin_p02_base_hmmt "
   f"--title 'P0.2 base model on the HMMT pool (8 seeds)'")
HF.upload_file(path_or_fileobj=OUT, path_in_repo=f"{TRACES_DIR}/{Path(OUT).name}",
               repo_id=TRACES_REPO, repo_type="dataset", commit_message="final P0.2 base HMMT x8")
_info = HF.get_paths_info(TRACES_REPO, [f"{TRACES_DIR}/{Path(OUT).name}"], repo_type="dataset")
print("uploaded:", bool(_info) and _info[0].size == Path(OUT).stat().st_size)
Path("results/fin_p02_run.json").write_text(json.dumps(
    {"reused_records": REUSED, "generation_minutes": GEN_MIN, "records": _d["summary"]["n"],
     "summary": {k: v for k, v in _d["summary"].items() if k != "records"}}, indent=1))

# ---------------------------------------------------------------- cell 8: what to commit
# git add 23B1225/results/fin_p02_base_hmmt.json 23B1225/results/fin_p02_base_hmmt.md \
#         23B1225/results/fin_p02_run.json 23B1225/logs/fin_p02_*.log
# NOT results/fint_* (gitignored; on HF under final_p02/).
sh("git status --short", cwd=REPO)
