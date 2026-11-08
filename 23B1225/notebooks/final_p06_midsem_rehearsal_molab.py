# MoLab runbook - CS6013 final phase, P0.6: rehearse the graders' MIDTERM evaluation.
#
# WHY (FINAL_PLAN.md P0.6): the final submission will be graded by the midterm
# pipeline (github.com/lavinianongbri/cs6013 @ 0a7f184, MIDTERM.md section 3), not
# by the 31e1a8d eval.sh we rehearsed with in Weeks 05-08. Before we build anything
# new we need a harness that (a) reproduces the midterm score of a known submission
# and (b) catches the failure modes that pipeline adds.
#
# The revealed repo cannot run as-is here: it needs conda envs and Slurm, and its
# math run_eval.py is not included (the repo's evaluation/ is a GPQA sample). What
# we know (MIDTERM.md section 3.2): its config, size script and vision zeroing are
# byte-identical to 31e1a8d, and its phase 2 calls run_eval.py with the same
# arguments 31e1a8d's eval.sh passes. So this notebook:
#   cell 4  applies the MIDTERM naming rules (WeekNN | Midsem) to our paths;
#   cell 5  reproduces the two risks the new pipeline adds - a bare `uv sync`
#           whose torch must be a CUDA 12 build, and decompression with NO
#           network (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / UV_OFFLINE, plus a
#           network namespace when the kernel allows it);
#   cell 6  runs the 31e1a8d eval.sh end to end on the midterm dataset
#           (tests/fixtures/grader_midsem/datasets/hmmt_feb_50, LIMIT=50), with the
#           midterm's vLLM knobs (gpu-memory-utilization 0.35, max-num-seqs 128,
#           30 requests in flight): ONE seed-42 run = what the leaderboard did;
#   cell 7  (optional) 8 seeds of the same model on the 50 problems with our
#           generate_traces.py, so we know whether the official number was luck.
#
# Default target: Week08/Compression_20/Submission02 (the Track 1 20% that scored
# 38 at the midterm). Expect cell 6 near 38: one run on 50 problems has an SD of
# ~4 points (2 problems), so anything in ~30-46 means the harness reproduces it.
#
#   1 helpers   2 repo   3 graders' venv   4 naming   5 venv + offline decompress
#   6 eval.sh on hmmt_feb_50 (~40-60 min)   7 optional 8 seeds (~2 h)   8 summary
#
# Needs in a scratch cell (never in this file): GITHUB_USERNAME, GITHUB_TOKEN
# (eval.sh clones with them); HF_TOKEN optional (checkpoints are public).
# GPU: the whole card. marimo: pure Python; each top-level name in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import csv
import json
import os
import re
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


def run_logged(cmd, log, cwd=None, env=None):
    print(f"$ {cmd}\n  (log: {log})")
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    print(f"(exit {p.returncode}, {mins:.1f} min)")
    return {"rc": p.returncode, "minutes": round(mins, 2)}


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def kill_vllm():
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)
    time.sleep(5)


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")

# ---------------------------------------------------------------- cell 2: repo + target
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git fetch -q origin && git checkout -q main && git pull -q", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}", check=True)
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)

ROLL, GH_USER, HF_USER, BRANCH = "23B1225", "advay333", "advay333", "main"
# The submission to rehearse. Week08 S02 20% = the midterm's Track 1 20% (score 38).
LABEL, TARGET, SUB, TRACK2 = "Week08", "20", "Submission02", False
OFFICIAL_SCORE = 38
TAG = f"p06_{LABEL.lower()}_{TARGET}_{SUB.lower()}"
GH_PATH = f"{ROLL}/{LABEL}/Compression_{TARGET}/{SUB}"
HF_REPO = f"{HF_USER}/{ROLL}-{LABEL}-Compression{TARGET}-{SUB}"
MID50 = WORK / "tests/fixtures/grader_midsem/datasets/hmmt_feb_50"
assert (MID50 / "dataset_dict.json").exists(), "push the P0.1 commit (vendored midterm set) first"
RESULT = {"target": GH_PATH, "hf_repo": HF_REPO, "official_score": OFFICIAL_SCORE}

# ---------------------------------------------------------------- cell 3: the graders' venv (31e1a8d)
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
assert CU13, "libcudart.so.13 not found in the graders' venv"

# ---------------------------------------------------------------- cell 4: the midterm naming rules
# The two regexes and the week rule from phase1_fetch.sh @ 0a7f184 (lines 83-99).
_GH_RE = re.compile(r"^([^/]+)/([^/]+)/(Compression_[^/]+)/(Submission\d{2})/?$")
_HF_RE = re.compile(r"^(.+)-([^-]+)-Compression-?(\d+)-(Submission\d{2})$")


def _week_ok(s):
    return bool(re.fullmatch(r"Week0[1-8]", s)) or s in ("Midsem", "midsem")


_g, _h = _GH_RE.match(GH_PATH), _HF_RE.match(HF_REPO.split("/", 1)[1])
NAMING_OK = bool(_g and _h and _week_ok(_g.group(2)) and _g.group(2).lower() == _h.group(2).lower()
                 and _g.group(4) == _h.group(4) and _g.group(3) == f"Compression_{_h.group(3)}")
RESULT["naming_ok"] = NAMING_OK
print(f"naming ({GH_PATH} | {HF_REPO}):", "ok" if NAMING_OK else "FAILED")
# A future `Final/` folder FAILS this rule until the official label is announced.

# ---------------------------------------------------------------- cell 5: bare uv sync + offline decompress
# Phase 1 does `cd <submission> && uv sync` then swaps CUDA 13 torch/vLLM for cu129
# (their driver supports <= 12.9). Ours pins cu129 so no swap should be needed.
# Phase 2 decompresses with no internet: offline flags, and - if the kernel lets an
# unprivileged user create one - an empty network namespace, so a hidden download
# would FAIL here instead of silently succeeding.
from huggingface_hub import HfApi, snapshot_download

_root = WORK / "artifacts" / TAG
shutil.rmtree(_root, ignore_errors=True)
_root.mkdir(parents=True)
sh(f"git archive origin/{BRANCH} {GH_PATH} | tar -x -C {_root}", cwd=REPO, check=True)
SUB_DIR = _root / GH_PATH
_sha = HfApi().model_info(HF_REPO).sha
CKPT = Path(snapshot_download(HF_REPO, revision=_sha, local_dir=str(_root / "compressed")))
RESTORED = _root / "restored"
_r = run_logged(f"{UV_ENV} bash -lc 'cd \"{SUB_DIR}\" && uv sync'", f"logs/{TAG}_uv_sync.log")
SPY = SUB_DIR / ".venv" / "bin" / "python"
_cuda = sh(f"{SPY} -c \"import torch; print(torch.version.cuda)\"", quiet=True).strip().splitlines()[-1]
RESULT.update(uv_sync_rc=_r["rc"], torch_cuda=_cuda, cuda12=_cuda.startswith("12"))
print("submission torch CUDA build:", _cuda, "(must be 12.x)")

# Probe with the SAME interpreter: on MoLab `unshare -rn true` works but the venv
# python (a symlink into ~/.local/share/uv/python) is "Permission denied" inside the
# user namespace. The graders' eval.sh uses no namespace, so falling back to the
# offline env vars alone is still a faithful rehearsal.
_NETNS = "unshare -rn " if subprocess.run(f"unshare -rn {SPY} -c pass", shell=True,
                                          capture_output=True).returncode == 0 else ""
print("network namespace for decompress:", "YES (no network at all)" if _NETNS else
      "not available - offline env vars only")
_off = "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1"
_r = run_logged(f"env -u PYTHONHOME {_off} {_NETNS}{SPY} decompress.py --model_name Qwen-3.5-4B "
                f"--checkpoint_path {CKPT} --output_path {RESTORED}", f"logs/{TAG}_offline_decompress.log",
                cwd=SUB_DIR)
tail(f"logs/{TAG}_offline_decompress.log", 8)
RESULT.update(offline_decompress_rc=_r["rc"], offline_decompress_min=_r["minutes"],
              network_namespace=bool(_NETNS), hf_sha=_sha)
assert _r["rc"] == 0, "decompress failed OFFLINE - the midterm pipeline would fail at step 4"

# ---------------------------------------------------------------- cell 6: eval.sh on the midterm dataset
# 31e1a8d eval.sh end to end (clone, download, measure, zero vision, bare uv sync,
# decompress, vLLM, run_eval) with DATASET = the graders' hmmt_feb_50, LIMIT 50 (in
# 31e1a8d LIMIT=0 would select zero problems), and the midterm's vLLM knobs.
_env = {_k: _v for _k, _v in os.environ.items()
        if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH")}
for _k in ("GITHUB_USERNAME", "GITHUB_TOKEN"):
    if _k in globals():
        _env[_k] = globals()[_k]
assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
    "set GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell first"
_env.update(WEEK=re.sub(r"\D", "", LABEL) or "8", DATASET=str(MID50), LIMIT="50", MAX_CONCURRENCY="30",
            VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_GPU_MEMORY_UTILIZATION="0.35",
            VLLM_MAX_NUM_SEQS="128", SLACK_WEBHOOK_URL="",
            LD_LIBRARY_PATH=os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")]))
kill_vllm()
_work = GRADER_REPO / f"eval_workdir_{TAG}"
shutil.rmtree(_work, ignore_errors=True)
_csv, _res = GRADER_REPO / f"{TAG}.csv", GRADER_REPO / f"{TAG}.results.csv"
_res.unlink(missing_ok=True)
_csv.write_text(
    "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,"
    "HuggingFace URL,Are you submitting this model for Track 2? ,"
    "You must sign the honor code pledge for every submission. \n"
    f"1/1/2026 0:00:00,x@iitb.ac.in,rehearsal,{ROLL},{TARGET}%,"
    f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{GH_PATH},https://huggingface.co/{HF_REPO},"
    f"{'Yes' if TRACK2 else 'No'},yes\n", encoding="utf-8")
_log = f"logs/{TAG}_evalsh.log"
_r = run_logged(f"bash eval.sh {_csv.name} {_res.name} --week {_env['WEEK']} --interact", _log,
                cwd=GRADER_REPO, env={**_env, "WORK_ROOT": str(_work)})
tail(_log, 30)
_rows = list(csv.DictReader(open(_res, encoding="utf-8"))) if _res.exists() else []
_row = _rows[-1] if _rows else {"status": "NO RESULT ROW"}
_lines = open(_log, errors="replace").read().splitlines()
try:
    SCORE = round(100 * float(_row.get("accuracy")), 1)
except (TypeError, ValueError):
    SCORE = None
RESULT.update(evalsh_status=_row.get("status"), evalsh_error=_row.get("error"),
              evalsh_size_frac=_row.get("size_frac"), evalsh_minutes=_r["minutes"],
              evalsh_score_seed42=SCORE,
              examples_loaded=next((l for l in _lines if "Dataset size" in l or "Loaded" in l), None))
kill_vllm()
print(f"\nrehearsal score (seed 42, 50 problems) = {SCORE}   official midterm = {OFFICIAL_SCORE}")

# ---------------------------------------------------------------- cell 7: optional - 8 seeds on the 50
# Serve the model restored in cell 5 and run our generate_traces (graders' request,
# seeds 42..49) on the graders' exact wording (data/pools/final/hmmt_mid50.jsonl).
# hmmt_report.py then gives the score per seed: was the official 38 luck?
DO_SEEDS = True
SEEDS_OUT = f"results/fint_{TAG}_mid50.json"
if DO_SEEDS:
    import requests

    kill_vllm()
    _cmd = [GPY, "-m", "vllm.entrypoints.openai.api_server", "--model", str(RESTORED),
            "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1", "--dtype", "bfloat16",
            "--max-model-len", "33000", "--language-model-only", "--port", "8000",
            "--gpu-memory-utilization", "0.90", "--max-num-seqs", "96"]
    _senv = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0",
                 LD_LIBRARY_PATH=os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")]))
    _senv["PATH"] = str(Path(GPY).parent) + os.pathsep + _senv.get("PATH", "")
    _srv = subprocess.Popen(_cmd, stdout=open(f"logs/{TAG}_vllm_seeds.log", "w"),
                            stderr=subprocess.STDOUT, env=_senv)
    for _i in range(180):
        try:
            if requests.get("http://localhost:8000/health", timeout=2).status_code == 200:
                break
        except Exception:
            pass
        assert _srv.poll() is None, f"vLLM died; read logs/{TAG}_vllm_seeds.log"
        time.sleep(10)
    run_logged(f"{GPY} tools/generate_traces.py --dataset data/pools/final/hmmt_mid50.jsonl "
               f"--samples 8 --concurrency 96 --label {TAG} --output {SEEDS_OUT}",
               f"logs/{TAG}_seeds.log")
    _srv.terminate()
    kill_vllm()
    sh(f"{sys.executable} tools/hmmt_report.py --traces {SEEDS_OUT} --out results/fin_{TAG}_mid50 "
       f"--title '{LABEL} {SUB} {TARGET}% on the midterm 50, 8 seeds'")
    _rep = json.loads(Path(f"results/fin_{TAG}_mid50.json").read_text(encoding="utf-8"))
    RESULT["mid50_seeds"] = _rep["mid50_score"]

# ---------------------------------------------------------------- cell 8: summary (SEND BACK)
print(json.dumps(RESULT, indent=1))
_ok = (RESULT["naming_ok"] and RESULT["cuda12"] and RESULT["offline_decompress_rc"] == 0
       and RESULT["evalsh_status"] == "ok")
print("\nHARNESS OK" if _ok else "\nHARNESS PROBLEM - read the logs", "| score",
      RESULT["evalsh_score_seed42"], "vs official", OFFICIAL_SCORE)
Path(f"results/fin_{TAG}.json").write_text(json.dumps(RESULT, indent=1))
# Commit: results/fin_p06_*.json/.md, logs/p06_*.log. Not results/fint_* (gitignored).
