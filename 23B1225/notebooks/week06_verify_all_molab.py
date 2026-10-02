# MoLab runbook - CS6013 Week 06: verify ALL FOUR submitted Week06 submissions
# exactly as the graders' eval.sh evaluates them.
#
# Purpose: evidence for the TAs. The Week06 Compression_20 / Submission02 run
# was reported as "step=3_venv: uv sync failed in the submission folder", while
# its 40% twin (same pyproject.toml and uv.lock apart from the project name)
# was evaluated and scored. This notebook shows, for every Week06 submission:
#
#   A. the submitted GitHub folders are untouched since submission, and the
#      HF checkpoints are the submitted ones (commit ids, sizes from metadata);
#   B. COLD-CACHE `uv sync` - the exact command eval.sh step 3 runs
#      (`cd <submission> && uv sync`) - on each folder's committed content,
#      with an EMPTY uv cache, so every package is downloaded fresh as on a new
#      grading machine;
#   C. the graders' own eval.sh (CS6013Fall_ProjectEval @ 31e1a8d, their latest
#      public commit) run end to end against the real GitHub folder and the
#      real HF repo, ONE RUN PER SUBMISSION in its own fresh work directory
#      (eval.sh keys its work dir and its resume check by roll number, so
#      sharing one would let a later row reuse an earlier row's checkpoint).
#
# Nothing is modified, uploaded or submitted. GPU: eval.sh serves each model
# with vLLM, so nothing else may be using the GPU (stop notebook 1A's server).
# Time: ~15-25 min per submission (download, decompress, vLLM, 30 sample
# problems), plus a few minutes per cold sync. Every result is written to
# logs/ and results/ so it survives lost cell output.
#
# Needs, in a scratch cell (never in this file):
#   GITHUB_USERNAME, GITHUB_TOKEN   eval.sh clones the GitHub repo with them
#   HF_TOKEN (optional)             the checkpoints are public
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import csv
import json
import os
import shutil
import subprocess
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
    """Long jobs: everything to a log file; returns exit code and minutes."""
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


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
sh("df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: what is being verified
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git fetch -q origin && git pull -q", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}", check=True)
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results"):
    os.makedirs(_d, exist_ok=True)

ROLL, WEEK, GH_USER, HF_USER, BRANCH = "23B1225", "Week06", "advay333", "advay333", "main"
SUBS = [(_t, _s) for _s in ("Submission01", "Submission02") for _t in ("40", "20")]


def tag(t, s):
    return f"w06_{s.lower()}_{t}"


def gh_path(t, s):
    return f"{ROLL}/{WEEK}/Compression_{t}/{s}"


def hf_repo(t, s):
    return f"{HF_USER}/{ROLL}-{WEEK}-Compression{t}-{s}"


from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

_api = HfApi(token=os.environ.get("HF_TOKEN") or globals().get("HF_TOKEN"))
FACTS = {}
for _t, _s in SUBS:
    _p = gh_path(_t, _s)
    _last = sh(f"git log -1 --format='%h %cI %s' origin/{BRANCH} -- {_p}", cwd=REPO,
               quiet=True).strip().splitlines()[-1]
    _info = _api.model_info(hf_repo(_t, _s))
    _meta = json.load(open(hf_hub_download(hf_repo(_t, _s), "compression_config.json")))
    FACTS[tag(_t, _s)] = {
        "github_folder": f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{_p}",
        "github_last_commit_touching_folder": _last,
        "hf_repo": f"https://huggingface.co/{hf_repo(_t, _s)}",
        "hf_commit": _info.sha, "hf_last_modified": str(_info.last_modified),
        "hf_private": _info.private,
        "size_frac_from_artifact": _meta["size"]["size_frac"],
    }
    print(f"\n{tag(_t, _s)}")
    for _k, _v in FACTS[tag(_t, _s)].items():
        print(f"  {_k:<36} {_v}")
# Expected: every folder last touched by its submission commit (Submission01
# ~19-25 Sep, Submission02 28 Sep), every HF repo public and last modified at
# upload. Nothing after the submission date.

# ---------------------------------------------------------------- cell 3: the graders' environment
# Their repo at 31e1a8d and their venv; LD_LIBRARY_PATH for the CUDA 13 runtime
# inside it (their vLLM is built for CUDA 13, their torch is cu129).
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not GRADER_REPO.exists():
    sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
sh("git fetch -q && git checkout -q 31e1a8d && git log -1 --format='%h %cI %s'", cwd=GRADER_REPO)
sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
assert CU13, "libcudart.so.13 not found in the graders' venv"
UV_VERSION = sh("uv --version", quiet=True).strip().splitlines()[-1]
print("uv:", UV_VERSION, "| CUDA 13 runtime:", CU13)

# ---------------------------------------------------------------- cell 4: cold-cache `uv sync` (eval.sh step 3)
# Each folder's COMMITTED content (git archive of origin/main: no .venv, nothing
# untracked), then exactly `uv sync` inside it, with marimo's uv variables
# stripped and a fresh, EMPTY UV_CACHE_DIR, so every package is resolved and
# downloaded from scratch.
COLD = {}
_root = Path.home() / "w06_cold_sync"
shutil.rmtree(_root, ignore_errors=True)
for _t, _s in SUBS:
    _tg = tag(_t, _s)
    _dir, _cache = _root / _tg, _root / f"{_tg}_uvcache"
    _dir.mkdir(parents=True)
    sh(f"git archive origin/{BRANCH} {gh_path(_t, _s)} | tar -x -C {_dir}", cwd=REPO, check=True)
    _sub = _dir / gh_path(_t, _s)
    _log = f"logs/w06verify_{_tg}_cold_uv_sync.log"
    _r = run_logged(f"{UV_ENV} UV_CACHE_DIR={_cache} bash -lc 'cd \"{_sub}\" && uv --version "
                    f"&& uv sync'", _log)
    _py = _sub / ".venv" / "bin" / "python"
    _imp = sh(f"{_py} -c \"import torch, transformers, safetensors; print('torch', "
              f"torch.__version__, '| transformers', transformers.__version__)\"",
              quiet=True).strip().splitlines()[-1] if _py.exists() else "no .venv"
    COLD[_tg] = {"rc": _r["rc"], "minutes": _r["minutes"], "imports": _imp,
                 "files": sorted(_f.name for _f in _sub.iterdir() if _f.is_file())}
    tail(_log, 6)
    print(f"  -> {_tg}: uv sync exit {_r['rc']}  |  {_imp}\n")
    shutil.rmtree(_cache, ignore_errors=True)        # several GB each

# ---------------------------------------------------------------- cell 5: the graders' eval.sh, one run per submission
# Unmodified eval.sh @ 31e1a8d: validates the GitHub path and the HF name for
# --week 6, sparse-clones the submission folder from GitHub, downloads the HF
# checkpoint, measures size, zeroes the vision weights, `uv sync` in the folder,
# decompress.py with --model_name "Qwen-3.5-4B", serves with vLLM, evaluates.
# Input CSV in the Google Form's own column headers (what eval.sh reads).
_env = {_k: _v for _k, _v in os.environ.items()
        if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME",
                      "PYTHONPATH")}
for _k in ("GITHUB_USERNAME", "GITHUB_TOKEN"):
    if _k in globals():
        _env[_k] = globals()[_k]
assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
    "set GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell first"
_env.update(WEEK="6", LIMIT="30", MAX_CONCURRENCY="30",
            VLLM_USE_FLASHINFER_SAMPLER="0",          # FlashInfer JIT needs nvcc on MoLab
            VLLM_GPU_MEMORY_UTILIZATION="0.80",       # fraction of TOTAL VRAM
            VLLM_MAX_NUM_SEQS="50",
            LD_LIBRARY_PATH=os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")]),
            SLACK_WEBHOOK_URL="")
sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true")

EVALSH = {}
for _t, _s in SUBS:
    _tg = tag(_t, _s)
    _work = GRADER_REPO / f"eval_workdir_{_tg}"
    shutil.rmtree(_work, ignore_errors=True)          # nothing reused across runs
    _csv = GRADER_REPO / f"{_tg}.csv"
    _res = GRADER_REPO / f"{_tg}.results.csv"
    _res.unlink(missing_ok=True)                      # or eval.sh skips the row as done
    _csv.write_text(
        "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,"
        "HuggingFace URL,Are you submitting this model for Track 2? ,"
        "You must sign the honor code pledge for every submission. \n"
        f"1/1/2026 0:00:00,x@iitb.ac.in,verify,{ROLL},{_t}%,"
        f"{FACTS[_tg]['github_folder']},{FACTS[_tg]['hf_repo']},Yes,yes\n", encoding="utf-8")
    _log = f"logs/w06verify_{_tg}_evalsh.log"
    _r = run_logged(f"bash eval.sh {_csv.name} {_res.name} --week 6 --interact", _log,
                    cwd=GRADER_REPO, env={**_env, "WORK_ROOT": str(_work)})
    tail(_log, 25)                                    # raw tail: no filtering
    _rows = list(csv.DictReader(open(_res, encoding="utf-8"))) if _res.exists() else []
    _row = _rows[-1] if _rows else {"status": "NO RESULT ROW"}
    _lines = open(_log, errors="replace").read().splitlines()
    _i = next((i for i, l in enumerate(_lines) if l.startswith("[3/6]")), None)
    EVALSH[_tg] = {
        "rc": _r["rc"], "minutes": _r["minutes"], "status": _row.get("status"),
        "error": _row.get("error"), "accuracy": _row.get("accuracy"),
        "size_frac": _row.get("size_frac"),
        "found": next((l for l in _lines if l.startswith("Found ")), None),
        "step3_uv_sync": _lines[_i:_i + 6] if _i is not None else None,
    }
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)
    print(f"  -> {_tg}: status={EVALSH[_tg]['status']} size_frac={EVALSH[_tg]['size_frac']}\n")

# ---------------------------------------------------------------- cell 6: summary (show this to the TAs)
print(f"graders' eval.sh: CS6013Fall_ProjectEval @ 31e1a8d   |   {UV_VERSION}\n")
print(f"{'submission':<22}{'cold uv sync':>13}{'eval.sh':>9}{'size_frac (eval.sh)':>21}"
      f"{'size_frac (artifact)':>22}{'match':>7}")
ALL_OK = True
for _t, _s in SUBS:
    _tg = tag(_t, _s)
    _e, _c, _f = EVALSH.get(_tg, {}), COLD.get(_tg, {}), FACTS[_tg]
    try:
        _match = abs(float(_e.get("size_frac")) - _f["size_frac_from_artifact"]) < 5e-6
    except (TypeError, ValueError):
        _match = False
    _ok = _c.get("rc") == 0 and _e.get("status") == "ok" and _match
    ALL_OK = ALL_OK and _ok
    print(f"{f'Compression_{_t}/{_s}':<22}{('ok' if _c.get('rc') == 0 else 'FAILED'):>13}"
          f"{str(_e.get('status')):>9}{str(_e.get('size_frac')):>21}"
          f"{_f['size_frac_from_artifact']:>22.6f}{('yes' if _match else 'NO'):>7}")
    if _e.get("error"):
        print(f"    eval.sh error: {_e['error']}")
print("\nstep 3 (uv sync) as eval.sh logged it, Compression_20/Submission02:")
for _l in EVALSH.get(tag("20", "Submission02"), {}).get("step3_uv_sync") or ["(not reached)"]:
    print("   ", _l)
print("\nALL FOUR WEEK06 SUBMISSIONS VERIFIED" if ALL_OK else "\nNOT ALL VERIFIED - read the logs")
# eval.sh's accuracy here is on the graders' public sample set at temperature
# 1.0: a check that the chain runs end to end, not a score.

Path("results/week06_verification.json").write_text(json.dumps(
    {"grader_commit": "31e1a8d", "uv": UV_VERSION, "submissions": FACTS,
     "cold_uv_sync": COLD, "eval_sh": EVALSH, "all_ok": ALL_OK}, indent=1))
print("\nwritten: results/week06_verification.json, logs/w06verify_*.log - commit both.")
