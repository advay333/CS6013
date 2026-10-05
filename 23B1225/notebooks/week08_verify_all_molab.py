# MoLab runbook - CS6013 Week 08: verify the three Week08 submissions exactly as
# the graders' eval.sh evaluates them, BEFORE the form is filled.
#
# The Week07 builds were renamed to Week08 (GitHub folder Week07 -> Week08, HF
# repos 23B1225-Week07-* -> 23B1225-Week08-*). Weights unchanged; the only edits
# inside the folders are the README's HF link and the pyproject project name.
# This notebook shows, per submission:
#
#   A. the GitHub folder exists on origin/main under Week08 and names its own
#      Week08 HF repo; the HF repo exists under the Week08 name, is public, and
#      is the SAME checkpoint as before the rename (commit id unchanged where we
#      recorded it, size_frac equal to the artifact's own metadata);
#   B. the graders' naming rules (their regexes) pass on the Week08 path / repo;
#   C. COLD-CACHE `uv sync` (eval.sh step 3) on the folder's committed content;
#   D. the graders' own eval.sh (CS6013Fall_ProjectEval @ 31e1a8d) end to end with
#      --week 8, one run per submission in its own fresh work directory (eval.sh
#      keys its work dir and resume check by roll number).
#
# Nothing is modified, uploaded or submitted. GPU: eval.sh serves each model with
# vLLM, nothing else may use the GPU. Time: ~20-30 min per submission (download,
# decompress, vLLM, 30 sample problems) plus a few minutes per cold sync.
# Everything goes to logs/ and results/ so it survives lost cell output.
#
# Needs, in a scratch cell (never in this file):
#   GITHUB_USERNAME, GITHUB_TOKEN   eval.sh clones the GitHub repo with them
#   HF_TOKEN (optional)             the checkpoints are public
# Before running: the rename is COMMITTED and PUSHED, and the three HF repos are
# renamed (and public).
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import csv
import json
import os
import re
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


def kill_vllm():
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
sh("df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: what is being verified (A)
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git fetch -q origin && git checkout -q main && git pull -q", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}", check=True)
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results"):
    os.makedirs(_d, exist_ok=True)

ROLL, WEEK, GH_USER, HF_USER, BRANCH = "23B1225", "Week08", "advay333", "advay333", "main"
# (target, submission, track 2?) - Track 2 = Submission01, Track 1 = Submission02.
SUBS = [("20", "Submission01", True), ("20", "Submission02", False), ("10", "Submission01", True)]
RUN = [0, 1, 2]                  # indices into SUBS to verify; e.g. [1] for just 20% S02
# HF commit ids recorded before the rename (Run 3G restore, results/w07r3g_restore.json).
# A repo rename keeps its commit history, so these must be unchanged.
_restore = json.loads(Path("results/w07r3g_restore.json").read_text()) \
    if Path("results/w07r3g_restore.json").exists() else {}
OLD_SHA = {("20", "Submission01"): _restore.get("W07_S01_20", {}).get("hf_sha"),
           ("20", "Submission02"): _restore.get("W07_S02_20", {}).get("hf_sha"),
           ("10", "Submission01"): None}


def tag(t, s):
    return f"w08_{s.lower()}_{t}"


def gh_path(t, s):
    return f"{ROLL}/{WEEK}/Compression_{t}/{s}"


def hf_repo(t, s):
    return f"{HF_USER}/{ROLL}-{WEEK}-Compression{t}-{s}"


from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

_api = HfApi(token=os.environ.get("HF_TOKEN") or globals().get("HF_TOKEN"))
FACTS = {}
for _i in RUN:
    _t, _s, _tr2 = SUBS[_i]
    _p = gh_path(_t, _s)
    _files = sh(f"git ls-tree -r --name-only origin/{BRANCH} -- {_p}", cwd=REPO, quiet=True)
    _readme = sh(f"git show origin/{BRANCH}:{_p}/README.md", cwd=REPO, quiet=True)
    _pyproj = sh(f"git show origin/{BRANCH}:{_p}/pyproject.toml", cwd=REPO, quiet=True)
    _info = _api.model_info(hf_repo(_t, _s))
    _meta = json.load(open(hf_hub_download(hf_repo(_t, _s), "compression_config.json",
                                           revision=_info.sha)))
    _hf_files = sorted(_f.rfilename for _f in _info.siblings)
    FACTS[tag(_t, _s)] = {
        "track": 2 if _tr2 else 1,
        "github_folder": f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{_p}",
        "github_last_commit_touching_folder": sh(
            f"git log -1 --format='%h %cI %s' origin/{BRANCH} -- {_p}", cwd=REPO,
            quiet=True).strip().splitlines()[-1],
        "github_required_files": all(f"{_p}/{_f}" in _files for _f in (
            "compress.py", "decompress.py", "pyproject.toml", "README.md",
            "compression/__init__.py", "decompression/__init__.py")),
        "github_has_uv_lock": f"{_p}/uv.lock" in _files,
        "readme_names_week08_repo": f"huggingface.co/{hf_repo(_t, _s)}" in _readme,
        "readme_mentions_week07": "Week07" in _readme,
        "pyproject_name_week08": f"week08-compression{_t}-{_s.lower()}" in _pyproj,
        "hf_repo": f"https://huggingface.co/{hf_repo(_t, _s)}",
        "hf_commit": _info.sha, "hf_last_modified": str(_info.last_modified),
        "hf_private": _info.private,
        "hf_sha_unchanged_by_rename": (None if OLD_SHA[(_t, _s)] is None
                                       else _info.sha == OLD_SHA[(_t, _s)]),
        "hf_files": _hf_files,
        "size_frac_from_artifact": _meta["size"]["size_frac"],
    }
    print(f"\n{tag(_t, _s)}")
    for _k, _v in FACTS[tag(_t, _s)].items():
        print(f"  {_k:<36} {_v}")
# Expected for every row: required files True, uv.lock False, README names the
# Week08 repo and never Week07, pyproject True, hf_private False, sha unchanged
# True (None = not recorded before the rename), hf_files = compression_config.json
# + model.safetensors (+ .gitattributes), nothing else.

# ---------------------------------------------------------------- cell 3: naming rules (B)
# The two regexes eval.sh @ 31e1a8d applies before it runs anything, on the exact
# strings the form will carry.
GH_RE = re.compile(r"^([^/]+)/(Week\d{2})/(Compression_[^/]+)/(Submission\d{2})/?$")
HF_RE = re.compile(r"^(.+)-(Week\d{2})-Compression-?(\d+)-(Submission\d{2})$")
NAMING = {}
for _i in RUN:
    _t, _s, _ = SUBS[_i]
    _g, _h = GH_RE.match(gh_path(_t, _s)), HF_RE.match(hf_repo(_t, _s).split("/", 1)[1])
    NAMING[tag(_t, _s)] = bool(_g and _h and _g.group(2) == _h.group(2) == WEEK
                               and _g.group(4) == _h.group(4) == _s
                               and _g.group(3) == f"Compression_{_h.group(3)}" == f"Compression_{_t}")
    print(f"{tag(_t, _s):<22} naming {'ok' if NAMING[tag(_t, _s)] else 'FAILED'}")

# ---------------------------------------------------------------- cell 4: the graders' environment
# Their repo at 31e1a8d and their venv; LD_LIBRARY_PATH for the CUDA 13 runtime
# inside it (their vLLM is built for CUDA 13, their torch is cu129). Re-synced if
# an earlier run left a venv without the CUDA 13 runtime.
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not GRADER_REPO.exists():
    sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
sh("git fetch -q && git checkout -q 31e1a8d && git log -1 --format='%h %cI %s'", cwd=GRADER_REPO)
sh("git log -1 --format='upstream HEAD: %h %cI %s' origin/HEAD", cwd=GRADER_REPO)
# If upstream HEAD is newer than 31e1a8d, read its diff before trusting this run.


def _cu13():
    return sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})


if not _cu13():
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
CU13 = _cu13()
assert CU13, "libcudart.so.13 not found in the graders' venv"
UV_VERSION = sh("uv --version", quiet=True).strip().splitlines()[-1]
print("uv:", UV_VERSION, "| CUDA 13 runtime:", CU13)

# ---------------------------------------------------------------- cell 5: cold-cache `uv sync` (C)
# Each folder's COMMITTED content (git archive of origin/main: no .venv, nothing
# untracked), then exactly `uv sync` inside it, uv variables stripped, with a
# fresh EMPTY UV_CACHE_DIR so every package is resolved and downloaded fresh.
COLD = {}
_root = Path.home() / "w08_cold_sync"
shutil.rmtree(_root, ignore_errors=True)
for _i in RUN:
    _t, _s, _ = SUBS[_i]
    _tg = tag(_t, _s)
    _dir, _cache = _root / _tg, _root / f"{_tg}_uvcache"
    _dir.mkdir(parents=True)
    sh(f"git archive origin/{BRANCH} {gh_path(_t, _s)} | tar -x -C {_dir}", cwd=REPO, check=True)
    _sub = _dir / gh_path(_t, _s)
    _log = f"logs/w08verify_{_tg}_cold_uv_sync.log"
    _r = run_logged(f"{UV_ENV} UV_CACHE_DIR={_cache} bash -lc 'cd \"{_sub}\" && uv --version "
                    f"&& uv sync'", _log)
    _py = _sub / ".venv" / "bin" / "python"
    _imp = sh(f"{_py} -c \"import torch, transformers, safetensors, numpy; print('torch', "
              f"torch.__version__, '| transformers', transformers.__version__)\"",
              quiet=True).strip().splitlines()[-1] if _py.exists() else "no .venv"
    COLD[_tg] = {"rc": _r["rc"], "minutes": _r["minutes"], "imports": _imp}
    tail(_log, 6)
    print(f"  -> {_tg}: uv sync exit {_r['rc']}  |  {_imp}\n")
    shutil.rmtree(_cache, ignore_errors=True)        # several GB each

# ---------------------------------------------------------------- cell 6: the graders' eval.sh, one run per submission (D)
# Unmodified eval.sh @ 31e1a8d with --week 8: validates the GitHub path and HF
# name, sparse-clones the folder, downloads the checkpoint, measures size, zeroes
# the vision weights, BARE `uv sync`, decompress.py with --model_name
# "Qwen-3.5-4B", serves with vLLM, evaluates. Input CSV in the Google Form's own
# column headers, with the track column as the form will carry it.
_env = {_k: _v for _k, _v in os.environ.items()
        if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME",
                      "PYTHONPATH")}
for _k in ("GITHUB_USERNAME", "GITHUB_TOKEN"):
    if _k in globals():
        _env[_k] = globals()[_k]
assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
    "set GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell first"
_env.update(WEEK="8", LIMIT="30", MAX_CONCURRENCY="30",
            VLLM_USE_FLASHINFER_SAMPLER="0",          # FlashInfer JIT needs nvcc on MoLab
            VLLM_GPU_MEMORY_UTILIZATION="0.80",       # fraction of TOTAL VRAM
            VLLM_MAX_NUM_SEQS="50",
            LD_LIBRARY_PATH=os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")]),
            SLACK_WEBHOOK_URL="")
kill_vllm()

EVALSH = {}
for _i in RUN:
    _t, _s, _tr2 = SUBS[_i]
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
        f"{FACTS[_tg]['github_folder']},{FACTS[_tg]['hf_repo']},"
        f"{'Yes' if _tr2 else 'No'},yes\n", encoding="utf-8")
    _log = f"logs/w08verify_{_tg}_evalsh.log"
    _r = run_logged(f"bash eval.sh {_csv.name} {_res.name} --week 8 --interact", _log,
                    cwd=GRADER_REPO, env={**_env, "WORK_ROOT": str(_work)})
    tail(_log, 25)                                    # raw tail: no filtering
    _rows = list(csv.DictReader(open(_res, encoding="utf-8"))) if _res.exists() else []
    _row = _rows[-1] if _rows else {"status": "NO RESULT ROW"}
    _lines = open(_log, errors="replace").read().splitlines()
    EVALSH[_tg] = {
        "rc": _r["rc"], "minutes": _r["minutes"], "status": _row.get("status"),
        "error": _row.get("error"), "accuracy": _row.get("accuracy"),
        "size_frac": _row.get("size_frac"),
        "found": next((l for l in _lines if l.startswith("Found ")), None),
    }
    kill_vllm()
    print(f"  -> {_tg}: status={EVALSH[_tg]['status']} size_frac={EVALSH[_tg]['size_frac']}\n")

# ---------------------------------------------------------------- cell 7: summary
print(f"graders' eval.sh: CS6013Fall_ProjectEval @ 31e1a8d, --week 8   |   {UV_VERSION}\n")
print(f"{'submission':<26}{'track':>6}{'folder/HF':>10}{'naming':>8}{'uv sync':>9}{'eval.sh':>9}"
      f"{'size_frac (eval.sh)':>21}{'(artifact)':>12}{'match':>7}")
ALL_OK = True
for _i in RUN:
    _t, _s, _ = SUBS[_i]
    _tg = tag(_t, _s)
    _e, _c, _f = EVALSH.get(_tg, {}), COLD.get(_tg, {}), FACTS[_tg]
    _facts_ok = (_f["github_required_files"] and not _f["github_has_uv_lock"]
                 and _f["readme_names_week08_repo"] and not _f["readme_mentions_week07"]
                 and _f["pyproject_name_week08"] and not _f["hf_private"]
                 and _f["hf_sha_unchanged_by_rename"] is not False)
    try:
        _match = abs(float(_e.get("size_frac")) - _f["size_frac_from_artifact"]) < 5e-6
    except (TypeError, ValueError):
        _match = False
    _ok = _facts_ok and NAMING[_tg] and _c.get("rc") == 0 and _e.get("status") == "ok" and _match
    ALL_OK = ALL_OK and _ok
    print(f"{f'Week08/Compression_{_t}/{_s}':<26}{_f['track']:>6}"
          f"{('ok' if _facts_ok else 'FAILED'):>10}{('ok' if NAMING[_tg] else 'FAILED'):>8}"
          f"{('ok' if _c.get('rc') == 0 else 'FAILED'):>9}{str(_e.get('status')):>9}"
          f"{str(_e.get('size_frac')):>21}{_f['size_frac_from_artifact']:>12.6f}"
          f"{('yes' if _match else 'NO'):>7}")
    if _e.get("error"):
        print(f"    eval.sh error: {_e['error']}")
print("\nALL VERIFIED - safe to fill the form" if ALL_OK else "\nNOT ALL VERIFIED - read the logs")
# eval.sh's accuracy here is on the graders' public sample set at temperature
# 1.0: a check that the chain runs end to end, not a score.

Path("results/week08_verification.json").write_text(json.dumps(
    {"grader_commit": "31e1a8d", "week": 8, "uv": UV_VERSION, "submissions": FACTS,
     "naming": NAMING, "cold_uv_sync": COLD, "eval_sh": EVALSH, "all_ok": ALL_OK}, indent=1))
print("\nwritten: results/week08_verification.json, logs/w08verify_*.log - commit both.")
print("\nForm, per submission (Track 2 = Yes for Submission01, No for Submission02):")
for _i in RUN:
    _t, _s, _tr2 = SUBS[_i]
    print(f"  {_t}%  {FACTS[tag(_t, _s)]['github_folder']}\n       {FACTS[tag(_t, _s)]['hf_repo']}"
          f"   Track 2: {'Yes' if _tr2 else 'No'}")
