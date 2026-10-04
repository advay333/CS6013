# MoLab runbook - CS6013 Week 07, RUN 3A: the calibration files, on Hugging Face at a pinned commit.
#
# WHY (WEEK07_PLAN.md section 5, decision 10-04): the 20% build calibrates on
# 64 FULL-LENGTH base traces (Run 2B variant C: KL -8% vs Week06's calibration,
# termination signal least hurt). The pool is ~85 MB of rendered text - too
# large for a submission folder - so compress.py downloads it from the public
# traces dataset at a PINNED COMMIT (`hf://owner/repo@<commit>/path`, see
# gptqv2/calibration.py). Two files, uploaded in ONE commit:
#
#   week07_calib/w07_calib_t12.jsonl       train tiers 1-2 only = Run 2B's C pool,
#                                          rebuilt and checked identical (1,679
#                                          traces, 26,009,804 tokens). Used by the
#                                          RESEARCH builds (Run 3B), so the dev
#                                          eval (Run 3C) stays clean.
#   week07_calib/w07_calib_t12_dev.jsonl   the same + the correct, completed DEV
#                                          traces (~498). Used by the SHIPPED
#                                          build (Run 3D): "the final build trains
#                                          on everything".
#
# CPU only, ~15 min (tokenising for the manifests). Runs on any account, or
# locally; nothing here needs a GPU. Needs a WRITE HF token in a scratch cell:
#   HF_TOKEN = "hf_..."          (never in this file)
#
# Afterwards commit results/w07r3_calib.json and logs/w07r3a_*.log and push:
# Run 3B reads the pinned revision from that file.
#
#   1   helpers
#   2   repo
#   3   environment (Week07 submission venv: transformers + tokenizer)
#   4   the Run 1A trace files (this disk, else the public HF repo)
#   5   build both calibration files; train-only must equal Run 2B's
#   6   upload both in one commit; verify the remote copies byte for byte
#   7   record the revision                                   <- SEND BACK
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import hashlib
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


def run_logged(cmd, log, cwd=None, env=None):
    """Long jobs: everything to a log file, print only the tail."""
    print(f"$ {cmd}\n  (log: {log})")
    t0 = time.time()
    with open(log, "a") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    print(f"(exit {p.returncode}, {(time.time() - t0) / 60:.1f} min)")
    return p.returncode


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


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
ART = WORK / "artifacts"
sh("git log -1 --oneline", cwd=REPO)
if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"

# ---------------------------------------------------------------- cell 3: environment
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
SUB = WORK / "Week07" / "Compression_20" / "Submission01"
if not (SUB / ".venv" / "bin" / "python").exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True)
SPY = str(SUB / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import transformers, yaml; print('transformers', transformers.__version__)\"")

# ---------------------------------------------------------------- cell 4: trace files
TRACES_REPO = "advay333/23B1225-cs6013-traces"


def fetch_trace(name):
    """A Run 1A trace file: this disk if present, else the public HF repo."""
    from huggingface_hub import hf_hub_download
    f = WORK / "results" / name
    if not f.exists():
        shutil.copy(hf_hub_download(TRACES_REPO, f"week07_run1/{name}", repo_type="dataset"), f)
    return str(f)


# Same files in the same ORDER as Run 2B's cell 5: build_batches shuffles the
# pool with a fixed seed, so the order of --results decides which 64 traces a
# build draws. Dev traces are APPENDED, so the train-only file is a prefix.
TRAIN = [fetch_trace(f"w07t_base_train_{_s}.json")
         for _s in ("t1_s0of2", "t1_s1of2", "t2_s0of4", "t2_s1of4")]
DEV = [fetch_trace(f"w07t_base_dev_s{_i}of2.json") for _i in range(2)]
print("train:", [Path(_p).name for _p in TRAIN], "\ndev:", [Path(_p).name for _p in DEV])

# ---------------------------------------------------------------- cell 5: build both files
CALIB_DIR = ART / "calib"
CALIB_DIR.mkdir(parents=True, exist_ok=True)
FILES = {"w07_calib_t12.jsonl": TRAIN, "w07_calib_t12_dev.jsonl": TRAIN + DEV}
MANIFESTS = {}
for _name, _inputs in FILES.items():
    _out = CALIB_DIR / _name
    if not _out.exists():
        _rc = run_logged(f"{SPY} tools/make_calibration.py --results {' '.join(_inputs)} "
                         f"--output {_out}", f"logs/w07r3a_make_{_out.stem}.log")
        tail(f"logs/w07r3a_make_{_out.stem}.log", 6)
        assert _rc == 0, f"make_calibration failed for {_name}"
    MANIFESTS[_name] = json.loads(_out.with_suffix(".manifest.json").read_text())
    print(f"{_name}: {MANIFESTS[_name]['traces']} traces, "
          f"{MANIFESTS[_name]['rendered_tokens']['total']:,} tokens, "
          f"{_out.stat().st_size / 2 ** 20:.1f} MB")

# The train-only file must be Run 2B's C pool exactly (logs/w07r2b_make_calibration.log):
# that is what was measured, and what the research builds must reuse.
_c = MANIFESTS["w07_calib_t12.jsonl"]
assert _c["traces"] == 1679 and _c["rendered_tokens"]["total"] == 26_009_804, \
    f"train-only pool differs from Run 2B's C ({_c['traces']}, {_c['rendered_tokens']})"
_d = MANIFESTS["w07_calib_t12_dev.jsonl"]
print(f"dev traces added: {_d['traces'] - _c['traces']} "
      f"({100 * (_d['traces'] - _c['traces']) / _d['traces']:.1f}% of the final pool)")
# The final file must START with the train-only file, line for line.
with open(CALIB_DIR / "w07_calib_t12.jsonl", "rb") as _a, \
        open(CALIB_DIR / "w07_calib_t12_dev.jsonl", "rb") as _b:
    _n = 0
    for _la in _a:
        assert _la == _b.readline(), f"final file diverges from the train-only one at line {_n}"
        _n += 1
print(f"final file starts with the {_n} train-only lines: OK")

# ---------------------------------------------------------------- cell 6: upload, one commit, verify
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download  # noqa: E402

REMOTE_DIR = "week07_calib"
HF = HfApi(token=os.environ["HF_TOKEN"])
_ops = []
for _name in FILES:
    for _f in (CALIB_DIR / _name, (CALIB_DIR / _name).with_suffix(".manifest.json")):
        _ops.append(CommitOperationAdd(path_in_repo=f"{REMOTE_DIR}/{_f.name}",
                                       path_or_fileobj=str(_f)))
COMMIT = HF.create_commit(TRACES_REPO, operations=_ops, repo_type="dataset",
                          commit_message="Week07 Run 3A: calibration pools (train t1-2; + dev)")
REVISION = COMMIT.oid
print("commit:", REVISION, COMMIT.commit_url)
assert HF.repo_info(TRACES_REPO, repo_type="dataset").private is False, \
    "the traces repo must be PUBLIC: compress.py downloads from it without a token"

# Byte-for-byte check of what compress.py will download, at that exact revision,
# into a fresh cache (not this machine's existing one).
VERIFIED = {}
_cache = ART / "calib_verify_cache"
shutil.rmtree(_cache, ignore_errors=True)
for _name in FILES:
    _remote = hf_hub_download(TRACES_REPO, f"{REMOTE_DIR}/{_name}", repo_type="dataset",
                              revision=REVISION, cache_dir=str(_cache), token=False)
    VERIFIED[_name] = {"sha256": sha256(CALIB_DIR / _name), "bytes": (CALIB_DIR / _name).stat().st_size}
    assert sha256(_remote) == VERIFIED[_name]["sha256"], f"{_name}: remote copy differs"
    print(f"  {_name}: remote == local, downloaded anonymously")
shutil.rmtree(_cache, ignore_errors=True)

# ---------------------------------------------------------------- cell 7: record the revision
# SEND THIS BLOCK BACK, and commit results/w07r3_calib.json + logs/w07r3a_*.log.
RECORD = {
    "repo": TRACES_REPO,
    "revision": REVISION,
    "files": {_n: {"path": f"{REMOTE_DIR}/{_n}", **VERIFIED[_n],
                   "traces": MANIFESTS[_n]["traces"],
                   "rendered_tokens": MANIFESTS[_n]["rendered_tokens"],
                   "results": MANIFESTS[_n]["results"]} for _n in FILES},
    "spec_research": f"hf://{TRACES_REPO}@{REVISION}/{REMOTE_DIR}/w07_calib_t12.jsonl",
    "spec_final": f"hf://{TRACES_REPO}@{REVISION}/{REMOTE_DIR}/w07_calib_t12_dev.jsonl",
}
Path("results/w07r3_calib.json").write_text(json.dumps(RECORD, indent=1))
print(json.dumps({_k: RECORD[_k] for _k in ("revision", "spec_research", "spec_final")}, indent=1))
for _n, _f in RECORD["files"].items():
    print(f"  {_n}: {_f['traces']} traces, {_f['rendered_tokens']['total']:,} tokens, "
          f"{_f['bytes'] / 2 ** 20:.1f} MB, sha256 {_f['sha256'][:12]}")
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
# Commit: results/w07r3_calib.json, logs/w07r3a_*.log.  Not: artifacts/.
