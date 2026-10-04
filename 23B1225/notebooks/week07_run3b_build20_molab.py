# MoLab runbook - CS6013 Week 07, RUN 3B: the 20% research builds C1 / C2 (GPTQv2 + AWQ).
#
# WHY (WEEK07_PLAN.md section 5.1): the sensitivity-based allocation
# (recipes/a20_sweep.json, 19.53%) was chosen with RTN unit losses; whether it
# beats flat int3 UNDER GPTQv2+AWQ is unmeasured. Two builds, identical except
# the recipe, both with the pruned vocabulary (affine_int_rows, 62,334 rows,
# int4 g64 tied embedding) and calibration C (64 full-length train traces,
# fetched from HF at the revision Run 3A pinned):
#
#   C1_alloc   recipes/a20_sweep.json        int3/int4 by unit, 19.527%
#   C2_flat3   recipes/a20_flat3_emb4.json   flat int3 (as Week06),   17.344%
#
# Scored with the proxy on the 88 held-out dev traces, paired against each
# other and against Run 2B's C (flat int3, unpruned int3 embedding, same
# calibration, KL 0.0499). Also measures the code entropy of both (Track 1
# sizing: C1 is the first GPTQ artifact with int4 codes).
#
# The research builds pass --technique_config; the submission's defaults are
# NOT touched here (the shipped build is Run 3D, from the defaults).
#
# Needs: Run 3A done and results/w07r3_calib.json pushed. GPU, the whole card.
# Time: ~35 + ~31 min compression (C1 has more int4), ~5 min decompress each,
# base proxy cache ~10 min if not on this disk, ~5 min proxy per build:
# ~1.5 h. Disk ~25 GB.
#
# Optional (cell 8, needs HF_TOKEN in a scratch cell): upload both COMPRESSED
# checkpoints (~2 GB each) to a PRIVATE research repo, so Run 3C can run on
# another account without rebuilding.
#
#   1   helpers
#   2   repo + the pinned calibration
#   3   environment (Week07 submission venv)
#   4   base cache for the proxy (reuse or rebuild, identical to Run 1B)
#   5   compress + decompress C1, C2
#   6   proxy on both
#   7   code entropy (Track 1)
#   8   upload the compressed checkpoints to the research repo (optional)
#   9   report                                                 <- SEND BACK
#   10  what to commit / cleanup
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import math
import os
import shutil
import subprocess
import sys
import threading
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


class GpuSampler(threading.Thread):
    """Poll nvidia-smi for peak memory while a long job runs."""

    def __init__(self, period=5.0):
        super().__init__(daemon=True)
        self.period, self.peak_mib, self._stop = period, 0, threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                    shell=True, text=True, capture_output=True).stdout.strip()
                self.peak_mib = max(self.peak_mib, max(int(x) for x in out.splitlines()))
            except Exception:
                pass
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        self.join(timeout=10)
        return self.peak_mib


def run_logged(cmd, log, cwd=None, env=None, sample_gpu=True):
    """Long jobs: everything to a log file, print only the tail."""
    print(f"$ {cmd}\n  (log: {log})")
    sampler = GpuSampler() if sample_gpu else None
    if sampler:
        sampler.start()
    t0 = time.time()
    with open(log, "a") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    peak = sampler.stop() if sampler else 0
    print(f"(exit {p.returncode}, {mins:.1f} min"
          + (f", peak GPU {peak / 1024:.1f} GiB)" if peak else ")"))
    return {"rc": p.returncode, "minutes": round(mins, 2), "peak_gib": round(peak / 1024, 2)}


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def sign_test(better, worse):
    """Two-sided exact binomial p for a paired better/worse count (ties dropped)."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")      # needs ~25 GB free

# ---------------------------------------------------------------- cell 2: repo + pinned calibration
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
if "HF_TOKEN" in globals():       # optional (cell 8); never in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert Path("results/w07r3_calib.json").exists(), \
    "results/w07r3_calib.json missing: run notebook 3A and push its results first"
CALIB = json.loads(Path("results/w07r3_calib.json").read_text())
CALIB_SPEC = CALIB["spec_research"]           # train tiers 1-2 only: dev stays clean
print("calibration:", CALIB_SPEC)

# ---------------------------------------------------------------- cell 3: environment
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
SUB = WORK / "Week07" / "Compression_20" / "Submission01"
if not (SUB / ".venv" / "bin" / "python").exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True)
SPY = str(SUB / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import torch, transformers; print('torch', torch.__version__, '| transformers', "
   f"transformers.__version__, '| cuda', torch.cuda.is_available())\"")
PROXY_ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
sh("pkill -f 'vllm.entrypoints' || true")

# ---------------------------------------------------------------- cell 4: base cache
CACHE = ART / "w07r1_proxy_base.pt"
SEQS = ART / "w07r1_proxy_seqs.pt"
TRACES_REPO = "advay333/23B1225-cs6013-traces"


def fetch_trace(name):
    """A Run 1A trace file: this disk if present, else the public HF repo."""
    from huggingface_hub import hf_hub_download
    f = WORK / "results" / name
    if not f.exists():
        shutil.copy(hf_hub_download(TRACES_REPO, f"week07_run1/{name}", repo_type="dataset"), f)
    return str(f)


if not CACHE.exists():
    _dev = [fetch_trace(f"w07t_base_dev_s{_i}of2.json") for _i in range(2)]
    _r = run_logged(f"{SPY} evaluation/proxy_kl.py prepare --results {' '.join(_dev)} "
                    f"--pools data/pools/dev_eval.jsonl --tokenizer Qwen/Qwen3.5-4B "
                    f"--per_problem 1 --token_budget 2000000 --out {SEQS}",
                    "logs/w07r3b_prepare.log", env=PROXY_ENV, sample_gpu=False)
    assert _r["rc"] == 0, "prepare failed"
    _r = run_logged(f"{SPY} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B --seqs {SEQS} "
                    f"--out {CACHE}", "logs/w07r3b_base.log", env=PROXY_ENV)
    assert _r["rc"] == 0, "base pass failed"
print("base cache:", CACHE, CACHE.stat().st_size // 2 ** 20, "MB")

# ---------------------------------------------------------------- cell 5: compress + decompress
# The shipped gptqv2 default (AWQ on, alpha 0.25) with the recipe and the
# calibration settings of Run 2B's C. Nothing else differs between C1 and C2.
TECH = SUB / "compression" / "techniques" / "gptqv2"
VARIANTS = {
    "C1_alloc": "recipes/a20_sweep.json",
    "C2_flat3": "recipes/a20_flat3_emb4.json",
}
RUNLOG = WORK / "results" / "w07r3b_runs.json"
RUNS = json.loads(RUNLOG.read_text()) if RUNLOG.exists() else {}
_default = json.loads((TECH / "default_config.json").read_text())
for _v, _recipe in VARIANTS.items():
    _dir = ART / f"w07r3b_{_v}"
    _cfg = {**_default, "recipe": str(TECH / _recipe), "calibration": CALIB_SPEC,
            "calib_samples": 64, "calib_seqlen": 32768}
    _dir.mkdir(parents=True, exist_ok=True)
    (_dir / "technique_config.json").write_text(json.dumps(_cfg, indent=1))
    if not (_dir / "restored" / "config.json").exists():
        _c = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                        f"--output_path {_dir}/compressed --technique_config "
                        f"{_dir}/technique_config.json", f"logs/w07r3b_{_v}_compress.log",
                        cwd=SUB)
        tail(f"logs/w07r3b_{_v}_compress.log", 8)
        assert _c["rc"] == 0, f"{_v}: compress failed"
        _d = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path "
                        f"{_dir}/compressed --output_path {_dir}/restored",
                        f"logs/w07r3b_{_v}_decompress.log", cwd=SUB, sample_gpu=False)
        assert _d["rc"] == 0, f"{_v}: decompress failed"
        _meta = json.loads((_dir / "compressed" / "compression_config.json").read_text())
        RUNS[_v] = {"recipe": _recipe, "calibration": _meta["technique"]["config"]["calibration"],
                    "calib_batches": _meta["technique"]["config"]["calib_batches"],
                    "calib_tokens": _meta["technique"]["config"]["calib_tokens"],
                    "size_frac": _meta["size"]["size_frac"],
                    "compress_min": _c["minutes"], "peak_gib": _c["peak_gib"],
                    "decompress_min": _d["minutes"],
                    "awq": _meta["diagnostics"]["summary"].get("awq"),
                    "chosen_by_candidate": _meta["diagnostics"]["summary"].get("chosen_by_candidate")}
        RUNLOG.write_text(json.dumps(RUNS, indent=1))
    print(f"{_v}: {json.dumps(RUNS.get(_v))}")
for _v in VARIANTS:
    assert RUNS[_v]["calibration"] == CALIB_SPEC, f"{_v} was built from another calibration"
    assert RUNS[_v]["calib_batches"] == 64, f"{_v}: {RUNS[_v]['calib_batches']} calibration batches"

# ---------------------------------------------------------------- cell 6: proxy on both
_specs = " ".join(f"--model {_v}={ART / f'w07r3b_{_v}' / 'restored'}" for _v in VARIANTS)
PROXY_RUN = run_logged(f"{SPY} evaluation/proxy_kl.py cand --cache {CACHE} {_specs} "
                       f"--out results/w07p_run3b.json --resume",
                       "logs/w07r3b_proxy.log", env=PROXY_ENV)
assert PROXY_RUN["rc"] == 0, "proxy failed"

# ---------------------------------------------------------------- cell 7: code entropy (Track 1)
# Real GPTQv2+AWQ codes; C1 gives the first measurement of GPTQ int4 codes,
# which the Track 1 allocation (WEEK07_PLAN.md section 4) needs. CPU, ~1 min each.
ENTROPY = {}
for _v in VARIANTS:
    _out = f"results/w07e_run3b_{_v}_entropy.json"
    sh(f"{SPY} tools/code_entropy.py --checkpoint {ART / f'w07r3b_{_v}' / 'compressed'} "
       f"--code {SUB} --out {_out}")
    ENTROPY[_v] = json.load(open(_out))

# ---------------------------------------------------------------- cell 8: research upload (optional)
# Lets Run 3C (generation eval) run on ANOTHER account without rebuilding:
# 3C downloads the compressed checkpoint and decompresses it with the same code.
# A PRIVATE model repo whose name cannot be mistaken for a submission.
DO_UPLOAD_RESEARCH = True
RESEARCH_REPO = "advay333/23B1225-cs6013-research"
if DO_UPLOAD_RESEARCH and os.environ.get("HF_TOKEN"):
    from huggingface_hub import HfApi

    _api = HfApi(token=os.environ["HF_TOKEN"])
    _api.create_repo(RESEARCH_REPO, repo_type="model", private=True, exist_ok=True)
    assert _api.repo_info(RESEARCH_REPO).private, "the research repo must stay private"
    for _v in VARIANTS:
        _api.upload_folder(folder_path=str(ART / f"w07r3b_{_v}" / "compressed"),
                           path_in_repo=f"week07_run3b/{_v}", repo_id=RESEARCH_REPO,
                           repo_type="model", commit_message=f"Run 3B {_v} (research, not a submission)")
        print(f"uploaded {RESEARCH_REPO}/week07_run3b/{_v}")
elif DO_UPLOAD_RESEARCH:
    print("no HF_TOKEN: research upload skipped (Run 3C must then run on THIS account)")

# ---------------------------------------------------------------- cell 9: report
# SEND THIS BLOCK BACK.
_rows = {"S02_20 (W06, shipped)": json.load(open("results/w07p_run1_models.json"))["models"]["S02_20"],
         "C (2B: flat3, emb int3, no prune)": json.load(open("results/w07p_run2b_calib.json"))["models"]["C_new64xfull"]}
_rows.update(json.load(open("results/w07p_run3b.json"))["models"])


def _wkl(m):
    per = m["per_trace"]
    return sum(p["kl"] * p["tokens"] for p in per.values()) / sum(p["tokens"] for p in per.values())


def _paired(a, b, key):
    """b vs a per trace on `key`: (b better count, b worse count). KL: lower is
    better; lq_think_end: HIGHER is better (closes more readily where base did)."""
    pa, pb = a["per_trace"], b["per_trace"]
    common = [k for k in pa if k in pb and pa[k].get(key) is not None and pb[k].get(key) is not None]
    sgn = -1 if key == "kl" else 1
    better = sum(sgn * (pb[k][key] - pa[k][key]) > 0 for k in common)
    worse = sum(sgn * (pb[k][key] - pa[k][key]) < 0 for k in common)
    return better, worse, len(common)


print(f"{'model':<36}{'KL':>9}{'lq</t>':>8}{'agree':>8}{'size %':>9}{'T1 size %':>11}"
      f"{'min':>6}{'GiB':>6}")
for _n, _m in _rows.items():
    _r = RUNS.get(_n, {})
    _e = ENTROPY.get(_n)
    print(f"{_n:<36}{_wkl(_m):>9.5f}{(_m['summary']['lq_think_end'] or 0):>8.3f}"
          f"{_m['summary']['agree']:>8.4f}"
          f"{(100 * _r['size_frac']) if _r else float('nan'):>9.3f}"
          f"{(100 * _e['size_frac_entropy_coded']) if _e else float('nan'):>11.3f}"
          f"{str(_r.get('compress_min', '-')):>6}{str(_r.get('peak_gib', '-')):>6}")
print("(base lq</t> = -0.82; KL weighted by tokens over the 88 dev traces)\n")

for _a_name, _b_name in (("C (2B: flat3, emb int3, no prune)", "C2_flat3"),
                         ("C (2B: flat3, emb int3, no prune)", "C1_alloc"),
                         ("C2_flat3", "C1_alloc")):
    for _key in ("kl", "lq_think_end"):
        _b, _w, _n = _paired(_rows[_a_name], _rows[_b_name], _key)
        print(f"  {_b_name} vs {_a_name:<34} {_key:<13} better on {_b}/{_n}, worse on {_w}, "
              f"sign p = {sign_test(_b, _w):.4f}")

for _v, _e in ENTROPY.items():
    print(f"\n  {_v} entropy bits/code: " + ", ".join(
        f"{_l} {_d['entropy_per_code']:.3f}" for _l, _d in _e["by_label"].items()))

_kl = {_v: _wkl(_rows[_v]) for _v in VARIANTS}
_bw = _paired(_rows["C2_flat3"], _rows["C1_alloc"], "kl")
WINNER = "C1_alloc" if _kl["C1_alloc"] < _kl["C2_flat3"] else "C2_flat3"
print(f"\nlower KL: {WINNER}  (C1 {_kl['C1_alloc']:.5f} vs C2 {_kl['C2_flat3']:.5f}; "
      f"C1 better on {_bw[0]}/{_bw[2]} traces). Not final until the termination "
      f"signal agrees - read the lq</t> lines above.")

# ---------------------------------------------------------------- cell 10: commit / cleanup
# Commit: results/w07r3b_runs.json, results/w07p_run3b.json,
#         results/w07e_run3b_*_entropy.json, logs/w07r3b_*.log
# Not: artifacts/.
# KEEP the winner's restored/ directory if Run 3C runs on this account (it
# serves it directly). Delete the loser to free ~10 GB.
CLEANUP = []                 # e.g. ["C2_flat3"]
for _v in CLEANUP:
    shutil.rmtree(ART / f"w07r3b_{_v}", ignore_errors=True)
sh("df -h $HOME | tail -1")
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
