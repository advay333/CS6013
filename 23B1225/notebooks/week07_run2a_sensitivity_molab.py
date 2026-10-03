# MoLab runbook - CS6013 Week 07, RUN 2A: per-unit quantisation sensitivity (proxy only).
#
# WHY (WEEK07_PLAN.md, Run 2): bit allocation needs to know which weights the
# OUTPUT is sensitive to - weight error carries no family signal (measured,
# Week06). Run 1B showed the proxy (teacher-forced KL to base on held-out dev
# traces) ranks models like real evaluations and costs ~5 min per model. This
# run fake-quantises one UNIT at a time (a weight family in one quarter of the
# depth) at int4 / int3 / int2 / ternary, everything else bf16, and records the
# KL each one costs. Those numbers drive the 20% allocation (int2/3/4) and the
# 10% format decision (ternary vs int2).
#
# Also re-measures vocabulary pruning with the v2 keep set (extended with the
# Run 1A TRAIN completions; measured on dev, so not circular).
#
# No compression, no decompression, no generation: one base model in GPU
# memory, weights quantised in place and restored bit-exactly per config.
#
#   1   helpers
#   2   repo
#   3   environment (Week07 submission venv)
#   4   base cache: reuse Run 1B's, or rebuild it (identical; ~10 min)
#   5   THE SWEEP: 137 configs (or this account's shard)      ~3 h on one GPU
#   6   vocabulary pruning, v2 keep set                       ~5 min
#   7   report                                                <- SEND BACK
#   8   what to commit
#
# TWO ACCOUNTS: set SHARD = "0/2" on one and "1/2" on the other (cell 5). Each
# writes its own results file; cell 7 reports whatever shards are present
# (pull the other account's file first for the full table).
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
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


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")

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
assert (WORK / "evaluation/sensitivity_sweep.py").exists(), "push the Run 2A commit first"
KEEP_V2 = WORK / "data/vocab/v2/keep_ids_usage.json"
assert KEEP_V2.exists(), "data/vocab/v2/keep_ids_usage.json missing - push it"
if "HF_TOKEN" in globals():       # optional; never in this file
    os.environ["HF_TOKEN"] = HF_TOKEN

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
sh("pkill -f 'vllm.entrypoints' || true")       # this run wants the GPU to itself

# ---------------------------------------------------------------- cell 4: base cache
# Run 1B's cache if it is on this disk; otherwise rebuilt exactly as Run 1B
# built it (same dev traces from the public HF repo, same prepare settings ->
# the same 88 traces, checked below).
CACHE = ART / "w07r1_proxy_base.pt"
SEQS = ART / "w07r1_proxy_seqs.pt"
if not CACHE.exists():
    from huggingface_hub import hf_hub_download
    _dev = []
    for _i in range(2):
        _f = WORK / "results" / f"w07t_base_dev_s{_i}of2.json"
        if not _f.exists():
            shutil.copy(hf_hub_download("advay333/23B1225-cs6013-traces",
                                        f"week07_run1/{_f.name}", repo_type="dataset"), _f)
        _dev.append(str(_f))
    _r = run_logged(f"{SPY} evaluation/proxy_kl.py prepare --results {' '.join(_dev)} "
                    f"--pools data/pools/dev_eval.jsonl --tokenizer Qwen/Qwen3.5-4B "
                    f"--per_problem 1 --token_budget 2000000 --out {SEQS}",
                    "logs/w07r2a_prepare.log", env=PROXY_ENV, sample_gpu=False)
    assert _r["rc"] == 0, "prepare failed"
    _r = run_logged(f"{SPY} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B --seqs {SEQS} "
                    f"--out {CACHE}", "logs/w07r2a_base.log", env=PROXY_ENV)
    assert _r["rc"] == 0, "base pass failed"
_n = sh(f"{SPY} -c \"import torch; c = torch.load('{CACHE}', weights_only=False); "
        f"print(len(c['seqs']['seqs']))\"", quiet=True).strip().splitlines()[-1]
print("base cache traces:", _n)
assert _n == "88", "expected the 88-trace cache of Run 1B"

# ---------------------------------------------------------------- cell 5: THE SWEEP
# 137 configs: no-op, then {int4, int3, int2, ternary} x {8 families x 4 depth
# bands + the embedding}, then each scheme on the whole model. 24 of the 88
# traces (seeded), ~0.5M tokens: ~1.3 min per config. Resumes: rerun the cell
# after an interruption and finished configs are skipped.
#   tail -f ~/CS6013/23B1225/logs/w07r2a_sweep_*.log
SHARD = None                 # None = everything here; "0/2" / "1/2" = split over two accounts
_tag = "all" if SHARD is None else f"s{SHARD.replace('/', 'of')}"
SWEEP_OUT = f"results/w07s_sweep_{_tag}.json"
SWEEP_RUN = run_logged(f"{SPY} evaluation/sensitivity_sweep.py --cache {CACHE} "
                       f"--code {SUB} --traces 24 --out {SWEEP_OUT} --resume"
                       + (f" --shard {SHARD}" if SHARD else ""),
                       f"logs/w07r2a_sweep_{_tag}.log", env=PROXY_ENV)
tail(f"logs/w07r2a_sweep_{_tag}.log", 12)
assert SWEEP_RUN["rc"] == 0, "sweep failed - rerun this cell to resume"

# ---------------------------------------------------------------- cell 6: vocabulary pruning, v2 keep set
# Run 1B measured the v1 keep set (61,122 rows): KL 0.00052 with the
# mean-of-dropped-rows fill, a dropped token sampleable at 0.013% of positions.
# v2 adds every token the base model emitted on the Run 1A TRAIN problems.
# Same 88 dev traces, all of them.
VOCAB_RUN = {}
for _fill in ("mean_dropped", "zero"):
    VOCAB_RUN[_fill] = run_logged(
        f"{SPY} evaluation/proxy_kl.py cand --cache {CACHE} "
        f"--model base_usage_v2_{_fill}=Qwen/Qwen3.5-4B --keep_ids {KEEP_V2} "
        f"--prune_fill {_fill} --out results/w07p_run2_vocab_v2.json --resume",
        f"logs/w07r2a_vocab_v2_{_fill}.log", env=PROXY_ENV)
# The sampler-level statistics (how often a dropped token is inside top_p, the
# dropped probability mass) come from a base pass with the v2 keep set.
VOCAB_RUN["base_report"] = run_logged(
    f"{SPY} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B --seqs {SEQS} "
    f"--out {ART / 'w07r2a_vocab_v2_base.pt'} --keep_ids {KEEP_V2} "
    f"--report results/w07p_run2_vocab_v2_base.json", "logs/w07r2a_vocab_v2_base.log",
    env=PROXY_ENV)
print({_k: _v["rc"] for _k, _v in VOCAB_RUN.items()})

# ---------------------------------------------------------------- cell 7: report
# SEND THIS BLOCK BACK. Reads every sweep shard present in results/.
_cfgs = {}
for _f in sorted(Path("results").glob("w07s_sweep_*.json")):
    _cfgs.update(json.load(open(_f))["configs"])
print(f"{len(_cfgs)} of 137 configs present")
_kl = {_n: _c["summary"]["kl"] for _n, _c in _cfgs.items()}
_lq = {_n: _c["summary"]["lq_think_end"] for _n, _c in _cfgs.items()}
_pm = {_n: _c["params"] for _n, _c in _cfgs.items()}
print(f"no-op KL: {_kl.get('none')}   (must be ~0)")
_fams = ["mlp_gate", "mlp_up", "mlp_down", "dn_qkv", "dn_z", "dn_out", "attn_qkv", "attn_o"]
_bands = ["L0-7", "L8-15", "L16-23", "L24-31"]
for _s in ("int4", "int3", "int2", "tern"):
    print(f"\n{_s}: KL of quantising ONE unit (rows: family, cols: layer band); embed = "
          f"{_kl.get(f'{_s}/embed', float('nan')):.5f}")
    print(f"  {'family':<10}" + "".join(f"{_b:>10}" for _b in _bands) + f"{'sum':>10}{'KL/100M':>10}")
    for _f in _fams:
        _v = [_kl.get(f"{_s}/{_f}/{_b}") for _b in _bands]
        _p = sum(_pm.get(f"{_s}/{_f}/{_b}", 0) for _b in _bands)
        _t = sum(_x for _x in _v if _x is not None)
        print(f"  {_f:<10}" + "".join(f"{_x:>10.5f}" if _x is not None else f"{'-':>10}" for _x in _v)
              + f"{_t:>10.5f}{(1e8 * _t / _p if _p else 0):>10.5f}")
    _all = _kl.get(f"{_s}/ALL")
    _units = sum(_v for _n, _v in _kl.items() if _n.startswith(f"{_s}/") and not _n.endswith("/ALL"))
    if _all is not None:
        print(f"  whole model {_all:.5f}   sum of units {_units:.5f}   ratio {(_all / _units if _units else 0):.2f}"
              f"   lq(</think>) {_lq.get(f'{_s}/ALL'):+.3f} (base -0.82)")
print("\nvocabulary v2:")
if Path("results/w07p_run2_vocab_v2.json").exists():
    for _l, _m in json.load(open("results/w07p_run2_vocab_v2.json"))["models"].items():
        _s2 = _m["summary"]
        print(f"  {_l:<30} KL {_s2['kl']:.5f}  agree {_s2['agree']:.4f}  "
              f"fill_in_top20 {_s2.get('fill_in_top20')}  kept {_m['pruning']['kept_rows']}")
if Path("results/w07p_run2_vocab_v2_base.json").exists():
    _v2 = json.load(open("results/w07p_run2_vocab_v2_base.json"))
    print(f"  dropped in nucleus {_v2['dropped_in_nucleus_rate']:.6f} (v1 0.000129)  "
          f"dropped mass mean {_v2['dropped_mass_mean']:.2e} (v1 3.4e-5)")
print("\nrun:", SWEEP_RUN, {_k: _v["rc"] for _k, _v in VOCAB_RUN.items()})

# ---------------------------------------------------------------- cell 8: what to commit
# Commit: results/w07s_sweep_*.json, results/w07p_run2_vocab_v2*.json,
#         logs/w07r2a_*.log
# Not: artifacts/ (keep the base cache on disk for Run 2B / Run 3).
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
