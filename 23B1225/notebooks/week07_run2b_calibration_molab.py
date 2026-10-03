# MoLab runbook - CS6013 Week 07, RUN 2B: calibration ablation (GPTQv2 + AWQ, 20%).
#
# WHY (WEEK07_PLAN.md, your point 1): Week06 calibrated on 128 traces, the last
# 4096 tokens of each, from AIME24/25 + MATH-500 L4-5. Three questions, each
# answered by one compression run scored with the proxy (KL to base on the 88
# held-out dev traces of Run 1B):
#   A  new data      Run 1A train traces (tiers 1-2, correct and completed),
#                    128 x last 4096 tokens       - same budget as Week06
#   B  more data     512 x last 4096 tokens        - 4x the tokens
#   C  true context  64 x FULL trace (up to 32K)   - the DeltaNet state and the
#                    attention see the real preceding context, not a window
#                    that starts mid-trace from an empty state
# The Week06 calibration is already measured: Submission02 20% = KL 0.0544
# (Run 1B). All variants use the shipped 20% recipe (flat int3, no vocabulary
# pruning) so ONLY calibration differs.
#
# Caveat built into the report: Week06's calibration contained AIME 2025
# traces and 21 of the 88 dev traces are AIME 2025, so the report also compares
# on the 67 non-AIME-2025 traces.
#
# GPU-heavy (three 4B compressions): run on a SECOND account in parallel with
# Run 2A, or after it. Disk: ~12 GB per variant (deleted at the end if
# CLEANUP). Time: ~25 + ~55 + ~45 min compression, + ~10 min each for
# decompress and proxy: ~2.5-3 h.
#
#   1   helpers
#   2   repo
#   3   environment
#   4   base cache (reuse or rebuild, identical to Run 1B)
#   5   build the new calibration file from the Run 1A train traces
#   6   compress + decompress the three variants
#   7   proxy on all three; 7b entropy of their codes (Track 1)
#   8   report                       <- SEND BACK
#   9   what to commit / cleanup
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
sh("free -g | head -2; df -h $HOME | tail -1")      # needs ~40 GB free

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
                    "logs/w07r2b_prepare.log", env=PROXY_ENV, sample_gpu=False)
    assert _r["rc"] == 0, "prepare failed"
    _r = run_logged(f"{SPY} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B --seqs {SEQS} "
                    f"--out {CACHE}", "logs/w07r2b_base.log", env=PROXY_ENV)
    assert _r["rc"] == 0, "base pass failed"
print("base cache:", CACHE, CACHE.stat().st_size // 2 ** 20, "MB")

# ---------------------------------------------------------------- cell 5: the new calibration file
# make_calibration.py on the Run 1A TRAIN shards (tiers 1-2): correct,
# completed, thinking closed, boxed, no repetition loop - the Week06 filters,
# unchanged. Rendered exactly as served (graders' prompt, chat template).
# Large (~2 GB of text): kept in artifacts/, never committed.
TRAIN = [fetch_trace(f"w07t_base_train_{_s}.json")
         for _s in ("t1_s0of2", "t1_s1of2", "t2_s0of4", "t2_s1of4")]
CALIB = ART / "calib" / "w07_train_t12.jsonl"
CALIB.parent.mkdir(parents=True, exist_ok=True)
if not CALIB.exists():
    _r = run_logged(f"{SPY} tools/make_calibration.py --results {' '.join(TRAIN)} "
                    f"--output {CALIB}", "logs/w07r2b_make_calibration.log", sample_gpu=False)
    assert _r["rc"] == 0, "make_calibration failed"
CALIB_MANIFEST = json.loads(CALIB.with_suffix(".manifest.json").read_text())
print(json.dumps({_k: CALIB_MANIFEST[_k] for _k in ("traces", "rendered_tokens")}, indent=1))

# ---------------------------------------------------------------- cell 6: compress + decompress the three variants
# A technique config per variant: the shipped gptqv2 default (AWQ on, alpha
# 0.25, the 20% recipe) with only the calibration settings changed.
VARIANTS = {
    "A_new128x4k": {"calib_samples": 128, "calib_seqlen": 4096},
    "B_new512x4k": {"calib_samples": 512, "calib_seqlen": 4096},
    "C_new64xfull": {"calib_samples": 64, "calib_seqlen": 32768},
}
_default = json.loads((SUB / "compression/techniques/gptqv2/default_config.json").read_text())
RUNS = {}
for _v, _over in VARIANTS.items():
    _dir = ART / f"w07r2b_{_v}"
    _cfg = {**_default, **_over, "calibration": str(CALIB),
            "recipe": str(SUB / "compression/techniques/gptqv2" / _default["recipe"])}
    _dir.mkdir(parents=True, exist_ok=True)
    (_dir / "technique_config.json").write_text(json.dumps(_cfg, indent=1))
    if not (_dir / "restored" / "config.json").exists():
        RUNS[_v] = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                              f"--output_path {_dir}/compressed --technique_config "
                              f"{_dir}/technique_config.json", f"logs/w07r2b_{_v}_compress.log",
                              cwd=SUB)
        tail(f"logs/w07r2b_{_v}_compress.log", 8)
        assert RUNS[_v]["rc"] == 0, f"{_v}: compress failed"
        _d = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path "
                        f"{_dir}/compressed --output_path {_dir}/restored",
                        f"logs/w07r2b_{_v}_decompress.log", cwd=SUB, sample_gpu=False)
        assert _d["rc"] == 0, f"{_v}: decompress failed"
    _meta = json.loads((_dir / "compressed" / "compression_config.json").read_text())
    print(f"{_v}: size {100 * _meta['size']['size_frac']:.3f}%  calib batches "
          f"{_meta['technique']['config'].get('calib_batches')}  "
          f"run {RUNS.get(_v, 'already done')}")

# ---------------------------------------------------------------- cell 7: proxy on all three
_specs = " ".join(f"--model {_v}={ART / f'w07r2b_{_v}' / 'restored'}" for _v in VARIANTS)
PROXY_RUN = run_logged(f"{SPY} evaluation/proxy_kl.py cand --cache {CACHE} {_specs} "
                       f"--out results/w07p_run2b_calib.json --resume",
                       "logs/w07r2b_proxy.log", env=PROXY_ENV)
assert PROXY_RUN["rc"] == 0, "proxy failed"

# ---------------------------------------------------------------- cell 7b: entropy of the GPTQ codes (Track 1)
# How much lossless entropy coding of the integer codes would save on REAL
# GPTQv2+AWQ artifacts (RTN codes measured locally: int3 2.58 bits/code of
# entropy, int4 3.62). CPU only, a minute per artifact.
ENTROPY = {}
for _v in VARIANTS:
    _out = f"results/w07e_run2b_{_v}_entropy.json"
    sh(f"{SPY} tools/code_entropy.py --checkpoint {ART / f'w07r2b_{_v}' / 'compressed'} "
       f"--code {SUB} --out {_out}")
    ENTROPY[_v] = json.load(open(_out))

# ---------------------------------------------------------------- cell 8: report
# SEND THIS BLOCK BACK. Week06 calibration = Submission02 20% from Run 1B, on the
# same 88 traces (its per-trace values are in results/w07p_run1_models.json).
_rows = {"W06calib (S02_20)": json.load(open("results/w07p_run1_models.json"))["models"]["S02_20"]}
_rows.update(json.load(open("results/w07p_run2b_calib.json"))["models"])


def _wmean(per, keep):
    ks = [k for k in per if keep(k)]
    n = sum(per[k]["tokens"] for k in ks)
    return sum(per[k]["kl"] * per[k]["tokens"] for k in ks) / n, len(ks)


print(f"{'calibration':<20}{'KL (88)':>10}{'KL (no AIME25)':>16}{'lq</t>':>9}{'agree':>8}"
      f"{'compress min':>14}{'peak GiB':>10}")
for _n, _m in _rows.items():
    _all, _ = _wmean(_m["per_trace"], lambda k: True)
    _no25, _k = _wmean(_m["per_trace"], lambda k: not k.startswith("aime_2025"))
    _r = RUNS.get(_n, {})
    print(f"{_n:<20}{_all:>10.5f}{_no25:>16.5f}{(_m['summary']['lq_think_end'] or 0):>9.3f}"
          f"{_m['summary']['agree']:>8.4f}{str(_r.get('minutes', '-')):>14}{str(_r.get('peak_gib', '-')):>10}")
print(f"(no-AIME25 column: {_k} traces; base lq</t> = -0.82)")
print("\nentropy coding (Track 1), per variant:")
for _v, _e in ENTROPY.items():
    print(f"  {_v:<14} size {100 * _e['size_frac']:.3f}% -> {100 * _e['size_frac_entropy_coded']:.3f}% "
          f"entropy-coded; bits/code " + ", ".join(f"{_l} {_d['entropy_per_code']:.3f}"
                                                   for _l, _d in _e["by_label"].items()))
print("calibration file:", {_k: CALIB_MANIFEST[_k] for _k in ("traces", "rendered_tokens")})

# ---------------------------------------------------------------- cell 9: commit / cleanup
# Commit: results/w07p_run2b_calib.json, results/w07e_run2b_*_entropy.json, logs/w07r2b_*.log
# Not: artifacts/ (calibration file and checkpoints).
CLEANUP = False              # True: delete the three restored/compressed models (~36 GB)
if CLEANUP:
    for _v in VARIANTS:
        shutil.rmtree(ART / f"w07r2b_{_v}", ignore_errors=True)
sh("df -h $HOME | tail -1")
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
