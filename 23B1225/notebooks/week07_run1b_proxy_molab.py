# MoLab runbook - CS6013 Week 07, RUN 1B: validate the proxy, test vocabulary pruning.
#
# WHY (WEEK07_PLAN.md, MoLab Run 1, gate 1):
#   * The recipe search in Run 2 is only affordable if a cheap proxy (teacher-
#     forced KL to the base model, evaluation/proxy_kl.py: minutes per model,
#     no generation) ranks models the way real evaluations do. We have four
#     leaderboard scores to check it against: W04 RTN 40% 1.6, W05 GPTQ 40% 6.4,
#     W06 S01 40% 8.71, W06 S01 20% 2.84 (plus W06 S02 x2, scores pending, and
#     our own 322-question accuracies for W05/W06).
#   * Vocabulary pruning (keep 61,122 of 248,320 rows) is the lever that makes
#     10% possible. Whether it is lossless for GENERATION can only be measured
#     with the real model: how often a dropped token is something the graders'
#     sampler could pick, and which fill vector is safe for the dropped rows.
#
# Run AFTER notebook 1A (needs its dev traces; cells 1-4 do not, so they can
# run earlier if convenient). The proxy scores models on base completions of the
# HELD-OUT dev problems - none of the old checkpoints was calibrated on them.
# This notebook has the whole GPU.
#
# The dev traces come from this disk if notebook 1A left them, else from the
# PRIVATE HF dataset repo advay333/23B1225-cs6013-traces (they are gitignored).
# Needs HF_TOKEN (read access) in a scratch cell, never in a file.
#
#   1   helpers
#   2   repo
#   3   environment (the Week07 submission venv: torch + transformers)
#   4   restore the six old checkpoints (HF -> decompress with their own code)
#   5   check notebook 1A's dev traces; GPU free
#   6   prepare: tokenise one completed base trace per dev problem
#   7   base pass: top-64 cache + vocabulary-pruning report
#   8   candidates: the six old checkpoints vs base
#   9   vocabulary pruning simulated on base, three fill vectors
#   10  report                                   <- SEND BACK
#   11  what to commit
#
# GPU: ~25-30 GiB peak (one model at a time). Time: unknown until cell 7 runs
# (the base pass prints a per-trace line); guess 10-20 min per model pass,
# ~2-3 h for cells 7-9 (base + 6 checkpoints + 3 pruning fills).
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import shutil
import subprocess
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
    with open(log, "w") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    peak = sampler.stop() if sampler else 0
    print(f"(exit {p.returncode}, {mins:.1f} min"
          + (f", peak GPU {peak / 1024:.1f} GiB)" if peak else ")"))
    return {"rc": p.returncode, "minutes": round(mins, 2), "peak_gib": round(peak / 1024, 2)}


def tail(log, n=40):
    lines = open(log, errors="replace").read().splitlines()
    for l in lines[-n:]:
        print(l[:220])


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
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

assert "def apply_vocab_pruning" in (WORK / "evaluation/proxy_kl.py").read_text(), \
    "evaluation/proxy_kl.py missing or old - push the Week07 commit first"
KEEP_IDS = WORK / "data/vocab/keep_ids_usage.json"
assert KEEP_IDS.exists(), "data/vocab/keep_ids_usage.json missing - push it"
print("usage keep set:", json.loads(KEEP_IDS.read_text())["kept"], "rows")   # expect 61122

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
# Needed: the traces repo is private. Read access is enough for this notebook.
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN in a scratch cell first"
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRACES_DIR = "week07_run1"

# ---------------------------------------------------------------- cell 3: environment
# The Week07 submission venv (bare `uv sync`, as the graders run it) has the
# graders' torch 2.11 / transformers 5.16.1 - everything the proxy and every old
# decompress.py need.
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
SUB = WORK / "Week07" / "Compression_20" / "Submission01"
sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True)
SPY = str(SUB / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import sys, torch, transformers, yaml; print(sys.version.split()[0], '| torch', "
   f"torch.__version__, '| transformers', transformers.__version__, '| cuda', "
   f"torch.cuda.is_available())\"")
# Expect: 3.12.x | torch 2.11.0+cu129 | transformers 5.16.1 | cuda True
PROXY_ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

# ---------------------------------------------------------------- cell 4: restore the old checkpoints
# Each from its SUBMITTED Hugging Face checkpoint, decompressed with its OWN
# submission's decompress.py (what the graders did), run with the Week07 venv.
# A restored directory already on this disk from an earlier notebook is reused.
# Disk: ~9.5 GB per restored model; compressed copies are deleted afterwards
# unless KEEP_COMPRESSED.
KEEP_COMPRESSED = False
LEADERBOARD = {"W04_rtn40": 1.6, "W05_gptq40": 6.4, "S01_40": 8.71, "S01_20": 2.84,
               "S02_40": None, "S02_20": None}
CANDS = {   # label: (week, target, submission, restored dirs from earlier runs to reuse)
    "W04_rtn40": ("Week04", "40", "Submission01", []),
    "W05_gptq40": ("Week05", "40", "Submission01", []),
    "S01_40": ("Week06", "40", "Submission01", [ART / "w06_gptqv2_40" / "restored"]),
    "S01_20": ("Week06", "20", "Submission01", [ART / "w06_gptqv2_20" / "restored"]),
    "S02_40": ("Week06", "40", "Submission02", [ART / "w06s02_awq_40" / "restored"]),
    "S02_20": ("Week06", "20", "Submission02", [ART / "w06s02_awq_20" / "restored"]),
}


def restored(label):
    week, target, subm, reuse = CANDS[label]
    for _d in reuse:
        if (_d / "config.json").exists() and any(_d.glob("*.safetensors")):
            print(f"{label}: reusing {_d}")
            return _d
    out = ART / f"w07r1_{label}" / "restored"
    if (out / "config.json").exists() and any(out.glob("*.safetensors")):
        print(f"{label}: already restored at {out}")
        return out
    comp = ART / f"w07r1_{label}" / "compressed"
    from huggingface_hub import snapshot_download
    snapshot_download(f"advay333/23B1225-{week}-Compression{target}-{subm}", local_dir=str(comp))
    code = WORK / week / f"Compression_{target}" / subm
    log = f"logs/w07r1_decompress_{label}.log"
    r = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path {comp} "
                   f"--output_path {out}", log, cwd=code, sample_gpu=False)
    if r["rc"] != 0:
        # Fall back to that submission's own pinned environment.
        print(f"{label}: Week07 venv failed, trying the submission's own `uv sync`")
        tail(log, 15)
        sh(f"{UV_ENV} uv sync --python 3.12", cwd=code, check=True)
        r = run_logged(f"{code}/.venv/bin/python decompress.py --model_name Qwen-3.5-4B "
                       f"--checkpoint_path {comp} --output_path {out}", log, cwd=code,
                       sample_gpu=False)
    tail(log, 6)
    assert r["rc"] == 0, f"{label}: decompress failed, see {log}"
    if not KEEP_COMPRESSED:
        shutil.rmtree(comp, ignore_errors=True)
    return out


MODELS = {}
for _label in CANDS:
    MODELS[_label] = restored(_label)
    sh("df -h $HOME | tail -1", quiet=False)
print(json.dumps({_k: str(_v) for _k, _v in MODELS.items()}, indent=1))

# ---------------------------------------------------------------- cell 5: check notebook 1A's dev traces, free GPU
# Notebook 1A must have finished (at least its cell 6, and cell 10 stopped its
# vLLM server): this notebook wants the whole card. The dev traces are read
# from this disk if 1A left them here, otherwise downloaded from the HF traces
# repo (they are gitignored, so `git pull` never brings them).
DEV_FILES = [WORK / "results" / f"w07t_base_dev_s{_i}of2.json" for _i in range(2)]
for _f in DEV_FILES:
    if not _f.exists():
        from huggingface_hub import hf_hub_download
        print(f"{_f.name} not on disk - downloading from {TRACES_REPO}")
        _got = hf_hub_download(TRACES_REPO, f"{TRACES_DIR}/{_f.name}", repo_type="dataset",
                               token=os.environ["HF_TOKEN"])
        shutil.copy(_got, _f)
    assert _f.exists(), f"{_f.name} missing - run notebook 1A (cell 6) first"
    _s = json.loads(_f.read_text())["summary"]
    assert _s.get("complete"), f"{_f.name} incomplete ({_s['n']} records) - rerun 1A cell 6"
    print(f"{_f.name}: {_s['n']} records, accuracy {_s['accuracy']:.3f}")
sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true")
time.sleep(5)
_used = int(sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
               quiet=True).strip().splitlines()[0])
print(f"GPU memory in use before the proxy: {_used / 1024:.1f} GiB")
assert _used < 4096, "something still holds the GPU (a vLLM server?) - stop it first"

# ---------------------------------------------------------------- cell 6: prepare
# One completed base trace per dev problem (the lowest seed that finished),
# rendered exactly as calibration renders traces. Problems the base model never
# finishes are necessarily absent: the proxy measures drift on what base does.
SEQS = ART / "w07r1_proxy_seqs.pt"
_r = run_logged(f"{SPY} evaluation/proxy_kl.py prepare --results {' '.join(map(str, DEV_FILES))} "
                f"--pools data/pools/dev_eval.jsonl --tokenizer Qwen/Qwen3.5-4B --per_problem 1 "
                f"--token_budget 1600000 --out {SEQS}", "logs/w07r1_proxy_prepare.log",
                env=PROXY_ENV, sample_gpu=False)
tail("logs/w07r1_proxy_prepare.log", 5)
assert _r["rc"] == 0, "prepare failed"

# ---------------------------------------------------------------- cell 7: base pass
# Caches base's top-64 log-probs at every completion position (~0.5 GB, in
# artifacts/), and with the usage keep set measures: how often a dropped token
# is in base's top-20 / inside top_p 0.95, the dropped probability mass, and
# whether each fill vector's logit ever reaches the 20th-ranked kept logit.
CACHE = ART / "w07r1_proxy_base.pt"
BASE_RUN = run_logged(f"{SPY} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B "
                      f"--seqs {SEQS} --out {CACHE} --keep_ids {KEEP_IDS} "
                      f"--report results/w07p_run1_vocab_base_usage.json",
                      "logs/w07r1_proxy_base.log", env=PROXY_ENV)
tail("logs/w07r1_proxy_base.log", 30)
assert BASE_RUN["rc"] == 0, "base pass failed"

# ---------------------------------------------------------------- cell 8: candidates
# All six old checkpoints against the base cache. Resumes: a model already in
# the output file is skipped.
_specs = " ".join(f"--model {_l}={_p}" for _l, _p in MODELS.items())
CAND_RUN = run_logged(f"{SPY} evaluation/proxy_kl.py cand --cache {CACHE} {_specs} "
                      f"--out results/w07p_run1_models.json --resume",
                      "logs/w07r1_proxy_cand.log", env=PROXY_ENV)
tail("logs/w07r1_proxy_cand.log", 12)
assert CAND_RUN["rc"] == 0, "candidate pass failed"

# ---------------------------------------------------------------- cell 9: vocabulary pruning, simulated on base
# The base model with every dropped row replaced by one fill vector, in memory,
# exactly what decompressing a pruned checkpoint would give (input embeddings
# included: the head is tied). KL to base = the whole cost of pruning;
# fill_in_top20 must be 0 for the fill to be safe under the graders' top_k=20.
PRUNE_RUNS = {}
for _fill in ("zero", "mean_dropped", "neg_mean_hidden"):
    PRUNE_RUNS[_fill] = run_logged(
        f"{SPY} evaluation/proxy_kl.py cand --cache {CACHE} "
        f"--model base_usage_{_fill}=Qwen/Qwen3.5-4B --keep_ids {KEEP_IDS} --prune_fill {_fill} "
        f"--out results/w07p_run1_vocab_prune.json --resume",
        f"logs/w07r1_proxy_prune_{_fill}.log", env=PROXY_ENV)
    tail(f"logs/w07r1_proxy_prune_{_fill}.log", 3)

# ---------------------------------------------------------------- cell 10: report
# SEND THIS BLOCK BACK.
_models = json.load(open("results/w07p_run1_models.json"))["models"]
_w06 = {}
if Path("results/w06_analysis.json").exists():          # 322-question accuracies (Week06)
    _w06 = {_k: _v["accuracy"] for _k, _v in
            json.load(open("results/w06_analysis.json"))["metrics"].items()}
print(f"{'model':<12}{'board':>6}{'acc322':>8}{'KL':>9}{'KLlast':>9}{'NLLgap':>9}{'agree':>7}"
      f"{'lq</t>':>8}{'lp</t>':>8}{'q_win':>9}{'p_win':>9}")
for _l, _m in _models.items():
    _s = _m["summary"]
    _b = LEADERBOARD.get(_l)
    _a = _w06.get(_l)
    print(f"{_l:<12}{(f'{_b:.2f}' if _b is not None else '-'):>6}"
          f"{(f'{_a:.3f}' if _a is not None else '-'):>8}{_s['kl']:>9.4f}{_s['kl_last256']:>9.4f}"
          f"{_s['nll_gap']:>9.4f}{_s['agree']:>7.3f}{(_s['lq_think_end'] or 0):>8.2f}"
          f"{(_s['lp_think_end'] or 0):>8.2f}{(_s['q_think_end_window'] or 0):>9.5f}"
          f"{(_s['p_think_end_window'] or 0):>9.5f}")


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def spearman(xs, ys):
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


_known = [_l for _l in _models if LEADERBOARD.get(_l) is not None]
for _metric in ("kl", "kl_last256", "nll_gap"):
    _rho = spearman([-_models[_l]["summary"][_metric] for _l in _known],
                    [LEADERBOARD[_l] for _l in _known])
    print(f"Spearman(-{_metric}, leaderboard) over {len(_known)} models: {_rho:+.2f}")
_acc = [_l for _l in _models if _l in _w06]
if len(_acc) >= 3:
    print(f"Spearman(-kl, 322-question accuracy) over {len(_acc)} models: "
          f"{spearman([-_models[_l]['summary']['kl'] for _l in _acc], [_w06[_l] for _l in _acc]):+.2f}")
# Gate 1 passes if lower KL means a better leaderboard score on these models
# (rho near +1). With 4 points rho is coarse: also check that the ORDER is
# right, W04 < S01_20 < W05 < S01_40 on the board.

print("\nvocabulary pruning (usage keep set), base model:")
print(json.dumps(json.load(open("results/w07p_run1_vocab_base_usage.json")), indent=1))
if Path("results/w07p_run1_vocab_prune.json").exists():
    for _l, _m in json.load(open("results/w07p_run1_vocab_prune.json"))["models"].items():
        _s = _m["summary"]
        print(f"  {_l:<28} KL {_s['kl']:.5f}  NLLgap {_s['nll_gap']:+.5f}  agree {_s['agree']:.4f}  "
              f"fill_in_top20 {_s.get('fill_in_top20')}  pruning {_m['pruning']}")
print("\nrun times:", {"base": BASE_RUN, "cands": CAND_RUN,
                       **{f"prune_{_k}": _v for _k, _v in PRUNE_RUNS.items()}})

# ---------------------------------------------------------------- cell 11: what to commit
# You commit and push. Commit:
#   23B1225/results/w07p_run1_models.json
#   23B1225/results/w07p_run1_vocab_base_usage.json
#   23B1225/results/w07p_run1_vocab_prune.json
#   23B1225/logs/w07r1_proxy_*.log, logs/w07r1_decompress_*.log
# Do NOT commit artifacts/ (restored models, the base cache) - never `git add -A`.
# Keep artifacts/w07r1_proxy_base.pt and w07r1_proxy_seqs.pt on this disk: Run 2
# scores its candidates against the same cache.
sh("git status --porcelain -- results logs | head -40", cwd=WORK)
