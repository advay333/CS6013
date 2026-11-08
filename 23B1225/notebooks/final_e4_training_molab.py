# MoLab runbook - CS6013 final phase, E4 (training feasibility) + P0.7 (harness check).
#
# WHY: every termination method (M-A1 concise SFT, M-A2 recovery, M-A5) and all
# 10% training (M-E1) needs fine-tuning, which we have never done. Before planning
# any of it we need, on THIS GPU (RTX PRO 6000, 96 GB): tokens/s and peak memory of
# LoRA vs full fine-tuning at 8K / 16K / 32K context, the cost of KL vs SFT and of
# QAT, and proof that the whole chain works on the real model - data selection ->
# training -> checkpoint to HF -> resume -> merge -> the graders' vLLM serves it.
# These numbers turn the M-A / M-E items into hour estimates (FINAL_PLAN.md E4).
#
# What runs:
#   * a benchmark grid (synthetic sequences of exactly L tokens; speed does not
#     depend on token values): LoRA r16 at 8/16/32K, r64, MLP-only, SFT+KL, full
#     fine-tune (fp32 master) at 8/16/32K, full with bf16 master, full + QAT int3,
#     and LoRA without gradient checkpointing. OOM is a result, not a failure.
#   * a PILOT M-A1 run on real data: LoRA r32 SFT for 60 steps (~8M tokens) on the
#     base model's own SHORTEST CORRECT solutions (<= 16K tokens; Week07 train/dev
#     traces + P0.2 HMMT traces; the 35 holdout problems excluded), with
#     teacher-forced CE on holdout solutions every 20 steps. Checkpoints go to a
#     private HF repo; the cell resumes if the session dies.
#   * merge into a full checkpoint, serve it with the graders' vLLM line, and
#     generate the 35 holdout problems x 2 seeds - compared, paired, with base's
#     P0.2 samples on the same problems and seeds. A smoke signal for M-A1
#     (truncation/length should drop; 70 samples is NOT a decision), and the proof
#     that a trained checkpoint is a valid model directory.
#
#   1   helpers
#   2   repo + HF
#   3   training venv (torch 2.11 cu129, transformers 5.16.1, flash-linear-attention)
#   4   base model + graders' venv (for vLLM)
#   5   harness sanity on the real model (2K tokens, 3 steps)               ~3 min
#   6   E4 benchmark grid                                                   ~40 min
#   7   SFT data: shortest correct traces; holdout eval set                 ~3 min
#   8   pilot LoRA SFT, 60 steps (resumes)                                  ~30-60 min
#   9   merge; serve; holdout x 2 seeds vs base                             ~25 min
#   10  report + upload                              <- SEND BACK the printed report
#   11  what to commit
#
# Needs HF_TOKEN (write) in a scratch cell, never in this file.
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sh(cmd, cwd=None, check=False, quiet=False, env=None, timeout=None):
    """Run a shell command; print output. marimo has no ! magic."""
    print(f"$ {cmd}")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, env=env, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) \
            else (e.stdout or ""), -9
    if not quiet:
        print(out)
    print(f"(exit {rc}, {time.time() - t0:.0f}s)")
    if check and rc != 0:
        raise RuntimeError(f"exit {rc}: {cmd}")
    return out


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo + HF
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
sh("git log -1 --oneline", cwd=REPO)
for _f in ("training/train.py", "training/merge.py", "training/build_sft.py",
           "tests/test_training.py", "data/pools/final/hmmt_eval.jsonl"):
    assert (WORK / _f).exists(), f"{_f} missing - push the E4/P0.7 commit first"

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"
HF = HfApi(token=os.environ["HF_TOKEN"])
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRAIN_REPO = "advay333/23B1225-cs6013-train"       # PRIVATE model repo, created by train.py
TRACES_DIR = "final_e4"

# ---------------------------------------------------------------- cell 3: training venv
# A separate venv: the graders' versions of torch / transformers (cu129 wheels run
# on the CUDA 13 driver) plus flash-linear-attention, the Triton kernels that
# transformers uses for the Gated DeltaNet layers when the `fla` package is
# importable. Without it, training runs a slow pure-torch path (still correct;
# the benchmark records which path ran). causal-conv1d needs nvcc (absent): the
# torch conv path is used, which is cheap.
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
TV = Path.home() / "venv_train"
TPY = str(TV / "bin" / "python")
if not Path(TPY).exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"{UV_ENV} uv venv --python 3.12 {TV}", check=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --index-strategy unsafe-best-match "
       "--extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0 "
       "transformers==5.16.1 accelerate==1.14.0 safetensors==0.8.0 huggingface-hub==1.29.0 "
       "tokenizers==0.23.1 numpy==2.2.6 pyyaml einops", check=True, quiet=True)
    # --no-deps: fla must not replace the pinned torch / transformers.
    # Since fla 0.3 the `fla` module lives in `fla-core`; --no-deps alone skipped it, so
    # E4 (2026-11-08) ran without fla. Install both explicitly (triton comes with torch).
    sh(f"{UV_ENV} uv pip install --python {TPY} --no-deps fla-core flash-linear-attention",
       quiet=True)
sh(f"{TPY} -c \"import torch, transformers; print(torch.__version__, torch.version.cuda, "
   f"transformers.__version__, torch.cuda.get_device_name(0))\"", check=True)
# fla smoke: forward + backward of the chunked gated delta rule on the GPU.
_fla = sh(f"{TPY} - <<'EOF'\n"
          "import torch\n"
          "from fla.ops.gated_delta_rule import chunk_gated_delta_rule as f\n"
          "B,T,H,K,V=1,1024,4,128,128\n"
          "q,k=[torch.randn(B,T,H,K,device='cuda',dtype=torch.bfloat16,requires_grad=True) for _ in range(2)]\n"
          "v=torch.randn(B,T,H,V,device='cuda',dtype=torch.bfloat16,requires_grad=True)\n"
          "g=(-torch.rand(B,T,H,device='cuda')).requires_grad_()\n"
          "b=torch.rand(B,T,H,device='cuda',dtype=torch.bfloat16).requires_grad_()\n"
          "o,_=f(q,k,v,g,b,use_qk_l2norm_in_kernel=True)\n"
          "o.float().sum().backward(); print('FLA_OK', o.shape)\n"
          "EOF")
FLA_OK = "FLA_OK" in _fla
if not FLA_OK:
    print("fla smoke output (why it failed):\n", "\n".join(_fla.splitlines()[-15:]))
    print("flash-linear-attention unusable here -> uninstalling it; training uses the torch path")
    sh(f"{UV_ENV} uv pip uninstall --python {TPY} flash-linear-attention fla-core")
sh(f"{TPY} -c \"import importlib.metadata as m; print('fla', m.version('flash-linear-attention'))\"")

# ---------------------------------------------------------------- cell 4: base model + graders' venv
BASE = snapshot_download("Qwen/Qwen3.5-4B")          # full snapshot (processor configs too)
print("base:", BASE)
import requests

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


def kill_stale():
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(model, port=8000, log="logs/fin_e4_vllm.log", gpu_util=0.90,
                       max_num_seqs=96, wait_s=1800):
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


# ---------------------------------------------------------------- cell 5: harness sanity
# The unit tests on CPU (tiny model), then 3 real steps at 2K tokens on the GPU.
kill_stale()
sh(f"PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 {TPY} tests/test_training.py 2>&1 | "
   "grep -E 'FAIL|ALL PASS|Traceback|Error' | tail -5")
sh(f"{TPY} training/train.py --model {BASE} --mode lora --lora_rank 16 --bench_len 2048 "
   f"--bench_steps 3 --bench_warmup 1 --bench_out results/fin_e4_sanity.json --bench_name sanity "
   f"2>&1 | tail -4", check=True)
print(json.loads(Path("results/fin_e4_sanity.json").read_text())["sanity"]["kernels"])

# ---------------------------------------------------------------- cell 6: E4 benchmark grid
# Each config is its own process (clean memory); finished configs are skipped on a
# rerun. tok/s = all tokens of the sequence (forward + backward), after 2 warm-up
# steps; peak = torch max_memory_allocated.
BENCH = Path("results/fin_e4_bench.json")
GRID = [
    ("lora_r16_8k", "--mode lora --lora_rank 16 --bench_len 8192"),
    ("lora_r16_16k", "--mode lora --lora_rank 16 --bench_len 16384"),
    ("lora_r16_32k", "--mode lora --lora_rank 16 --bench_len 32768"),
    ("lora_r64_16k", "--mode lora --lora_rank 64 --bench_len 16384"),
    ("lora_r32_mlp_16k", "--mode lora --lora_rank 32 --families mlp --bench_len 16384"),
    ("lora_r32_sftkl_16k", "--mode lora --lora_rank 32 --loss sft+kl --bench_len 16384"),
    ("full_8k", "--mode full --bench_len 8192"),
    ("full_16k", "--mode full --bench_len 16384"),
    ("full_32k", "--mode full --bench_len 32768"),
    ("full_bf16master_16k", "--mode full --full_master bf16 --bench_len 16384"),
    ("full_qat3_16k", "--mode full --qat_bits 3 --qat_group 128 --bench_len 16384"),
    ("lora_r16_8k_nockpt", "--mode lora --lora_rank 16 --no_grad_ckpt --bench_len 8192"),
]
for _name, _extra in GRID:
    _have = json.loads(BENCH.read_text()) if BENCH.exists() else {}
    if _name in _have:
        print(f"{_name}: done")
        continue
    _log = f"logs/fin_e4_bench_{_name}.log"
    _cmd = (f"{TPY} training/train.py --model {BASE} {_extra} --bench_steps 5 --bench_warmup 2 "
            f"--bench_out {BENCH} --bench_name {_name} > {_log} 2>&1")
    sh(_cmd, timeout=1800)
    _have = json.loads(BENCH.read_text()) if BENCH.exists() else {}
    if _name not in _have:                       # crashed (not a caught OOM): record why
        _have[_name] = {"error": "process failed", "log_tail":
                        open(_log, errors="replace").read().splitlines()[-6:]}
        BENCH.write_text(json.dumps(_have, indent=1))
    tail(_log, 3)
E4 = json.loads(BENCH.read_text())
print(f"\n{'config':<22}{'tok/s':>8}{'h/10M':>8}{'peak GiB':>10}  note")
for _name, _ in GRID:
    _r = E4.get(_name, {})
    print(f"{_name:<22}{_r.get('tok_s', '-'):>8}{_r.get('hours_per_10M_tokens', '-'):>8}"
          f"{_r.get('peak_gib', '-'):>10}  " + ("OOM" if _r.get("oom") else _r.get("error", "")))
print("fla kernels used:", {_n: _r.get("kernels", {}).get("fla") for _n, _r in E4.items()})

# ---------------------------------------------------------------- cell 7: SFT data
# Every base trace we have: Week07 Run 1 (dev 8 samples, train tiers 1 sample) and
# P0.2 (HMMT pool, 8 samples). Shortest correct finished solution per problem,
# <= 16K completion tokens; holdout problems excluded (by qid and text). The eval
# set: holdout problems' shortest correct solutions (<= 32K), never trained on.
_files = [f for f in HF.list_repo_files(TRACES_REPO, repo_type="dataset")
          if (f.startswith("week07_run1/w07t_base_") or f == "final_p02/fint_base_hmmt.json")
          and f.endswith(".json")]
print("trace files:", _files)
TRACE_PATHS = []
for _f in _files:
    _local = Path("results") / Path(_f).name
    TRACE_PATHS.append(str(_local) if _local.exists() else hf_hub_download(TRACES_REPO, _f,
                                                                           repo_type="dataset"))
_pools = "data/pools/final/hmmt_eval.jsonl data/pools/train.jsonl data/pools/dev_eval.jsonl"
SFT = "artifacts/fin_e4_sft.pt"
EVAL = "artifacts/fin_e4_eval.pt"
sh(f"{TPY} training/build_sft.py --results {' '.join(TRACE_PATHS)} --pools {_pools} "
   f"--tokenizer {BASE} --policy shortest --per_problem 1 --max_completion 16000 --out {SFT}",
   check=True)
sh(f"{TPY} training/build_sft.py --results {' '.join(TRACE_PATHS)} --pools {_pools} "
   f"--tokenizer {BASE} --holdout_only --policy shortest --max_completion 32000 --out {EVAL}",
   check=True)
import shutil

for _p in (SFT, EVAL):
    shutil.copy(Path(_p).with_suffix(".manifest.json"),
                Path("results") / Path(_p).with_suffix(".manifest.json").name)

# ---------------------------------------------------------------- cell 8: pilot LoRA SFT
# 60 steps x 131K tokens (~8M tokens). Checkpoint every 20 steps to the private HF
# repo; RERUN THIS CELL to resume if the session dies (--resume finds the local or
# hub checkpoint). --time_limit_min stops cleanly with a checkpoint.
kill_stale()
PILOT = "e4_pilot"
PILOT_DIR = Path("artifacts/train") / PILOT
_log = f"logs/fin_e4_{PILOT}.log"
_cmd = (f"{TPY} training/train.py --model {BASE} --seqs {SFT} --eval_seqs {EVAL} --eval_every 20 "
        f"--mode lora --lora_rank 32 --loss sft --lr 1e-4 --warmup 6 --tokens_per_step 131072 "
        f"--max_steps 60 --max_len 17000 --save_every 20 --out_dir {PILOT_DIR} --run {PILOT} "
        f"--hub_repo {TRAIN_REPO} --resume --time_limit_min 150")
print(f"$ {_cmd}\n  (log: {_log})")
_t0 = time.time()
with open(_log, "a") as _f:
    PILOT_RC = subprocess.run(_cmd, shell=True, stdout=_f, stderr=subprocess.STDOUT).returncode
PILOT_MIN = round((time.time() - _t0) / 60, 1)
tail(_log, 12)
print(f"exit {PILOT_RC}, {PILOT_MIN} min" + ("" if (PILOT_DIR / "final").exists()
                                             else "  -> not finished: rerun this cell to resume"))

# ---------------------------------------------------------------- cell 9: merge; serve; holdout x 2
MERGED = Path("artifacts/merged") / PILOT
sh(f"{TPY} training/merge.py --base {BASE} --trained {PILOT_DIR / 'final'} --out {MERGED} "
   f"--manifest results/fin_e4_merge.json", check=True)
_pool = [json.loads(_l) for _l in Path("data/pools/final/hmmt_eval.jsonl").read_text(
    encoding="utf-8").splitlines() if _l.strip()]
HOLD = "artifacts/fin_e4_holdout.jsonl"
Path(HOLD).write_text("".join(json.dumps(_r, ensure_ascii=False) + "\n"
                              for _r in _pool if _r["holdout"]), encoding="utf-8")
SMOKE = "results/fint_e4_pilot_holdout.json"
SERVER = serve_like_graders(MERGED)
assert SERVER is not None, "vLLM could not serve the merged checkpoint - read logs/fin_e4_vllm.log"
_log = "logs/fin_e4_traces_pilot.log"
with open(_log, "a") as _f:
    SMOKE_RC = subprocess.run(f"{GPY} tools/generate_traces.py --dataset {HOLD} --samples 2 "
                              f"--concurrency 96 --label e4_pilot --output {SMOKE}", shell=True,
                              stdout=_f, stderr=subprocess.STDOUT).returncode
stop_server(SERVER)
tail(_log, 5)

# ---------------------------------------------------------------- cell 10: report + upload
# SEND THE PRINTED REPORT BACK.
_base_p = Path("results/fint_base_hmmt.json")
if not _base_p.exists():
    _base_p = Path(hf_hub_download(TRACES_REPO, "final_p02/fint_base_hmmt.json", repo_type="dataset"))
_base = {(r["qid"], r["sample"]): r for r in json.loads(_base_p.read_text(encoding="utf-8"))["records"]}
_pil = {(r["qid"], r["sample"]): r for r in json.loads(Path(SMOKE).read_text(encoding="utf-8"))["records"]
        if not r.get("skipped")}
_keys = sorted(k for k in _pil if k in _base)


def _blk(recs):
    n = len(recs) or 1
    return {"n": len(recs), "accuracy": round(sum(bool(r["correct"]) for r in recs) / n, 3),
            "truncation": round(sum(bool(r["truncated"]) for r in recs) / n, 3),
            "mean_tokens": round(sum(r["completion_tokens"] for r in recs) / n)}


_wins = sum(bool(_pil[k]["correct"]) and not _base[k]["correct"] for k in _keys)
_losses = sum(bool(_base[k]["correct"]) and not _pil[k]["correct"] for k in _keys)
_hist = [json.loads(_l) for _l in (PILOT_DIR / "log.jsonl").read_text().splitlines() if _l.strip()]
_steps = [h for h in _hist if "ce" in h]
REPORT = {
    "bench": {k: {x: v.get(x) for x in ("tok_s", "hours_per_10M_tokens", "peak_gib", "oom", "error")}
              | {"fla": v.get("kernels", {}).get("fla")} for k, v in E4.items()},
    "sft_data": json.loads(Path("results/fin_e4_sft.manifest.json").read_text()),
    "eval_data": {k: v for k, v in json.loads(Path("results/fin_e4_eval.manifest.json").read_text()).items()
                  if k in ("traces", "problems", "completion_tokens")},
    "pilot": {"steps": len(_steps), "minutes_this_session": PILOT_MIN,
              "ce_first5": [round(h["ce"], 4) for h in _steps[:5]],
              "ce_last5": [round(h["ce"], 4) for h in _steps[-5:]],
              "eval_ce": {h["step"]: h["eval_ce"] for h in _hist if "eval_ce" in h},
              "tok_s_median": sorted(h["tok_s"] for h in _steps)[len(_steps) // 2] if _steps else None,
              "peak_gib_max": max((h["peak_gib"] or 0) for h in _steps) if _steps else None},
    "merge": json.loads(Path("results/fin_e4_merge.json").read_text()),
    "holdout_smoke": {"paired_samples": len(_keys), "pilot": _blk([_pil[k] for k in _keys]),
                      "base_same_seeds": _blk([_base[k] for k in _keys]),
                      "pilot_only_correct": _wins, "base_only_correct": _losses,
                      "note": "35 holdout problems x seeds 42,43; never trained on; noise ~ +/-0.08"},
}
Path("results/fin_e4.json").write_text(json.dumps(REPORT, indent=1))
print(json.dumps({k: REPORT[k] for k in ("bench", "pilot", "holdout_smoke")}, indent=1))
print("sft data:", {k: REPORT["sft_data"][k] for k in ("traces", "problems", "completion_tokens",
                                                        "completion_len_median", "by_source")})
print("merge:", REPORT["merge"]["keys_changed"], REPORT["merge"]["relative_change_by_family"])
HF.upload_file(path_or_fileobj=SMOKE, path_in_repo=f"{TRACES_DIR}/{Path(SMOKE).name}",
               repo_id=TRACES_REPO, repo_type="dataset", commit_message="final E4 pilot holdout x2")
print("adapter + checkpoints:", [f for f in HF.list_repo_files(TRAIN_REPO) if f.startswith(PILOT)])

# ---------------------------------------------------------------- cell 11: what to commit
# git add 23B1225/results/fin_e4.json 23B1225/results/fin_e4_bench.json \
#         23B1225/results/fin_e4_sanity.json 23B1225/results/fin_e4_merge.json \
#         23B1225/results/fin_e4_sft.manifest.json 23B1225/results/fin_e4_eval.manifest.json \
#         23B1225/logs/fin_e4_*.log
# NOT artifacts/ (data .pt, adapters, merged checkpoint) and NOT results/fint_* (on HF).
sh("git status --short", cwd=REPO)
