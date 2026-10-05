# MoLab runbook - CS6013 Week 07, RUN 4: the measurements the Week07 analysis is missing.
#
# WHY (EXPERIMENT_LOG 2026-10-05): every gain we report was measured between
# builds that differ in MORE than one thing (calibration, week, recipe), and
# Track 1's only accuracy numbers (Run 3G on the submissions) are not held out
# because the submissions calibrated on dev traces. Three parts, one account,
# run in order:
#
#   A  TECHNIQUE LADDER at 20%, everything else fixed: flat int3 recipe
#      (w3g128_flat), calibration C (64 x full-length train traces, the
#      pinned train-only pool), unpruned vocabulary. Proxy only.
#        L0_rtn      round-to-nearest
#        L1_gptq     GPTQv2 kernel with alpha = 0 (= GPTQ), no AWQ
#        L2_gptqv2   GPTQv2 (alpha 0.25), no AWQ
#      The rest of the ladder already exists on the SAME 88 traces and base
#      cache: + AWQ = Run 2B's C, + pruning/int4 embedding = 3B's C2,
#      + allocation = 3B's C1, + entropy coding (Track 1) = part B.
#   B  TRACK 1 HELD-OUT TWIN: Submission02's recipe (a20t1_rans) and code
#      (rANS on), calibration C train-only - i.e. 3E's build WITHOUT the dev
#      traces. Proxy + dev generation (2 seeds), paired with base and with
#      3C's C1: the clean Track 1 vs Track 2 accuracy comparison.
#   C  GPTQ int2 CODE ENTROPY from Run 3F's 10% artifact (CPU, minutes): the
#      int2 point of the entropy-by-width data, and the number Week08's 10%
#      Track 1 needs for a safe size margin.
#
# Time: base proxy cache ~10 min if absent; A ~5 + 2 x 25 min compress,
# ~15 min decompress, ~15 min proxy; B ~25 + 5 + 5 + ~70 min; C ~5 min.
# ~3.3 h. Disk: ~12 GB per build; A's restored models are deleted after their
# proxy pass unless KEEP_LADDER. No token needed (HF_TOKEN optional, only to
# upload B's traces).
#
#   1   helpers
#   2   repo + the pinned train-only calibration
#   3   environments: submission venvs (S01 = Track 2 code, S02 = Track 1 code), graders' venv
#   4   base proxy cache (reuse or rebuild, identical to Run 1B)
#   5   C: int2 entropy of Run 3F's artifact
#   6   A: ladder builds + proxy
#   7   B: Track 1 twin build + proxy
#   8   B: dev generation
#   9   report                                               <- SEND BACK
#   10  upload traces (optional); what to commit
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


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv")


def sign_test(better, worse):
    """Two-sided exact binomial p for a paired better/worse count (ties dropped)."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")      # ~40 GB free recommended

# ---------------------------------------------------------------- cell 2: repo + calibration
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
if "HF_TOKEN" in globals():       # optional (cell 10); never in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
CALIB = json.loads(Path("results/w07r3_calib.json").read_text())
CALIB_SPEC = CALIB["spec_research"]           # train-only: dev stays held out
print("calibration:", CALIB_SPEC)
RUNLOG = WORK / "results" / "w07r4_runs.json"
RUNS = json.loads(RUNLOG.read_text()) if RUNLOG.exists() else {}

# ---------------------------------------------------------------- cell 3: environments
import requests  # noqa: E402

UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
S01 = WORK / "Week07" / "Compression_20" / "Submission01"   # Track 2 code (ladder)
S02 = WORK / "Week07" / "Compression_20" / "Submission02"   # Track 1 code (rANS)
S10 = WORK / "Week07" / "Compression_10" / "Submission01"   # 10% code (entropy of 3F)
sh(f"{sys.executable} -m pip install -q -U uv")
SPY = {}
for _name, _sub in (("S01", S01), ("S02", S02), ("S10", S10)):
    if not (_sub / ".venv" / "bin" / "python").exists():
        sh(f"{UV_ENV} uv sync --python 3.12", cwd=_sub, check=True)
    # A sync in a lock-free folder writes uv.lock; Week07 ships none.
    if (_sub / "uv.lock").exists() and subprocess.run(
            f"git ls-files --error-unmatch {_sub / 'uv.lock'}", shell=True, cwd=REPO,
            capture_output=True).returncode != 0:
        (_sub / "uv.lock").unlink()
    SPY[_name] = str(_sub / ".venv" / "bin" / "python")
PROXY_ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    sh(f"{UV_ENV} uv python install 3.12", check=True)
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}",
           check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
if not CU13:
    # A venv without the CUDA 13 runtime is an incomplete sync: sync again.
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
    CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"


def kill_stale():
    """Stale engines hold VRAM and the next server then fails to allocate."""
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(python, model, extra_env, log, port=8000, gpu_util=0.90,
                       max_num_seqs=96, wait_s=1800):
    """The graders' eval.sh launch line; only the memory knobs differ."""
    cmd = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
           "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
           "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")   # FlashInfer JIT needs nvcc
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    env.update(extra_env)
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


# ---------------------------------------------------------------- cell 4: base proxy cache
CACHE = ART / "w07r1_proxy_base.pt"
SEQS = ART / "w07r1_proxy_seqs.pt"
TRACES_REPO = "advay333/23B1225-cs6013-traces"


def fetch(remote_dir, name):
    """A trace file: this disk if present, else the public traces repo."""
    from huggingface_hub import hf_hub_download
    f = WORK / "results" / name
    if not f.exists():
        shutil.copy(hf_hub_download(TRACES_REPO, f"{remote_dir}/{name}", repo_type="dataset"), f)
    return str(f)


if not CACHE.exists():
    _dev = [fetch("week07_run1", f"w07t_base_dev_s{_i}of2.json") for _i in range(2)]
    _r = run_logged(f"{SPY['S01']} evaluation/proxy_kl.py prepare --results {' '.join(_dev)} "
                    f"--pools data/pools/dev_eval.jsonl --tokenizer Qwen/Qwen3.5-4B "
                    f"--per_problem 1 --token_budget 2000000 --out {SEQS}",
                    "logs/w07r4_prepare.log", env=PROXY_ENV, sample_gpu=False)
    assert _r["rc"] == 0, "prepare failed"
    _r = run_logged(f"{SPY['S01']} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B "
                    f"--seqs {SEQS} --out {CACHE}", "logs/w07r4_base.log", env=PROXY_ENV)
    assert _r["rc"] == 0, "base pass failed"
print("base cache:", CACHE, CACHE.stat().st_size // 2 ** 20, "MB")

# ---------------------------------------------------------------- cell 5: C - int2 entropy (3F)
# Run 3F's 10% artifact: this disk, else its public HF repo. code_entropy skips
# ternary entries and measures the GPTQ int2 codes (18 tensors + embedding).
F_COMP = ART / "w07r3f_final10" / "compressed"
if not (F_COMP / "compression_config.json").exists():
    from huggingface_hub import snapshot_download
    F_COMP = ART / "w07r4_3f" / "compressed"
    snapshot_download("advay333/23B1225-Week07-Compression10-Submission01",
                      local_dir=str(F_COMP), token=False)
sh(f"{SPY['S10']} tools/code_entropy.py --checkpoint {F_COMP} --code {S10} "
   f"--out results/w07e_run4_3f_int2_entropy.json", check=True)
ENT_10 = json.load(open("results/w07e_run4_3f_int2_entropy.json"))
print({_l: _d["entropy_per_code"] for _l, _d in ENT_10["by_label"].items()})


# ---------------------------------------------------------------- cell 6: A - the ladder
def build(name, py, sub, technique, cfg, extra=""):
    """compress (with a technique config) + decompress; records into RUNS. Resumable."""
    d = ART / f"w07r4_{name}"
    if (d / "restored" / "config.json").exists() and name in RUNS:
        print(f"{name}: built already")
        return d
    d.mkdir(parents=True, exist_ok=True)
    (d / "technique_config.json").write_text(json.dumps(cfg, indent=1))
    c = run_logged(f"{py} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                   f"--output_path {d}/compressed --technique {technique} "
                   f"--technique_config {d}/technique_config.json {extra}",
                   f"logs/w07r4_{name}_compress.log", cwd=sub)
    tail(f"logs/w07r4_{name}_compress.log", 6)
    assert c["rc"] == 0, f"{name}: compress failed"
    t = run_logged(f"{py} decompress.py --model_name Qwen-3.5-4B --checkpoint_path "
                   f"{d}/compressed --output_path {d}/restored",
                   f"logs/w07r4_{name}_decompress.log", cwd=sub, sample_gpu=False)
    assert t["rc"] == 0, f"{name}: decompress failed"
    meta = json.loads((d / "compressed" / "compression_config.json").read_text())
    RUNS[name] = {"technique": technique, "size_frac": meta["size"]["size_frac"],
                  "calibration": meta["technique"]["config"].get("calibration"),
                  "compress_min": c["minutes"], "peak_gib": c["peak_gib"],
                  "decompress_min": t["minutes"],
                  "summary": meta["diagnostics"].get("summary"),
                  "entropy_coding": meta["diagnostics"].get("entropy_coding")}
    RUNLOG.write_text(json.dumps(RUNS, indent=1))
    return d


_tech01 = S01 / "compression" / "techniques"
_v2 = json.loads((_tech01 / "gptqv2" / "default_config.json").read_text())
_flat = str(_tech01 / "gptqv2" / "recipes" / "w3g128_flat.json")
_calib = {"calibration": CALIB_SPEC, "calib_samples": 64, "calib_seqlen": 32768}
LADDER = {
    "L0_rtn": ("rtn", {"name": "rtn", "recipe": str(_tech01 / "rtn" / "recipes" / "w3g128_flat.json")}),
    "L1_gptq": ("gptqv2", {**_v2, **_calib, "recipe": _flat, "alpha": 0.0, "use_awq": False,
                           "compare_v1": False}),
    "L2_gptqv2": ("gptqv2", {**_v2, **_calib, "recipe": _flat, "alpha": 0.25, "use_awq": False,
                             "compare_v1": False}),
}
KEEP_LADDER = False               # True keeps the restored ladder models (~9 GB each)
for _name, (_tech, _cfg) in LADDER.items():
    # Resumable without rebuilding: a ladder model already scored is done even
    # though its restored copy was deleted after the proxy pass.
    _done = (json.load(open("results/w07p_run4.json"))["models"]
             if Path("results/w07p_run4.json").exists() else {})
    if _name in _done and _name in RUNS:
        print(f"{_name}: built and scored already")
        continue
    _d = build(_name, SPY["S01"], S01, _tech, _cfg)
    _r = run_logged(f"{SPY['S01']} evaluation/proxy_kl.py cand --cache {CACHE} "
                    f"--model {_name}={_d / 'restored'} --out results/w07p_run4.json --resume",
                    f"logs/w07r4_proxy.log", env=PROXY_ENV)
    assert _r["rc"] == 0, f"{_name}: proxy failed"
    if not KEEP_LADDER:
        shutil.rmtree(_d / "restored", ignore_errors=True)
print(json.dumps({_k: RUNS[_k]["size_frac"] for _k in LADDER}, indent=1))

# ---------------------------------------------------------------- cell 7: B - Track 1 twin
# Submission02's shipped config with ONLY the calibration swapped for the
# train-only pool: 3E's build minus the dev traces. Entropy coding on (S02's
# compress.py default).
_v2t1 = json.loads((S02 / "compression" / "techniques" / "gptqv2" / "default_config.json").read_text())
assert _v2t1["recipe"] == "recipes/a20t1_rans.json", _v2t1["recipe"]
T1_CFG = {**_v2t1, **_calib,
          "recipe": str(S02 / "compression" / "techniques" / "gptqv2" / _v2t1["recipe"])}
T1_DIR = build("T1_twin", SPY["S02"], S02, "gptqv2", T1_CFG)
assert RUNS["T1_twin"]["calibration"] == CALIB_SPEC
assert (RUNS["T1_twin"].get("entropy_coding") or {}).get("bytes_saved"), "T1 twin not entropy-coded"
_r = run_logged(f"{SPY['S02']} evaluation/proxy_kl.py cand --cache {CACHE} "
                f"--model T1_twin={T1_DIR / 'restored'} --out results/w07p_run4.json --resume",
                "logs/w07r4_proxy.log", env=PROXY_ENV)
assert _r["rc"] == 0, "T1 twin proxy failed"
print("T1 twin:", json.dumps({_k: RUNS["T1_twin"][_k] for _k in
                              ("size_frac", "compress_min", "decompress_min")}))

# ---------------------------------------------------------------- cell 8: B - dev generation
# 123 problems x seeds 42, 43, as Runs 3C/3G. Resumable: rerun the cell.
T1_OUT = "results/w07t_T1_twin_dev.json"          # gitignored: traces go to HF
if not (Path(T1_OUT).exists() and json.load(open(T1_OUT))["summary"]["complete"]):
    kill_stale()
    _server = serve_like_graders(GPY, T1_DIR / "restored", SERVER_ENV,
                                 log="logs/w07r4_T1_twin_vllm.log")
    assert _server is not None, "vLLM failed to serve the T1 twin; read logs/w07r4_T1_twin_vllm.log"
    _t0 = time.time()
    try:
        with open("logs/w07r4_T1_twin_traces.log", "a") as _f:
            _rc = subprocess.run(
                f"{GPY} tools/generate_traces.py --dataset data/pools/dev_eval.jsonl "
                f"--samples 2 --concurrency 96 --label T1_twin --output {T1_OUT}",
                shell=True, stdout=_f, stderr=subprocess.STDOUT).returncode
    finally:
        stop_server(_server)
    RUNS["T1_twin"]["generation_min"] = round((time.time() - _t0) / 60, 1)
    RUNLOG.write_text(json.dumps(RUNS, indent=1))
    tail("logs/w07r4_T1_twin_traces.log", 6)
    assert _rc == 0 and json.load(open(T1_OUT))["summary"]["complete"], \
        "generation incomplete - rerun this cell to resume"

# ---------------------------------------------------------------- cell 9: report
# SEND THIS BLOCK BACK.
_p4 = json.load(open("results/w07p_run4.json"))["models"]
_p2b = json.load(open("results/w07p_run2b_calib.json"))["models"]
_p3b = json.load(open("results/w07p_run3b.json"))["models"]
LADDER_ROWS = [  # (label, what changes vs the row above, proxy result)
    ("L0_rtn", "RTN, flat int3", _p4["L0_rtn"]),
    ("L1_gptq", "+ GPTQ (Hessian error feedback)", _p4["L1_gptq"]),
    ("L2_gptqv2", "+ asymmetric calibration (GPTQv2)", _p4["L2_gptqv2"]),
    ("C", "+ AWQ pre-scales  [Run 2B]", _p2b["C_new64xfull"]),
    ("C2_flat3", "+ pruned vocab, int4 embedding  [3B]", _p3b["C2_flat3"]),
    ("C1_alloc", "+ sensitivity allocation int3/int4  [3B]", _p3b["C1_alloc"]),
    ("T1_twin", "+ rANS entropy coding -> more int4  [Track 1]", _p4["T1_twin"]),
]
_size = {"L0_rtn": RUNS["L0_rtn"]["size_frac"], "L1_gptq": RUNS["L1_gptq"]["size_frac"],
         "L2_gptqv2": RUNS["L2_gptqv2"]["size_frac"], "C": 0.19368,
         "C2_flat3": 0.17337, "C1_alloc": 0.19519, "T1_twin": RUNS["T1_twin"]["size_frac"]}


def _wkl(m):
    per = m["per_trace"]
    return sum(p["kl"] * p["tokens"] for p in per.values()) / sum(p["tokens"] for p in per.values())


def _paired(a, b, key):
    pa, pb = a["per_trace"], b["per_trace"]
    common = [k for k in pa if k in pb and pa[k].get(key) is not None and pb[k].get(key) is not None]
    sgn = -1 if key == "kl" else 1
    return (sum(sgn * (pb[k][key] - pa[k][key]) > 0 for k in common),
            sum(sgn * (pb[k][key] - pa[k][key]) < 0 for k in common), len(common))


print(f"{'step':<11}{'change':<48}{'size %':>8}{'KL':>9}{'lq</t>':>8}{'agree':>8}"
      f"   KL better/worse vs previous (p)")
_prev = None
for _lab, _what, _m in LADDER_ROWS:
    _cmp = ""
    if _prev is not None:
        _b, _w, _n = _paired(_prev, _m, "kl")
        _cmp = f"   {_b}/{_w} of {_n} (p {sign_test(_b, _w):.4f})"
    print(f"{_lab:<11}{_what:<48}{100 * _size[_lab]:>8.3f}{_wkl(_m):>9.5f}"
          f"{(_m['summary']['lq_think_end'] or 0):>8.3f}{_m['summary']['agree']:>8.4f}{_cmp}")
    _prev = _m
print("(base lq</t> = -0.82; size of C2 is LOWER: pruning frees 2 points it does not spend)\n")

_args = " ".join(f"--model base={fetch('week07_run1', f'w07t_base_dev_s{_i}of2.json')}"
                 for _i in range(2))
_c1 = fetch("week07_run3", "w07t_C1_alloc_dev.json")
sh(f"{GPY} evaluation/analyze_runs.py {_args} --model C1_alloc={_c1} "
   f"--model T1_twin={T1_OUT} --size T1_twin={RUNS['T1_twin']['size_frac']} "
   f"--ref base --samples 0,1 --out results/w07_run4_t1twin_vs_base", check=True)
sh(f"{GPY} evaluation/analyze_runs.py --model C1_alloc={_c1} --model T1_twin={T1_OUT} "
   f"--ref C1_alloc --samples 0,1 --out results/w07_run4_t1twin_vs_C1", check=True)
_g = json.load(open("results/w07_run4_t1twin_vs_C1.json"))["paired"]["T1_twin"]
print(f"T1 twin vs C1 (both held out): d {_g['delta_accuracy']:+.3f} "
      f"{[round(_x, 3) for _x in _g['delta_ci95']]} p {_g['p_sign_flip']:.3f}  "
      f"better/worse {_g['problems_better']}/{_g['problems_worse']}  "
      f"term {_g['loss_termination']:+.3f}  reas {_g['loss_reasoning']:+.3f}  "
      f"longer/shorter {_g['length_longer']}/{_g['length_shorter']}")
print("\nGPTQ int2 code entropy (3F):", {_l: _d["entropy_per_code"] for _l, _d in
                                         ENT_10["by_label"].items()})
print("runs:", json.dumps({_k: {_x: _v.get(_x) for _x in ("compress_min", "peak_gib",
                                                            "decompress_min", "generation_min")}
                          for _k, _v in RUNS.items()}, indent=1))

# ---------------------------------------------------------------- cell 10: upload / commit
DO_UPLOAD_TRACES = True
if DO_UPLOAD_TRACES and os.environ.get("HF_TOKEN"):
    from huggingface_hub import HfApi

    HfApi(token=os.environ["HF_TOKEN"]).upload_file(
        path_or_fileobj=T1_OUT, path_in_repo=f"week07_run4/{Path(T1_OUT).name}",
        repo_id=TRACES_REPO, repo_type="dataset", commit_message="Week07 Run 4: T1 twin dev traces")
    print("uploaded", f"{TRACES_REPO}/week07_run4/{Path(T1_OUT).name}")
# Commit: results/w07p_run4.json, results/w07r4_runs.json, results/w07_run4_*.{json,md},
#         results/w07e_run4_3f_int2_entropy.json, logs/w07r4_*.log
# Not: results/w07t_* (gitignored), artifacts/.
sh("git status --porcelain -- results logs | head -20", cwd=WORK)
