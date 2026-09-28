# MoLab runbook - CS6013 Week 06, SUBMISSION 02: GPTQv2 + AWQ, both targets.
#
# Submission01 (GPTQv2, submitted, LOCKED) and Submission02 (GPTQv2 + AWQ, this
# run) side by side: build Submission02, evaluate BOTH under the graders'
# settings, compare them, then verify and publish Submission02.
#
#   1-3   helpers, repo, environments (bare `uv sync`, as the graders run it)
#   4     tests in the Submission02 venv
#   5     0.6B smoke with the DEFAULTS - structure in ~2 min, not ~40
#   6-7   4B compress, 40% and 20%, with NO FLAGS: this is also the proof that
#         the defaults reproduce the submitted artifact
#   8     report: size, time, memory, errors, and what AWQ bought  <- SEND BACK
#   9     decompress both + a coherence check
#   10    fill the READMEs from the artifacts' own metadata
#   11    serving environment (graders' venv + vLLM helpers)
#   12    eval Submission01            (restored from the SUBMITTED checkpoints)
#   13    eval Submission02
#   14    compare: each vs base, and Submission02 vs Submission01  <- SEND BACK
#   15    preflight on Submission02 - naming, layout, defaults, README, size
#   16    push (you)
#   17    upload to Hugging Face (GUARDED)
#   18    FINAL VERIFICATION: the graders' eval.sh against the real GitHub + HF
#         (GUARDED) - the last check before the form
#   19    the form
#
# Time budget: compression ~15 + ~30 min, evals ~35-45 min per target per
# submission (~3 h for all four; cell 12 reuses any Submission01 results
# already on disk, because generate_traces.py resumes finished work).
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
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
    """Poll nvidia-smi for peak memory while a long job runs. Q1 needs a
    number, not a guess, and torch.cuda.max_memory_allocated is unavailable
    from here because the run is a separate process."""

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
    """Long jobs: everything to a log file, print only the tail. A 4B GPTQv2
    run prints thousands of lines; the notebook should not hold them."""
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


def tail(log, n=60, grep=None):
    lines = open(log, errors="replace").read().splitlines()
    if grep:
        lines = [l for l in lines if any(g in l for g in grep)]
    for l in lines[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


# Include every prefix the run uses, or a warning is invisible. That is how the
# missing-processor-configs bug hid for a whole week in Week05.
GREP = ("[pipeline]", "[size]", "[validation]", "[loading]", "[vision]", "[artifact]",
        "[calib-v2]", "[calib]", "[gptqv2] {", "[gptqv2] captured", "[rtn]", "    ",
        "done in", "Error", "error", "Traceback", "WARN")

sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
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
ART = WORK / "artifacts"          # checkpoints live here; never inside a submission
sh("git log -1 --oneline", cwd=REPO)

ROLL, WEEK = "23B1225", "Week06"
TARGETS = ("40", "20")
S01 = {_t: WORK / WEEK / f"Compression_{_t}" / "Submission01" for _t in TARGETS}
S02 = {_t: WORK / WEEK / f"Compression_{_t}" / "Submission02" for _t in TARGETS}
ART01 = {_t: ART / f"w06_gptqv2_{_t}" for _t in TARGETS}      # from the Submission01 run
ART02 = {_t: ART / f"w06s02_awq_{_t}" for _t in TARGETS}      # this run

for _t in TARGETS:
    assert (S02[_t] / "compression" / "techniques" / "gptqv2" / "awq.py").exists(), \
        f"Submission02 {_t}% has no awq.py - is it pushed?"
    assert (S02[_t] / "compression" / "codecs" / "affine_int_awq.py").exists()
    assert (S02[_t] / "decompression" / "codecs" / "affine_int_awq.py").exists()

# Submission01 is submitted and locked: nothing in this checkout may differ
# from what was committed for it.
_dirty = sh(f"git status --porcelain -- {' '.join(str(S01[_t]) for _t in TARGETS)}",
            cwd=REPO, quiet=True).strip()
assert not _dirty, f"Submission01 has local changes - it is locked:\n{_dirty}"
print("Submission01 clean; Submission02 code present for both targets")

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

# ---------------------------------------------------------------- cell 3: environments
# uv commands need marimo's own uv variables stripped, or uv resolves the wrong
# Python (CLAUDE_CONTEXT section 7).
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
sh(f"{sys.executable} -m pip install -q -U uv")
sh(f"{UV_ENV} uv python install 3.12", check=True)

# A BARE `uv sync` in each Submission02 folder, exactly what eval.sh runs.
SPY = {}
for _t in TARGETS:
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=S02[_t], check=True)
    SPY[_t] = str(S02[_t] / ".venv" / "bin" / "python")
    sh(f"{SPY[_t]} -c \"import sys, torch, transformers; print(sys.version.split()[0], "
       f"'| torch', torch.__version__, '| transformers', transformers.__version__, "
       f"'| cuda', torch.cuda.is_available())\"")
# Expect: 3.12.x | torch 2.11.0+cu129 | transformers 5.16.1 | cuda True

# ---------------------------------------------------------------- cell 4: tests
# The suite points at Week06/Compression_40/Submission02. gptqmodel is a
# development-only oracle, deliberately absent here, so test_gptq_vs_reference
# skips and the reference block of test_gptqv2 skips. Everything else: ALL PASS.
for _test in ("test_codecs_roundtrip", "test_contracts", "test_validation", "test_packing",
              "test_pipeline_tiny", "test_grader_zeroing_compat", "test_rtn_equivalence",
              "test_gptq", "test_gptq_technique", "test_gptqv2", "test_gptqv2_technique",
              "test_awq", "test_fill_readme", "test_predict_budget"):
    print(f"{_test:<28}", sh(f"{SPY['40']} tests/{_test}.py 2>&1 | tail -1", quiet=True).strip())

# ---------------------------------------------------------------- cell 5: 0.6B smoke
# Defaults only, plus --target_pct 0 because the 0.6B is not size-representative
# of the 4B (Week05 bug 11). Structural problems surface here in minutes.
SMOKE = ART / "w06s02_smoke06"
_r = run_logged(f"{SPY['40']} compress.py --model_name Qwen/Qwen3-0.6B --checkpoint_path none "
                f"--output_path {SMOKE}/compressed --target_pct 0",
                "logs/w06s02_smoke06_compress.log", cwd=S02["40"])
tail("logs/w06s02_smoke06_compress.log", 40, grep=GREP)
assert _r["rc"] == 0, "0.6B compress failed; read the log before going further"
_r = run_logged(f"{SPY['40']} decompress.py --model_name Qwen-3.5-4B "
                f"--checkpoint_path {SMOKE}/compressed --output_path {SMOKE}/restored",
                "logs/w06s02_smoke06_decompress.log", cwd=S02["40"], sample_gpu=False)
tail("logs/w06s02_smoke06_decompress.log", 15)
assert _r["rc"] == 0, "0.6B decompress failed"
_m = json.loads((SMOKE / "compressed" / "compression_config.json").read_text())
print("smoke technique:", _m["technique"]["name"], "| use_awq:",
      _m["technique"]["config"].get("use_awq"), "| AWQ summary:",
      _m["diagnostics"]["summary"].get("awq"))
assert _m["technique"]["config"].get("use_awq") is True, \
    "defaults did not turn AWQ on - check gptqv2/default_config.json"

# ---------------------------------------------------------------- cell 6: 4B compress, 40%
# NO FLAGS beyond the three required ones. That is deliberate: the spec allows
# extra flags only if the defaults reproduce the submitted artifact, so the
# artifact we submit is built exactly the way the defaults build it.
#   tail -f ~/CS6013/23B1225/logs/w06s02_40_compress.log
# Per-layer lines look like:
#   [gptqv2] layer 7 mlp.down_proj  int8_g128  gptqv2+awq  v2-rtn=-0.0132  a=0.42  awq-plain=-0.0041  asym=0.0213
# awq-plain NEGATIVE means AWQ helped that tensor; the referee then takes it.
RUN = {}
RUN["40"] = run_logged(f"{SPY['40']} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path none --output_path {ART02['40']}/compressed",
                       "logs/w06s02_40_compress.log", cwd=S02["40"])
tail("logs/w06s02_40_compress.log", 60, grep=GREP)
assert RUN["40"]["rc"] == 0, "40% compress failed"

# ---------------------------------------------------------------- cell 7: 4B compress, 20%
RUN["20"] = run_logged(f"{SPY['20']} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path none --output_path {ART02['20']}/compressed",
                       "logs/w06s02_20_compress.log", cwd=S02["20"])
tail("logs/w06s02_20_compress.log", 60, grep=GREP)
assert RUN["20"]["rc"] == 0, "20% compress failed"
print(json.dumps(RUN))

# ---------------------------------------------------------------- cell 8: the report
# SEND THIS BLOCK BACK.
def report(target):
    meta = json.loads((ART02[target] / "compressed" / "compression_config.json").read_text())
    diag, summary = meta["diagnostics"]["per_tensor"], meta["diagnostics"]["summary"]
    print(f"\n===== Submission02 {target}% =====")
    print(f"  peak GPU    : {RUN[target]['peak_gib']} GiB     wall time: {RUN[target]['minutes']} min")
    print(f"  size_frac   : {100 * meta['size']['size_frac']:.3f}%   "
          f"fallback_used {meta['fallback_used']}")
    _cfg = meta["technique"]["config"]
    print(f"  technique   : {meta['technique']['name']}  alpha {_cfg.get('alpha')}  "
          f"use_awq {_cfg.get('use_awq')}  awq_grid {_cfg.get('awq_grid')}")
    _s01 = ART01[target] / "compressed" / "compression_config.json"
    if _s01.exists():
        _m1 = json.loads(_s01.read_text())
        print(f"  vs Sub01    : {100 * _m1['size']['size_frac']:.3f}% -> "
              f"{100 * meta['size']['size_frac']:.3f}%  (the pre-scales' cost)")
    print("  relative reconstruction error by label:")
    for _lab, _st in meta["validation"]["rel_error_by_label"].items():
        print(f"     {_lab:<6} n={_st['n']:>4}  median {_st['median']:.4f}  max {_st['max']:.4f}  "
              f"ceiling {_st['ceiling']}")
    print(f"  chosen      : {summary.get('chosen_by_candidate')}")
    print(f"  AWQ         : {summary.get('awq')}")
    _alphas = sorted(d["awq_alpha"] for d in diag.values() if d.get("awq_alpha") is not None)
    if _alphas:
        _q = lambda f: _alphas[min(int(f * len(_alphas)), len(_alphas) - 1)]
        print(f"  alpha       : min {_alphas[0]:.2f}  q25 {_q(.25):.2f}  median {_q(.5):.2f}  "
              f"q75 {_q(.75):.2f}  max {_alphas[-1]:.2f}")
    _gain = []
    for _k, _d in diag.items():
        _sc = _d.get("scores", {})
        _b = min((_sc[_c] for _c in ("rtn+awq", "gptqv2+awq") if _c in _sc), default=None)
        if _b is not None and "gptqv2" in _sc:
            _gain.append((_b - _sc["gptqv2"], _k))
    _gain.sort()
    print("  best 5 tensors for AWQ (awq - plain, negative is better):")
    for _g, _k in _gain[:5]:
        print(f"     {_g:+.5f}  {_k.replace('model.language_model.', '')}")
    _fam = {}
    for _g, _k in _gain:
        _f = _k.split("layers.")[1].split(".", 1)[1]
        _fam.setdefault(_f, []).append(_g)
    print("  AWQ gain by family (median awq - plain; count taking AWQ):")
    for _f, _v in sorted(_fam.items(), key=lambda kv: sorted(kv[1])[len(kv[1]) // 2]):
        _took = sum(diag[_k]["chosen"].endswith("+awq") for _g2, _k in _gain
                    if _k.split("layers.")[1].split(".", 1)[1] == _f)
        print(f"     {_f:<36} {sorted(_v)[len(_v) // 2]:+.5f}   {_took}/{len(_v)}")
    return meta


META02 = {_t: report(_t) for _t in TARGETS}

# ---------------------------------------------------------------- cell 9: decompress + coherence
GEN = (
    "import sys, torch; from transformers import AutoTokenizer, AutoModelForImageTextToText\n"
    "tok = AutoTokenizer.from_pretrained(sys.argv[1])\n"
    "m = AutoModelForImageTextToText.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()\n"
    "msgs = [{'role': 'user', 'content': 'What is 17 * 23? Answer briefly.'}]\n"
    "enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,\n"
    "                              return_tensors='pt', return_dict=True)\n"
    "ids = enc['input_ids'].cuda()\n"
    "out = m.generate(ids, max_new_tokens=48, do_sample=False)\n"
    "print(repr(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))\n")
Path("logs/w06s02_gen.py").write_text(GEN)
for _t in TARGETS:
    _r = run_logged(f"{SPY[_t]} decompress.py --model_name Qwen-3.5-4B "
                    f"--checkpoint_path {ART02[_t]}/compressed --output_path {ART02[_t]}/restored",
                    f"logs/w06s02_{_t}_decompress.log", cwd=S02[_t], sample_gpu=False)
    tail(f"logs/w06s02_{_t}_decompress.log", 12)
    assert _r["rc"] == 0, f"{_t}% decompress failed"
    sh(f"{SPY[_t]} logs/w06s02_gen.py {ART02[_t]}/restored")
# Expect answers containing 391 from both. Gibberish means stop.

# ---------------------------------------------------------------- cell 10: fill the READMEs
# The Submission02 READMEs carry {{placeholders}} for what only this run can
# measure. Filled from each artifact's own compression_config.json and the
# timings above - never typed by hand. Commit the result (cell 16).
# Idempotent: re-running after a new compression replaces the previous run's
# numbers (the tool turns filled values back into placeholders first).
for _t in TARGETS:
    sh(f"{SPY[_t]} tools/fill_readme.py --readme {S02[_t]}/README.md "
       f"--compressed {ART02[_t]}/compressed --minutes {RUN[_t]['minutes']} "
       f"--peak_gib {RUN[_t]['peak_gib']}", check=True)
sh(f"git diff --stat -- {' '.join(str(S02[_t] / 'README.md') for _t in TARGETS)}", cwd=REPO)

# ---------------------------------------------------------------- cell 11: serving environment
# Cells 1-9 never served anything, so the graders' venv and the vLLM helpers are
# set up here rather than at the top: `uv sync --extra cuda129` is slow and the
# validation half of this notebook does not need it. Run this before the evals.
#
# The graders' venv has vLLM built for CUDA 13 while their torch is cu129;
# libcudart.so.13 lives inside the venv but not on the loader path, so the
# server process needs LD_LIBRARY_PATH pointed at it (Week05, section 7).
import requests

GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}",
           check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
print("graders' python:", GPY, "| CUDA 13 runtime:", CU13)
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"


def kill_stale():
    """Stale engines hold VRAM and the next server then fails to allocate."""
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(python, model, extra_env, port=8000, log="logs/w06_vllm.log",
                       gpu_util=0.80, max_num_seqs=64, wait_s=1800):
    """The graders' eval.sh launch line; only the memory knobs differ.
    --gpu-memory-utilization is a fraction of TOTAL VRAM; 0.80 is safe here."""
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


# ---------------------------------------------------------------- cell 12: eval Submission01
# What is on the leaderboard. Restored from the checkpoint the Submission01 run
# produced; if that is no longer on disk, the SUBMITTED checkpoint is pulled from
# Hugging Face and decompressed with Submission01's own code - which is exactly
# what the graders did with it.
#
# generate_traces.py resumes: if cell I of the Submission01 notebook already
# produced these files, finished questions are skipped, not re-run.
EVAL_SETS = [("aime24", "aime24"), ("aime25", "aime25"), ("math500_hard", "math500hard")]
BASE_TRACES = {"aime24": "w05t_base_aime24", "aime25": "w05t_base_aime25",
               "math500_hard": "w05t_base_math500hard"}
TAG = {"s01": "w06e_gptqv2{t}_{s}",      # the names Submission01's notebook used
       "s02": "w06e_s02awq{t}_{s}"}


def restored01(target):
    """A restored Submission01 model directory, rebuilt from the submitted
    checkpoint if this machine no longer has one."""
    _res = ART01[target] / "restored"
    if (_res / "config.json").exists():
        return _res
    _comp = ART01[target] / "compressed"
    if not (_comp / "compression_config.json").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(f"advay333/{ROLL}-{WEEK}-Compression{target}-Submission01",
                          local_dir=str(_comp))
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=S01[target], check=True)   # .venv is gitignored
    _py = str(S01[target] / ".venv" / "bin" / "python")
    _r = run_logged(f"{_py} decompress.py --model_name Qwen-3.5-4B --checkpoint_path {_comp} "
                    f"--output_path {_res}", f"logs/w06s01_{target}_decompress.log",
                    cwd=S01[target], sample_gpu=False)
    assert _r["rc"] == 0, f"Submission01 {target}% decompress failed"
    return _res


def run_eval(model_dir, which, target):
    kill_stale()
    _server = serve_like_graders(GPY, model_dir, SERVER_ENV,
                                 log=f"logs/w06s02_vllm_{which}_{target}.log")
    assert _server is not None, f"vLLM failed to serve {which} {target}%"
    try:
        for _ds, _short in EVAL_SETS:
            _tag = TAG[which].format(t=target, s=_short)
            sh(f"{GPY} tools/generate_traces.py --dataset {_ds} --samples 1 "
               f"--concurrency 64 --output results/{_tag}.json", quiet=True)
            _s = json.load(open(f"results/{_tag}.json"))["summary"]
            print(f"  {which} {target}% {_short:<12}", json.dumps(
                {_k: _s[_k] for _k in ("n", "accuracy", "truncation_rate",
                                       "mean_completion_tokens", "complete") if _k in _s}))
    finally:
        stop_server(_server)


for _t in TARGETS:
    run_eval(restored01(_t), "s01", _t)

# ---------------------------------------------------------------- cell 13: eval Submission02
for _t in TARGETS:
    run_eval(ART02[_t] / "restored", "s02", _t)

# ---------------------------------------------------------------- cell 14: compare
# SEND THIS BLOCK BACK.
# All three runs are PAIRED - same questions, same seed-42 request - so McNemar
# on the discordant questions, not independent-sample intervals. compare_runs.py
# also splits any accuracy change into termination (never boxed an answer,
# the Week04 failure) versus reasoning (answered, but wrong).
for _ds, _base in BASE_TRACES.items():
    _b = json.load(open(f"results/{_base}.json"))
    _b["records"] = [_r for _r in _b["records"] if _r["seed"] == 42]
    json.dump(_b, open(f"results/{_base}_seed42.json", "w"))


def summary_of(path):
    """Computed from the RECORDS, never the stored summary: the base `_seed42`
    files keep the 4-sample summary after their records are filtered to seed 42,
    so a summary-based table would compare four seeds against one. Parse rate
    is not in the summary at all; it is `pred is not None`, as compare_runs.py
    computes it."""
    _r = json.load(open(path))["records"]
    _n = len(_r) or 1
    return {"n": len(_r),
            "accuracy": sum(bool(x["correct"]) for x in _r) / _n,
            "parse_rate": sum(x["pred"] is not None for x in _r) / _n,
            "truncation_rate": sum(bool(x["truncated"]) for x in _r) / _n,
            "mean_completion_tokens": sum(x["completion_tokens"] for x in _r) / _n}


print(f"{'target':<7}{'set':<13}{'model':<7}{'n':>5}{'acc':>8}{'parse':>8}{'trunc':>8}{'tokens':>9}")
for _t in TARGETS:
    for _ds, _short in EVAL_SETS:
        _rows = [("base", f"results/{BASE_TRACES[_ds]}_seed42.json"),
                 ("sub01", f"results/{TAG['s01'].format(t=_t, s=_short)}.json"),
                 ("sub02", f"results/{TAG['s02'].format(t=_t, s=_short)}.json")]
        for _name, _p in _rows:
            _s = summary_of(_p)
            print(f"{_t + '%':<7}{_short:<13}{_name:<7}{_s['n'] or 0:>5}"
                  f"{(_s['accuracy'] or 0):>8.3f}{(_s['parse_rate'] or 0):>8.3f}"
                  f"{(_s['truncation_rate'] or 0):>8.3f}{(_s['mean_completion_tokens'] or 0):>9.0f}")
    print()

for _t in TARGETS:
    for _ds, _short in EVAL_SETS:
        _base = f"results/{BASE_TRACES[_ds]}_seed42.json"
        _one = f"results/{TAG['s01'].format(t=_t, s=_short)}.json"
        _two = f"results/{TAG['s02'].format(t=_t, s=_short)}.json"
        print(f"\n########## {_t}%  {_short}:  Submission02 vs Submission01 ##########")
        sh(f"{GPY} evaluation/compare_runs.py {_one} {_two}")
        print(f"---------- {_t}%  {_short}:  each vs base ----------")
        sh(f"{GPY} evaluation/compare_runs.py {_base} {_one}")
        sh(f"{GPY} evaluation/compare_runs.py {_base} {_two}")

# Reading this: n=30 at temperature 1.0 swings several questions on AIME alone,
# so treat single-set differences with p > 0.05 as noise. The pooled picture
# across the three sets, and the termination-vs-reasoning split, say more than
# any one accuracy.

# ---------------------------------------------------------------- cell 15: preflight (Submission02)
# The graders' own naming rules, transcribed from the vendored eval.sh (commit
# 31e1a8d), run on OUR paths before anything is published. A naming violation is
# an automatic zero, and the form cannot be undone.
import re

GH_USER = HF_USER = "advay333"
SUBMISSION = "Submission02"
BRANCH = "main"
GH_SUBDIR_RE = re.compile(r"^([^/]+)/(Week\d{2})/(Compression_[^/]+)/(Submission\d{2})/?$")
HF_NAME_RE = re.compile(r"^(.+)-(Week\d{2})-Compression-?(\d+)-(Submission\d{2})$")
REQ_FILES = ("compress.py", "decompress.py", "pyproject.toml", "README.md",
             "compression/__init__.py", "decompression/__init__.py")
CKPT_ALLOWED = {
    "model.safetensors", "compression_config.json", "config.json",
    "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "chat_template.json", "tokenizer.model",
    "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json",
}
_all_ok = True
URLS = {}

for _t in TARGETS:
    _sub, _comp = S02[_t], ART02[_t] / "compressed"
    _problems = []
    _gh_sub = f"{ROLL}/{WEEK}/Compression_{_t}/{SUBMISSION}"
    _hf_name = f"{ROLL}-{WEEK}-Compression{_t}-{SUBMISSION}"
    URLS[_t] = {"gh_url": f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{_gh_sub}",
                "hf_name": _hf_name, "hf_url": f"https://huggingface.co/{HF_USER}/{_hf_name}"}
    if not GH_SUBDIR_RE.match(_gh_sub):
        _problems.append(f"GitHub subdir fails the graders' regex: {_gh_sub}")
    if not HF_NAME_RE.match(_hf_name):
        _problems.append(f"HF name fails the graders' regex: {_hf_name}")
    for _r in REQ_FILES:
        if not (_sub / _r).is_file():
            _problems.append(f"missing {_r}")

    # defaults must reproduce the artifact: gptqv2, this target, AWQ on
    _src = (_sub / "compress.py").read_text(encoding="utf-8")
    if 'DEFAULT_TECHNIQUE = "gptqv2"' not in _src:
        _problems.append("compress.py DEFAULT_TECHNIQUE is not gptqv2")
    if f"TARGET_PCT = {float(_t)}" not in _src:
        _problems.append(f"compress.py TARGET_PCT is not {float(_t)}")
    _dc = json.loads((_sub / "compression/techniques/gptqv2/default_config.json").read_text())
    if _dc.get("use_awq") is not True:
        _problems.append("gptqv2 default_config.json does not have use_awq true")
    _meta = json.loads((_comp / "compression_config.json").read_text())
    _mc = _meta["technique"]["config"]
    # Keys the artifact metadata actually records (see gptqv2/apply.py).
    for _k in ("alpha", "percdamp", "blocksize", "use_awq", "awq_grid", "awq_exclude"):
        if _mc.get(_k) != _dc.get(_k):
            _problems.append(f"artifact {_k}={_mc.get(_k)!r} but default_config has {_dc.get(_k)!r} "
                             f"- the defaults would NOT reproduce this artifact")
    if _mc.get("calib_batches") != _dc.get("calib_samples"):
        _problems.append(f"artifact used {_mc.get('calib_batches')} calibration batches, "
                         f"default_config asks for {_dc.get('calib_samples')}")
    if Path(_mc.get("recipe_path", "")).name != Path(_dc["recipe"]).name:
        _problems.append(f"artifact recipe {Path(_mc.get('recipe_path', '')).name} != "
                         f"default {Path(_dc['recipe']).name}")
    if _meta["fallback_used"]:
        _problems.append("fallback_used is true: this is not the technique we think")
    if 100 * _meta["size"]["size_frac"] > float(_t):
        _problems.append(f"OVER TARGET {100 * _meta['size']['size_frac']:.3f}%")

    # README filled from THIS artifact
    _chk = subprocess.run([SPY[_t], "tools/fill_readme.py", "--readme", str(_sub / "README.md"),
                           "--compressed", str(_comp), "--check"], capture_output=True, text=True)
    if _chk.returncode != 0:
        _problems.append("README: " + _chk.stdout.strip().replace("\n", " "))
    if "Submission 02" not in (_sub / "README.md").read_text(encoding="utf-8"):
        _problems.append("README heading does not say Submission 02")
    if f"{_hf_name}" not in (_sub / "README.md").read_text(encoding="utf-8"):
        _problems.append("README does not link the Submission02 HF repo")

    # checkpoint contents
    _names = {f.name for f in _comp.iterdir() if f.is_file()}
    if _names - CKPT_ALLOWED:
        _problems.append(f"checkpoint has files that do not belong: {sorted(_names - CKPT_ALLOWED)}")
    for _need in ("model.safetensors", "compression_config.json", "config.json",
                  "tokenizer_config.json", "preprocessor_config.json",
                  "video_preprocessor_config.json"):
        if _need not in _names:
            _problems.append(f"checkpoint missing {_need}")

    # no tokens anywhere in the submission
    for _f in _sub.rglob("*"):
        if _f.is_file() and _f.suffix in (".py", ".json", ".toml", ".md") \
                and "calibration_data" not in str(_f) and ".venv" not in _f.parts:
            if re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}",
                         _f.read_text(encoding="utf-8", errors="replace")):
                _problems.append(f"POSSIBLE TOKEN in {_f.relative_to(_sub)}")

    print(f"\n--- Compression_{_t}/{SUBMISSION} ---")
    print(f"  GitHub : {URLS[_t]['gh_url']}")
    print(f"  HF     : {URLS[_t]['hf_url']}")
    print(f"  size   : {100 * _meta['size']['size_frac']:.3f}%   AWQ: "
          f"{_meta['diagnostics']['summary'].get('awq', {}).get('awq_chosen')} tensors")
    for _p in _problems:
        print(f"  FAIL  {_p}")
    if not _problems:
        print("  PASS  naming, layout, defaults reproduce the artifact, README, checkpoint, size")
    _all_ok = _all_ok and not _problems

_dirty = sh(f"git status --porcelain -- {' '.join(str(S01[_t]) for _t in TARGETS)}",
            cwd=REPO, quiet=True).strip()
if _dirty:
    _all_ok = False
    print(f"\n  FAIL  Submission01 (locked) has changes:\n{_dirty}")
PREFLIGHT_OK = _all_ok
print("\nPREFLIGHT", "OK" if PREFLIGHT_OK else "FAILED - fix before publishing anything")
assert PREFLIGHT_OK, "preflight failed; nothing below should run"

# ---------------------------------------------------------------- cell 16: push (you)
# You commit and push, not this notebook. The commit must contain:
#   23B1225/Week06/Compression_40/Submission02/   complete, README FILLED (cell 10)
#   23B1225/Week06/Compression_20/Submission02/   complete, README FILLED (cell 10)
# and must NOT contain:
#   anything under Week06/*/Submission01/          (locked - cell 2 and 15 check)
#   artifacts/                                     NOT gitignored: ~12 GB of
#                                                  checkpoints. Do not `git add -A`.
sh("git status --porcelain", cwd=REPO)
for _t in TARGETS:
    _rel = f"23B1225/{WEEK}/Compression_{_t}/{SUBMISSION}"
    print(f"{_rel}: untracked or modified files:",
          sh(f"git status --porcelain -- {_rel} | wc -l", cwd=REPO, quiet=True).strip())
print("Push before cell 18: the graders clone from GitHub, not from this disk.")

# ---------------------------------------------------------------- cell 17: upload (GUARDED)
# Publishes both checkpoints as PUBLIC repos, as required. Only the compressed
# directory - no README, no source.
DO_UPLOAD = False

if DO_UPLOAD:
    from huggingface_hub import HfApi

    _api = HfApi(token=os.environ.get("HF_TOKEN"))
    for _t in TARGETS:
        _repo = f"{HF_USER}/{URLS[_t]['hf_name']}"
        _api.create_repo(_repo, repo_type="model", private=False, exist_ok=True)
        _api.upload_folder(folder_path=str(ART02[_t] / "compressed"), repo_id=_repo,
                           repo_type="model", commit_message=f"{WEEK} {_t}% GPTQv2+AWQ")
        _files = set(_api.list_repo_files(_repo))
        _bad = sorted(f for f in _files if f.split("/")[-1] not in CKPT_ALLOWED
                      and not f.startswith("."))
        print(f"uploaded {_repo}: {'clean' if not _bad else 'UNEXPECTED FILES ' + str(_bad)}")

# ---------------------------------------------------------------- cell 18: FINAL VERIFICATION - graders' eval.sh (GUARDED)
# The graders' own script against the real GitHub folder and the real HF repo:
# sparse clone, hf download, size measurement, vision zeroing, BARE `uv sync`,
# decompress with the invalid model name "Qwen-3.5-4B", vLLM, eval. The last
# check before the form. Needs cells 16 and 17 done: it reads GitHub and HF,
# not this disk. Needs GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell.
#
# ONE eval.sh RUN PER TARGET, each in its own fresh work directory. eval.sh keys
# everything by ROLL NUMBER, not by (roll, target):
#   * work dir = ${WORK_ROOT}/<roll>: clone, download and decompress are SHARED
#     by every row with that roll, and download/decompress are skipped when a
#     checkpoint is already there;
#   * `already_succeeded <roll>` skips a row if ANY earlier row for that roll
#     reached status=ok.
# So with our 40% and 20% rows in one CSV, the 20% row is skipped as "already
# done" - or, had it run, it would have reused the 40% checkpoint on disk. A
# green status=ok for "20%" would then prove nothing about the 20% artifact.
#
# Also carried over from the Submission01 run, both learned the hard way:
#   * marimo's uv variables are stripped - eval.sh runs `uv sync` itself and
#     exits 2 right after its [config] banner otherwise;
#   * the INPUT csv uses the Google Form headers (Roll no., Compression Target,
#     GitHub URL, HuggingFace URL). eval.sh silently skips rows it cannot read,
#     so look for "Found 1 submissions" in each run.
DO_GRADER_EVAL = False
GRADER_RESULTS = {}

if DO_GRADER_EVAL:
    import csv
    import shutil

    _env = {_k: _v for _k, _v in os.environ.items()
            if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT",
                          "PYTHONHOME", "PYTHONPATH")}
    for _k in ("GITHUB_USERNAME", "GITHUB_TOKEN"):
        if _k in globals():
            _env[_k] = globals()[_k]
    assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
        "set GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell first"
    _env.update(WEEK="6", LIMIT="30", MAX_CONCURRENCY="30",
                VLLM_USE_FLASHINFER_SAMPLER="0",          # FlashInfer JIT needs nvcc
                VLLM_GPU_MEMORY_UTILIZATION="0.80",       # fraction of TOTAL VRAM
                VLLM_MAX_NUM_SEQS="50",
                LD_LIBRARY_PATH=SERVER_ENV["LD_LIBRARY_PATH"],
                SLACK_WEBHOOK_URL=os.environ.get("SLACK_WEBHOOK_URL", ""))

    for _t in TARGETS:
        kill_stale()
        _tag = f"final_week06_s02_{_t}"
        _work = GRADER_REPO / f"eval_workdir_{_tag}"
        if _work.exists():
            shutil.rmtree(_work)                  # nothing may be reused across runs
        _csv = GRADER_REPO / f"{_tag}.csv"
        _res = GRADER_REPO / f"{_tag}.results.csv"
        _res.unlink(missing_ok=True)              # or already_succeeded skips the row
        _csv.write_text(
            "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,"
            "HuggingFace URL,Are you submitting this model for Track 2? ,"
            "You must sign the honor code pledge for every submission. \n"
            f"1/1/2026 0:00:00,x@iitb.ac.in,final,{ROLL},{_t}%,"
            f"{URLS[_t]['gh_url']},{URLS[_t]['hf_url']},Yes,yes\n", encoding="utf-8")
        print(_csv.read_text())

        _r = run_logged(f"bash eval.sh {_csv.name} {_res.name} --week 6 --interact",
                        f"logs/{_tag}_evalsh.log", cwd=GRADER_REPO,
                        env={**_env, "WORK_ROOT": str(_work)})
        # No grep: a narrow filter hid the real error the first time this ran.
        tail(f"logs/{_tag}_evalsh.log", 60)
        _rows = list(csv.DictReader(open(_res, encoding="utf-8"))) if _res.exists() else []
        GRADER_RESULTS[_t] = _rows[-1] if _rows else {"status": "NO RESULT ROW"}
        _out = GRADER_REPO / "outputs" / f"{ROLL}_sample_math.json"
        if _out.exists():                          # per-roll name: keep a copy per target
            shutil.copy(_out, WORK / "results" / f"{_tag}_grader_output.json")

    print("\n===== FINAL VERIFICATION =====")
    _ok = True
    for _t in TARGETS:
        _g = GRADER_RESULTS[_t]
        _ours = META02[_t]["size"]["size_frac"]
        try:
            _theirs = float(_g.get("size_frac", "nan"))
        except ValueError:
            _theirs = float("nan")
        _size_ok = abs(_theirs - _ours) < 5e-6
        _this_ok = _g.get("status") == "ok" and _size_ok
        _ok &= _this_ok
        print(f"  {_t}%: status={_g.get('status')!r}  accuracy={_g.get('accuracy')}  "
              f"parse_rate={_g.get('parse_rate')}  size_frac theirs={_theirs:.6f} "
              f"ours={_ours:.6f}  -> {'PASS' if _this_ok else 'FAIL'}")
        if _g.get("error"):
            print(f"       error: {_g['error']}")
    print("\nFINAL VERIFICATION", "PASSED - safe to submit the form" if _ok
          else "FAILED - do NOT submit; read the logs above")
    # Both targets must read status='ok' and their size_frac must equal ours to
    # the digit. The accuracy here is on the graders' 30-question sample set at
    # temperature 1.0 - a smoke test of the chain, not a score to compare.

# ---------------------------------------------------------------- cell 19: the form
# Nothing is submitted until the Google Form is. One row per target.
for _t in TARGETS:
    print(f"\n=== Compression target {_t}% ===")
    print(f"  Roll number      : {ROLL}")
    print(f"  GitHub URL       : {URLS[_t]['gh_url']}")
    print(f"  HuggingFace URL  : {URLS[_t]['hf_url']}")
    print("  Track            : 1 and 2  (weight-only uniform affine group quantisation")
    print("                     with a per-input-channel scale; no act-order permutation,")
    print("                     no sparsity indices, no codebooks)")
    print("  Honor pledge     : yes, per submission")
print("""
Before you submit, confirm:
  [ ] cell 15 printed PREFLIGHT OK
  [ ] cell 16: pushed, README filled, nothing under Submission01 or artifacts/ committed
  [ ] cell 17: both HF repos PUBLIC and clean
  [ ] cell 18 printed FINAL VERIFICATION PASSED for BOTH targets
  [ ] you read cell 14 and accept the numbers
""")
