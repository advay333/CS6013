# MoLab runbook - CS6013 Week 05, MILESTONE 6: GPTQ 40% ON THE REAL MODEL.
#
# Order, each step gated on the one before:
#   A. environments   our submission venv (bare `uv sync`, as the graders run it)
#                     and the graders' venv (built last session) for serving
#   B. 0.6B smoke     Qwen3-0.6B through compress -> decompress -> generate
#   C. 4B RTN         fast; its per-width errors set validation's ceilings.
#                     STOP after this cell and send the validation block.
#   D. 4B GPTQ        the candidate artifact
#   E. decompress     in our submission venv
#   F. eval           restored model served exactly like the graders serve it;
#                     graders' prompt, request and grading via generate_traces.py
#                     with ONE sample (seed 42), paired against the base model's
#                     seed-42 traces from the calibration run
#   G. rehearsal      upload + push + the graders' own eval.sh. Guarded: does
#                     nothing until you flip the flags yourself.
#
# Note on F: the calibration set contains base-model traces for these same
# problems, so these local numbers are biased in GPTQ's favour. That was a
# deliberate choice; the graders' hidden set is what counts.
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests


def sh(cmd, cwd=None, check=False, quiet=False, env=None):
    """Run a shell command, stream-free; print output. marimo has no ! magic."""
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
    """Long jobs: write everything to a log file, print only the tail. A 4B
    GPTQ run prints thousands of lines; the notebook should not hold them."""
    print(f"$ {cmd}\n  (log: {log})")
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    print(f"(exit {p.returncode}, {(time.time() - t0) / 60:.1f} min)")
    return p.returncode


def tail(log, n=60, grep=None):
    lines = open(log, errors="replace").read().splitlines()
    if grep:
        lines = [l for l in lines if any(g in l for g in grep)]
    for l in lines[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


def kill_stale():
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(python, model, extra_env, port=8000, log="logs/vllm_m6.log",
                       gpu_util=0.80, max_num_seqs=64, wait_s=1800):
    """The graders' eval.sh launch line; only memory knobs differ."""
    cmd = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
           "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
           "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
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


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: our repo
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
SUB = WORK / "Week05" / "Compression_40" / "Submission01"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
ART = WORK / "artifacts"          # checkpoints live here; never inside SUB
sh("git log -1 --oneline", cwd=REPO)
assert (SUB / "compression" / "techniques" / "gptq" / "calibration_data" / "math_traces.jsonl").exists()

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

# ---------------------------------------------------------------- cell 3: environments
# uv commands need marimo's own uv variables stripped (see the calibration notebook).
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
sh(f"{sys.executable} -m pip install -q -U uv")
sh(f"{UV_ENV} uv python install 3.12", check=True)

# Ours: a BARE `uv sync` in the submission folder, exactly what eval.sh runs.
# This is also the planned check that our pyproject resolves.
sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True)
SPY = str(SUB / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import sys, torch, transformers, safetensors; print(sys.version.split()[0], "
   f"'| torch', torch.__version__, '| transformers', transformers.__version__, "
   f"'| cuda ok', torch.cuda.is_available())\"")
# Expect: 3.12.x | torch 2.11.0+cu129 | transformers 5.16.1 | cuda ok True

# The graders' venv, built in the calibration session.
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
print("graders' python:", GPY, "| CUDA 13 runtime:", CU13)

# ---------------------------------------------------------------- cell 4: tests in our submission venv
# The pipeline, restore and GPTQ tests need only what our pyproject installs.
for _t in ("test_codecs_roundtrip", "test_contracts", "test_validation", "test_pipeline_tiny",
           "test_grader_zeroing_compat", "test_gptq_technique", "test_gptq"):
    sh(f"{SPY} tests/{_t}.py | tail -1")
# Every line must say ALL PASS.

# ---------------------------------------------------------------- cell 5: B. 0.6B smoke
SMOKE = ART / "smoke06"
_rc = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3-0.6B --checkpoint_path none "
                 f"--output_path {SMOKE}/compressed --target_pct 0", "logs/m6_smoke06_compress.log", cwd=SUB)
tail("logs/m6_smoke06_compress.log", 40,
     grep=("[pipeline]", "[size]", "[validation]", "    ", "[gptq] {", "[calib]", "Error", "Traceback"))
assert _rc == 0, "smoke compress failed; read the log"
_rc = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path {SMOKE}/compressed "
                 f"--output_path {SMOKE}/restored", "logs/m6_smoke06_decompress.log", cwd=SUB)
tail("logs/m6_smoke06_decompress.log", 15)
assert _rc == 0, "smoke decompress failed; read the log"

# Same prompt through the base and the restored model; greedy, so the outputs
# are directly comparable. Expect coherent text from both, not identical text.
_gen = (
    "import sys, torch; from transformers import AutoModelForCausalLM, AutoTokenizer\n"
    "tok = AutoTokenizer.from_pretrained(sys.argv[1])\n"
    "m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda()\n"
    "msgs = [{'role': 'user', 'content': 'What is 17 * 23? Answer briefly.'}]\n"
    "enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors='pt', return_dict=True)\n"
    "ids = enc['input_ids'].cuda()\n"
    "out = m.generate(ids, max_new_tokens=40, do_sample=False)\n"
    "print(repr(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))\n")
Path("logs/m6_gen.py").write_text(_gen)
sh(f"{SPY} logs/m6_gen.py Qwen/Qwen3-0.6B")
sh(f"{SPY} logs/m6_gen.py {SMOKE}/restored")

# ---------------------------------------------------------------- cell 6: C. 4B RTN (sets the error ceilings)
# Minutes, not hours. Same recipe as GPTQ. STOP after this cell and send the
# "[validation] relative reconstruction error by storage label" block: the
# ceilings become 3x these maxima before the GPTQ run. If validation fails on
# the provisional ceilings, the block is still printed; send it all the same.
RTN4B = ART / "rtn40"
_rc = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                 f"--output_path {RTN4B}/compressed --technique rtn", "logs/m6_rtn40_compress.log", cwd=SUB)
tail("logs/m6_rtn40_compress.log", 40,
     grep=("[pipeline]", "[size]", "[validation]", "    ", "[loading]", "[vision]", "[rtn]", "Error", "Traceback"))

# ---------------------------------------------------------------- cell 7: D. 4B GPTQ
# Default technique and config: exactly what the submission's compress.py does.
# Watch progress from a terminal: tail -f ~/CS6013/23B1225/logs/m6_gptq40_compress.log
GPTQ4B = ART / "gptq40"
_rc = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                 f"--output_path {GPTQ4B}/compressed", "logs/m6_gptq40_compress.log", cwd=SUB)
tail("logs/m6_gptq40_compress.log", 50,
     grep=("[pipeline]", "[size]", "[validation]", "    ", "[calib]", "[gptq] {", "[gptq] captured",
           "done in", "Error", "Traceback"))
sh(f"du -sh {GPTQ4B}/compressed; ls -la {GPTQ4B}/compressed")

# ---------------------------------------------------------------- cell 8: E. decompress
_rc = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path {GPTQ4B}/compressed "
                 f"--output_path {GPTQ4B}/restored", "logs/m6_gptq40_decompress.log", cwd=SUB)
tail("logs/m6_gptq40_decompress.log", 15)

# ---------------------------------------------------------------- cell 9: F. serve + eval, graders' format
kill_stale()
server_m6 = serve_like_graders(GPY, GPTQ4B / "restored", SERVER_ENV)
EVAL_RUNS = [("aime24", "w05e_gptq40_aime24"), ("aime25", "w05e_gptq40_aime25"),
             ("math500_hard", "w05e_gptq40_math500hard")]
for _dataset, _tag in EVAL_RUNS:
    sh(f"{GPY} tools/generate_traces.py --dataset {_dataset} --samples 1 --concurrency 64 "
       f"--output results/{_tag}.json", quiet=True)
    print(json.dumps({_k: _v for _k, _v in json.load(open(f"results/{_tag}.json"))["summary"].items()
                      if _k in ("dataset", "n", "complete", "accuracy", "truncation_rate",
                                "mean_completion_tokens")}))
stop_server(server_m6)

# ---------------------------------------------------------------- cell 10: paired comparison vs base
# The base model's seed-42 sample is exactly the request the eval above sent.
for (_dataset, _tag), _base in zip(EVAL_RUNS, ("w05t_base_aime24", "w05t_base_aime25",
                                               "w05t_base_math500hard")):
    _b = json.load(open(f"results/{_base}.json"))
    _b["records"] = [_r for _r in _b["records"] if _r["seed"] == 42]
    json.dump(_b, open(f"results/{_base}_seed42.json", "w"))
    sh(f"{GPY} evaluation/compare_runs.py results/{_base}_seed42.json results/{_tag}.json")

# ---------------------------------------------------------------- cell 11: G. rehearsal (guarded)
# Uploading publishes the checkpoint. Nothing here runs until you set these
# yourself. Nothing is scored until the Google form is submitted.
DO_UPLOAD = False
DO_GRADER_EVAL = False
HF_REPO = "advay333/23B1225-Week05-Compression40-Submission01"

if DO_UPLOAD:
    from huggingface_hub import HfApi
    _api = HfApi()
    _api.create_repo(HF_REPO, repo_type="model", private=False, exist_ok=True)
    _api.upload_folder(repo_id=HF_REPO, folder_path=str(GPTQ4B / "compressed"),
                       commit_message="Week05 40% GPTQ candidate")
    print("uploaded:", _api.list_repo_files(HF_REPO))

if DO_GRADER_EVAL:
    # Needs GITHUB_USERNAME and GITHUB_TOKEN defined in a scratch cell (never
    # in this file), the submission pushed to GitHub, and the upload above.
    _csv = GRADER_REPO / "rehearsal_week05.csv"
    _csv.write_text(
        "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,HuggingFace URL,"
        "Are you submitting this model for Track 2? ,You must sign the honor code pledge for every submission. \n"
        "1/1/2026 0:00:00,x@iitb.ac.in,rehearsal,23B1225,40%,"
        "https://github.com/advay333/CS6013/tree/main/23B1225/Week05/Compression_40/Submission01,"
        f"https://huggingface.co/{HF_REPO},No,yes\n")
    # eval.sh runs `uv sync` itself, so strip marimo's uv variables here too.
    _env = {_k: _v for _k, _v in os.environ.items()
            if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH")}
    _env.update(GITHUB_USERNAME=GITHUB_USERNAME, GITHUB_TOKEN=GITHUB_TOKEN,
                WEEK="5", LIMIT="30", MAX_CONCURRENCY="30", VLLM_USE_FLASHINFER_SAMPLER="0",
                VLLM_GPU_MEMORY_UTILIZATION="0.80", VLLM_MAX_NUM_SEQS="50",
                LD_LIBRARY_PATH=SERVER_ENV["LD_LIBRARY_PATH"])
    run_logged(f"bash eval.sh rehearsal_week05.csv rehearsal_week05.results.csv --week 5 --interact",
               "logs/m6_grader_eval.log", cwd=GRADER_REPO, env=_env)
    tail("logs/m6_grader_eval.log", 60)
    sh(f"cat {GRADER_REPO / 'rehearsal_week05.results.csv'}")
