# MoLab runbook - CS6013 Week 05.
#
# WRITTEN FOR marimo, which is a PURE PYTHON notebook. It does NOT support
# IPython magics: no `!command`, no `%cd`, no `%pip`. Everything here goes
# through subprocess and os.chdir instead. Paste each block into its own cell.
#
# Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition, ~96 GB.
#   - Blackwell is sm_120: NATIVE bf16, so our bf16 restore serves under
#     `--dtype auto` with no override. No `--dtype half` fudge needed.
#   - 96 GB holds the 8.5 GB model plus a 33K-token KV cache with room to
#     spare, so we can run the REAL eval configuration, not a proxy.
#   - sm_120 needs CUDA 12.8+ wheels. The submitted pyproject.toml declares
#     CUDA 12.6 because the SPEC requires it - that describes the graders'
#     environment. Do NOT "fix" pyproject.toml to match MoLab.
#
# ORDER MATTERS. Session length is unknown, so this is sequenced by value:
# the uncompressed baseline comes first, because without it no other number
# in this project is interpretable. We have never measured it.

# ---------------------------------------------------------------- cell 1: shell helper + env
import os
import subprocess
import sys
from pathlib import Path


def sh(cmd, cwd=None, check=False, quiet=False):
    """Run a shell command and stream its output. marimo has no ! magic."""
    print(f"$ {cmd}")
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet:
        print(p.stdout)
    if check and p.returncode != 0:
        raise RuntimeError(f"exit {p.returncode}: {cmd}")
    return p.stdout


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("df -h . | tail -2")
sh("free -g | head -2")
print(sys.version)

# ---------------------------------------------------------------- cell 2a: DIAGNOSE
# Ruled out so far:
#   - NOT two layered torch versions: one torch, one dist-info.
#   - NOT a vllm/torch version mismatch: vllm 0.29.0 pins torch==2.13.0 and
#     torch 2.13.0 is what is installed.
#   - NOT vllm swapping Config: env_override imports _Config/_ConfigEntry,
#     never Config.
#
# So the question is simply: is torch broken on its own, or only once vLLM has
# run its patches? This one line decides it. Run it FIRST.
print(sh(f"{sys.executable} -c \"import torch._dynamo; print('DYNAMO IMPORTS FINE')\""))
#
#   FAILS with the same TypeError  -> torch is internally inconsistent.
#                                     vLLM is innocent. Go to branch A.
#   PRINTS 'DYNAMO IMPORTS FINE'   -> torch is healthy; something vLLM does
#                                     first breaks it. Go to branch B.

# ---------------------------------------------------------------- cell 2a-2: which Config is it, really
# torch's Config reported signature (*args, **kwargs), which would ACCEPT any
# keyword. So it must be validating kwargs by hand and raising that message
# itself. Confirm by reading it, and check whether this torch's _config_module
# even knows the word 'deprecated'.
_probe = (
    "import inspect, torch\n"
    "from torch.utils import _config_module as m\n"
    "print('file:', m.__file__)\n"
    "src = inspect.getsource(m.Config)\n"
    "print('--- Config source, first 60 lines ---')\n"
    "print('\\n'.join(src.splitlines()[:60]))\n"
)
Path("/tmp/probe_config.py").write_text(_probe)
sh(f"{sys.executable} /tmp/probe_config.py")

sh("grep -c deprecated /usr/local/lib/python3.13/site-packages/torch/utils/_config_module.py")
sh("grep -n 'deprecated' /usr/local/lib/python3.13/site-packages/torch/_dynamo/config.py | head -5")
# If _dynamo/config.py USES 'deprecated' but _config_module.py has ZERO
# occurrences, those two files are from different torch builds - i.e. one of
# them was overwritten in place, and the dist-info version number is a lie.

# ---------------------------------------------------------------- cell 2a-3: was a torch file tampered with?
# A clobbered file usually has a different mtime from its siblings.
sh("ls -l --time-style=+%Y-%m-%d_%H:%M "
   "/usr/local/lib/python3.13/site-packages/torch/utils/_config_module.py "
   "/usr/local/lib/python3.13/site-packages/torch/_dynamo/config.py "
   "/usr/local/lib/python3.13/site-packages/torch/version.py "
   "/usr/local/lib/python3.13/site-packages/torch/__init__.py")
# Also check for anything auto-running at interpreter start that could patch torch.
sh("ls /usr/local/lib/python3.13/site-packages/*.pth 2>/dev/null; "
   "python -c \"import sitecustomize, inspect; print('sitecustomize:', inspect.getfile(sitecustomize))\" 2>/dev/null "
   "|| echo 'no sitecustomize'")

# ---------------------------------------------------------------- cell 2b: BRANCH A - torch itself is broken
# Use this if cell 2a's one-liner ALSO failed. The torch install has a
# clobbered file; the version number says 2.13.0 but the contents disagree.
# Re-extract torch WITHOUT touching its dependency tree.
#
# CAUTION: this torch is a +cu130 local build. Plain PyPI may serve a
# different CUDA build and lose Blackwell support. Prefer the index that
# matches, and re-check the arch list in cell 2d afterwards either way.
#
# sh("pip install --force-reinstall --no-deps torch==2.13.0")
# sh("pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0")

# ---------------------------------------------------------------- cell 2b-2: BRANCH B - clean isolated venv
# Use this if cell 2a's one-liner PASSED, or if branch A is too risky to run
# against the managed image.
#
# NOTE: since vllm 0.29.0 pins torch==2.13.0, a fresh venv will install THE
# SAME PAIR. That is fine if the system copy was clobbered (the venv gets
# pristine files) but will NOT help if the released pair is genuinely broken.
# In that case, move vLLM instead: pick the previous release and let it choose
# its own torch.
VENV = Path.home() / "vllmenv"
VPY = str(VENV / "bin" / "python")

sh(f"{sys.executable} -m venv {VENV}")          # NOT --system-site-packages
sh(f"{VPY} -m pip install -q -U pip setuptools wheel")
sh(f"{VPY} -m pip install vllm datasets openai")

sh(f"{VPY} -c \"import torch, vllm;"
   "print('vllm', vllm.__version__);"
   "print('torch', torch.__version__, torch.__file__);"
   "assert '/usr/local' not in torch.__file__, 'LEAKED the system torch - venv is not isolated';"
   "import torch._dynamo; print('dynamo ok, isolation ok')\"")

# If that still fails, the released pair is broken. Step vLLM back one release:
#   sh(f"{VPY} -m pip install 'vllm<0.29.0'")
# and re-run the check above.

# ---------------------------------------------------------------- cell 2c: FIX - in place (ONLY if a venv is impossible)
# sh("pip uninstall -y vllm torch torchvision torchaudio")
# sh("pip install vllm datasets openai")
# Uninstall FIRST. Installing over a broken install just reproduces the mix.

# ---------------------------------------------------------------- cell 2d: Blackwell + vLLM sanity
# Two conditions must hold before anything below can possibly work.
sh(VPY + ' -c "'
   "import torch;"
   "print('torch', torch.__version__, '| built for CUDA', torch.version.cuda);"
   "print('arch list', torch.cuda.get_arch_list());"
   "print('capability', torch.cuda.get_device_capability(), '| bf16', torch.cuda.is_bf16_supported())\"")
# (1) arch list must contain sm_120, or a '+PTX' entry able to JIT to it.
#     A cu126 torch imports fine and then dies at the first kernel launch,
#     which is a far more confusing failure than an honest import error.

sh(VPY + ' -c "'
   "from vllm.model_executor.models.registry import ModelRegistry;"
   "a = ModelRegistry.get_supported_archs();"
   "print('Qwen3_5 registered:', 'Qwen3_5ForConditionalGeneration' in a);"
   "print([x for x in a if 'Qwen3' in x])\"")
# (2) If that prints False, vLLM cannot serve this model at all and no config
#     will help. Get a newer vLLM before going further.

# ---------------------------------------------------------------- cell 3: repo + cheap tests
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")

WORK = REPO / "23B1225"
os.chdir(WORK)
print("cwd:", os.getcwd())

sh(f"{VPY} tests/test_packing.py | tail -3")
sh(f"{VPY} tests/test_math_grading.py | tail -3")
# Both must say ALL PASS. The grading tests matter as much as the packing ones:
# a grader bug and a damaged model are indistinguishable in the accuracy column.

# ================================================================
# PHASE 1 - THE BASELINE. Before anything else.
#
# Every quality number this project has produced is uninterpretable, because
# there is no denominator. The 1.6/10 leaderboard score could mean the recipe
# destroyed the model, or that the base model simply scores low on the hidden
# set. Nothing else is worth measuring until we know which.
# ================================================================

# ---------------------------------------------------------------- cell 3b: HF token -> environment
# A plain Python variable is NOT enough. serve() and run_math_eval.py both run
# in SUBPROCESSES, which inherit os.environ - they cannot see notebook globals.
# Export it before starting the server, and everything downstream picks it up.
os.environ["HF_TOKEN"] = HF_TOKEN            # HF_TOKEN = your string variable
os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN   # older libs still read this

# Verify without ever printing the secret.
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")),
      "| length:", len(os.environ.get("HF_TOKEN", "")))
sh(VPY + ' -c "'
   "import os;"
   "from huggingface_hub import whoami;"
   "print('authenticated as:', whoami(token=os.environ['HF_TOKEN'])['name'])\"")

# SECURITY: never paste the literal token into this file. marimo notebooks are
# .py files, this one lives in the git repo, and a committed token is a leaked
# token - GitHub and HF both scan for them and HF will revoke it. Keep it in a
# variable you type per session, or read it from a file outside the repo:
#   HF_TOKEN = Path.home().joinpath(".hf_token").read_text().strip()

# ---------------------------------------------------------------- cell 4: serve helper
import time

import requests

os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)


def diagnose_log(log="logs/vllm.log", tail=250):
    """Find the REAL failure.

    vLLM runs the engine in a child process. When it dies, the API server
    re-raises a generic 'Engine core initialization failed. See root cause
    above.' - and the root cause is hundreds of lines further up, tagged with
    the EngineCore pid rather than the APIServer one. Tailing 40 lines shows
    only the useless outer stack.
    """
    lines = open(log, errors="replace").readlines()
    print(f"--- {log}: {len(lines)} lines total ---")

    keys = ("EngineCore", "ERROR", "Error:", "Traceback", "Exception",
            "not supported", "Unsupported", "No available memory",
            "out of memory", "ValueError", "RuntimeError", "ImportError",
            "NotImplementedError", "AssertionError", "does not support")
    # 'Engine core initialization failed' is the USELESS outer message the API
    # server re-raises; it repeats for every frame and drowns the real cause.
    noise = ("Engine core initialization failed", "See root cause above")
    hits = [(i, l) for i, l in enumerate(lines)
            if any(k in l for k in keys) and not any(n in l for n in noise)]

    print(f"--- {len(hits)} candidate root-cause lines ---")
    for i, l in hits[:60]:
        print(f"{i:>6}| {l.rstrip()[:200]}")

    # The first EngineCore traceback is almost always the true cause.
    first = next((i for i, l in hits if "EngineCore" in l), None)
    if first is not None:
        lo = max(0, first - 10)
        print("")
        print(f"--- context around first EngineCore line {first} ---")
        for l in lines[lo:first + 60]:
            print(l.rstrip()[:200])

    print("")
    print(f"--- last {tail} lines ---")
    for l in lines[-tail:]:
        print(l.rstrip()[:200])


def gpu_free():
    """What is actually on the GPU right now, and who is holding it."""
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free "
       "--format=csv,noheader")
    sh("nvidia-smi --query-compute-apps=pid,used_memory,process_name "
       "--format=csv,noheader || echo '(no compute apps reported)'")


def kill_stale():
    """Reap orphaned vLLM processes still holding GPU memory.

    A dead EngineCore does not always release its allocation: the log warns
    'destroy_process_group() was not called before program exit'. serve()
    returns None when the engine dies, so stop() never runs and the process
    lingers. Run this before retrying, or the next launch sees less free
    memory than it asks for.
    """
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve(model_path, name="Qwen/Qwen3.5-4B", max_len=33000, port=8000,
          log="logs/vllm.log", extra=None, wait_s=1800, env=None,
          gpu_util=0.80):
    """Launch vLLM detached and block until /health answers.

    VLLM_USE_FLASHINFER_SAMPLER=0 is set by default and is load-bearing here.
    vLLM otherwise picks FlashInfer for top-k/top-p sampling, and FlashInfer
    JIT-COMPILES that kernel on first use, which needs nvcc. This image has the
    CUDA runtime via pip but no toolkit at /usr/local/cuda, so the build fails
    with "Could not find nvcc" and kills the engine - at the very last warmup
    step, after the model has already loaded successfully.

    Turning it off uses vLLM's native PyTorch sampler instead: no compilation,
    identical sampling semantics, negligible cost at our batch sizes.
    """
    cmd = [VPY, "-m", "vllm.entrypoints.openai.api_server",
           "--model", str(model_path), "--served-model-name", name,
           "--tensor-parallel-size", "1",
           "--dtype", "auto",            # Blackwell: bf16 is native
           "--max-model-len", str(max_len),
           "--gpu-memory-utilization", str(gpu_util),
           "--port", str(port)] + (extra or [])
    run_env = dict(os.environ)
    run_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if env:
        run_env.update(env)
    print(" ".join(cmd))
    print("env overrides:", {k: run_env[k] for k in
                             ("VLLM_USE_FLASHINFER_SAMPLER", "CUDA_HOME")
                             if k in run_env})
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=run_env)
    for i in range(wait_s // 10):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"server up after ~{i * 10}s")
                return p
        except Exception:
            pass
        if p.poll() is not None:
            print("SERVER DIED")
            diagnose_log(log)
            return None
        time.sleep(10)
    print("timed out; inspect", log)
    return p


def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    print("server stopped")


server = serve("Qwen/Qwen3.5-4B")     # downloads ~8.7 GB on first run

# ---------------------------------------------------------------- cell 5: BASELINE numbers
# Full official token budget - affordable on this card.
sh(f"{VPY} evaluation/run_math_eval.py --dataset gsm8k --limit 100 "
   f"--max-new-tokens 32000 --concurrency 16 "
   f"--output results/w05_baseline_gsm8k.json")

sh(f"{VPY} evaluation/run_math_eval.py --dataset math500 --limit 100 "
   f"--max-new-tokens 32000 --concurrency 16 "
   f"--output results/w05_baseline_math500.json")

# COPY THESE INTO EXPERIMENT_LOG.md NOW. This is the most valuable measurement
# in the project and it must outlive the session.

# ---------------------------------------------------------------- cell 6: stop
stop(server)

# ================================================================
# PHASE 2 - What did Week04 actually cost?
# Same eval, same sampling, on the submitted 40% RTN checkpoint. The gap
# against Phase 1 is the quality budget GPTQ has to win back.
# ================================================================

# ---------------------------------------------------------------- cell 7: fetch + decompress Week04
from huggingface_hub import snapshot_download

W04 = "advay333/23B1225-Week04-Compression-40-Submission01"
snapshot_download(W04, local_dir=str(WORK / "ckpt_w04_compressed"))

sh(f"{VPY} decompress.py "
   f"--model_name Qwen/Qwen3.5-4B "
   f"--checkpoint_path {WORK / 'ckpt_w04_compressed'} "
   f"--output_path {WORK / 'restored_w04'}",
   cwd=WORK / "Week04" / "Compression_40" / "Submission01")
sh(f"du -sh {WORK / 'restored_w04'}")

# ---------------------------------------------------------------- cell 8: serve + eval Week04
server = serve(WORK / "restored_w04")
sh(f"{VPY} evaluation/run_math_eval.py --dataset gsm8k --limit 100 "
   f"--max-new-tokens 32000 --concurrency 16 "
   f"--output results/w05_rtn40_gsm8k.json")
sh(f"{VPY} evaluation/run_math_eval.py --dataset math500 --limit 100 "
   f"--max-new-tokens 32000 --concurrency 16 "
   f"--output results/w05_rtn40_math500.json")
stop(server)

# ---------------------------------------------------------------- cell 9: the comparison
import glob
import json

rows = []
for f in sorted(glob.glob("results/w05_*.json")):
    s = json.load(open(f))["summary"]
    rows.append((Path(f).stem, s["dataset"], s["accuracy"], s["parse_rate"],
                 s["truncation_rate"], s["mean_completion_tokens"]))

print(f"{'run':<30}{'dataset':<10}{'acc':>7}{'parse':>8}{'trunc':>8}{'tok':>9}")
for r in rows:
    print(f"{r[0]:<30}{r[1]:<10}{r[2]:>7.3f}{r[3]:>8.3f}{r[4]:>8.3f}{r[5]:>9.0f}")

# Reading this:
#   accuracy gap baseline -> rtn40  = what RTN int4 cost. GPTQ's target.
#   parse_rate collapse             = damaged output format, the early signal.
#   truncation up + tokens up       = repetition loops, the failure mode the
#                                     32K budget makes expensive.
# If the BASELINE itself scores poorly, the recipe was never the problem and
# the whole strategy needs rethinking. That is why Phase 1 runs first.

# ---------------------------------------------------------------- cell 10: WHY DID THE ENGINE DIE
# 'Engine core initialization failed. See root cause above.' means the real
# error is far above, in the EngineCore child process. Surface it:
diagnose_log("logs/vllm.log")

# Common causes for THIS model, in the order worth checking:
#  1. Architecture unsupported - did cell 2d print Qwen3_5 registered: True?
#     Qwen3.5 is a hybrid Gated-DeltaNet + attention model and needs both the
#     multimodal class AND the linear-attention kernels present.
#  2. Hybrid/Mamba-style KV allocation. Linear-attention layers keep a
#     recurrent state, not a normal KV cache, so vLLM's hybrid allocator is
#     involved and often objects to prefix caching. Retry with:
#       serve("Qwen/Qwen3.5-4B", extra=["--no-enable-prefix-caching"])
#  3. Not enough KV memory at 33000 context. Drop to 8192 to test:
#       serve("Qwen/Qwen3.5-4B", max_len=8192)
#  4. A missing kernel package (flashinfer / attention backend) on sm_120.
#     The traceback will name the import if so.
#
# Change ONE thing at a time and re-read diagnose_log each time.

# ---------------------------------------------------------------- cell 11: the nvcc / FlashInfer fix
# ROOT CAUSE (confirmed from the log): the model loaded fine - 8.61 GiB
# weights, CUDA graphs captured, 73.42 GiB KV cache, 2,178,956 tokens. The
# engine died on the LAST warmup step:
#
#   Using FlashInfer for top-p & top-k sampling
#   ...
#   flashinfer/jit/core.py -> build() -> get_cuda_path()
#   RuntimeError: Could not find nvcc and default cuda_home='/usr/local/cuda'
#
# FlashInfer JIT-compiles its sampling kernel on first use. This image ships
# CUDA runtime libraries via pip but no toolkit at /usr/local/cuda, so nvcc is
# absent and the build fails. Nothing is wrong with the model or the venv.

# FIX 1 (preferred): do not use FlashInfer for sampling. No compiler needed.
# serve() now sets this automatically; just re-run the serve cell.
server = serve("Qwen/Qwen3.5-4B")

# Confirm the flag name actually exists in this vLLM build (0.29.0):
sh(VPY + ' -c "'
   "import vllm.envs as e;"
   "print([n for n in dir(e) if 'FLASHINFER' in n or 'SAMPLER' in n])\"")

# FIX 2 (only if fix 1 is not enough): give FlashInfer a real nvcc.
# The image has the nvidia-cuda-nvcc pip package, which ships nvcc inside
# site-packages rather than at /usr/local/cuda. Find it:
sh("which nvcc || true")
sh("ls /usr/local/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/nvcc 2>/dev/null || true")
sh("find / -name nvcc -type f -not -path '*/proc/*' 2>/dev/null | head -5")
# Then point CUDA_HOME at the directory CONTAINING bin/nvcc, e.g.
#   server = serve("Qwen/Qwen3.5-4B", env={
#       "CUDA_HOME": "/usr/local/lib/python3.13/site-packages/nvidia/cuda_nvcc"})
# Note the CUDA headers live in a SEPARATE pip package (nvidia-cuda-runtime),
# so a single CUDA_HOME may still not satisfy the compile. That is why fix 1
# is preferred: it removes the need to compile anything at all.

# If a JIT cache from the failed attempt is poisoned, clear it:
# sh("rm -rf ~/.cache/flashinfer")

# ---------------------------------------------------------------- cell 12: GPU memory / stale process fix
# ValueError: Free memory on device cuda:0 (81.27/94.97 GiB) on startup is less
# than desired GPU memory utilization (0.9, 85.48 GiB)
#
# 94.97 total, only 81.27 free -> ~13.7 GiB is already held. The FlashInfer fix
# worked; this is just leftover memory from the engine that died before it.
# vLLM reserves gpu_memory_utilization * TOTAL, not * free, so 0.9 asks for
# 85.48 GiB and there is not that much left.

gpu_free()        # see who is holding it
kill_stale()      # reap orphaned vLLM processes, then re-check

# serve() now defaults to gpu_util=0.80 (75.98 GiB), which fits inside 81.27
# even if a little memory is still held. 0.85 would be 80.7 GiB - too close to
# the edge to be worth it.
server = serve("Qwen/Qwen3.5-4B")

# Headroom check: at 0.90 the earlier run reported 73.42 GiB of KV cache and
# 2,178,956 tokens - 66x concurrency at 33K. At 0.80 that drops to roughly
# 64 GiB, still ~1.9M tokens. Nowhere near a constraint for this eval.
#
# If memory is STILL short, something outside this notebook owns the GPU.
# gpu_free() lists the pids; nothing else here can free those.
