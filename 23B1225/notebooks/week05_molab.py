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

# ---------------------------------------------------------------- cell 2a: DIAGNOSE the torch install
# If `import vllm` raised
#     TypeError: Config() got an unexpected keyword argument 'deprecated'
# the fault is INSIDE torch, not vLLM: torch/_dynamo/config.py calls Config()
# with a kwarg that torch/utils/_config_module.py does not accept. A coherent
# torch cannot do that. It means two torch versions are layered in the same
# site-packages - exactly what a partial overwrite by `pip install vllm` does.
sh("ls -d /usr/local/lib/python3.13/site-packages/torch* 2>/dev/null")
sh('pip list 2>/dev/null | grep -iE "^(torch|vllm|triton|nvidia-cuda)"')
sh(sys.executable + ' -c "'
   "import torch, inspect;"
   "from torch.utils._config_module import Config;"
   "print('torch', torch.__version__, torch.__file__);"
   "print('Config sig:', inspect.signature(Config.__init__))\"")
# If 'deprecated' is absent from that signature the install is mixed -> cell 2b.

# ---------------------------------------------------------------- cell 2b: FIX - isolated venv (RECOMMENDED)
# Do NOT repair the system torch in place. /usr/local is the managed image;
# clobbering its torch is how you lose the rest of the environment. Build a
# clean venv and let vLLM pull its own matching torch.
VENV = Path.home() / "vllmenv"
VPY = str(VENV / "bin" / "python")

sh(f"{sys.executable} -m venv {VENV}")
sh(f"{VPY} -m pip install -q -U pip setuptools wheel")
# NOT quiet: you want to see which torch the resolver picks.
sh(f"{VPY} -m pip install vllm datasets openai")
sh(f"{VPY} -c \"import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)\"")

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

# ---------------------------------------------------------------- cell 4: serve helper
import time

import requests

os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)


def serve(model_path, name="Qwen/Qwen3.5-4B", max_len=33000, port=8000,
          log="logs/vllm.log", extra=None, wait_s=1800):
    """Launch vLLM detached and block until /health answers."""
    cmd = [VPY, "-m", "vllm.entrypoints.openai.api_server",
           "--model", str(model_path), "--served-model-name", name,
           "--tensor-parallel-size", "1",
           "--dtype", "auto",            # Blackwell: bf16 is native
           "--max-model-len", str(max_len),
           "--gpu-memory-utilization", "0.90",
           "--port", str(port)] + (extra or [])
    print(" ".join(cmd))
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    for i in range(wait_s // 10):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"server up after ~{i * 10}s")
                return p
        except Exception:
            pass
        if p.poll() is not None:
            print("SERVER DIED - last 40 log lines:")
            print("".join(open(log).readlines()[-40:]))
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
