# MoLab runbook - CS6013 Week 05.
#
# Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition, ~96 GB.
# That changes the rules compared with Kaggle's T4s:
#   - Blackwell is sm_120: NATIVE bf16, so our bf16 restore serves under
#     `--dtype auto` with no override. No more `--dtype half` fudge.
#   - 96 GB holds the 8.5 GB model plus a 33K-token KV cache with room to
#     spare, so we can run the REAL eval configuration, not a proxy.
#   - High concurrency is affordable, which is what makes a 50-200 question
#     eval take minutes instead of hours.
#   - sm_120 needs CUDA 12.8+ wheels. The submitted pyproject.toml declares
#     CUDA 12.6 because the SPEC requires that - it describes the graders'
#     environment. Do NOT "fix" pyproject.toml to match MoLab.
#
# ORDER MATTERS. Session length is unknown, so this is sequenced by value:
# the uncompressed baseline comes first because without it no other number
# on this page means anything. We have never measured it.
#
# Paste each block into its own cell. Run one, read the output, then decide.

# ---------------------------------------------------------------- cell 1: env
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!df -h . | tail -2
!free -g | head -2
import torch
print("torch", torch.__version__, "| capability", torch.cuda.get_device_capability(),
      "| bf16 supported:", torch.cuda.is_bf16_supported())
# Expect capability (12, 0) and bf16 True. If bf16 is False you are not on the
# Blackwell card and the rest of this runbook's assumptions do not hold.

# ---------------------------------------------------------------- cell 2: deps
!pip install -q vllm datasets openai
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__)
# Confirm vLLM actually registers the multimodal Qwen3.5 class. If this prints
# False, vLLM is too old and NOTHING below will serve - fix this first.
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
print("Qwen3_5ForConditionalGeneration registered:",
      "Qwen3_5ForConditionalGeneration" in archs)
print([a for a in archs if "Qwen3" in a])

# ---------------------------------------------------------------- cell 3: repo
!git clone https://github.com/advay333/CS6013.git ./CS6013 2>/dev/null || git -C ./CS6013 pull
%cd CS6013/23B1225
!python tests/test_packing.py | tail -3
!python tests/test_math_grading.py | tail -3
# Both must say ALL PASS. The grading tests matter as much as the packing ones:
# a grader bug and a damaged model look identical from the accuracy column.

# ================================================================
# PHASE 1 - THE BASELINE. Do this before anything else.
#
# Every quality number we have ever produced is uninterpretable because we
# have no denominator. A 1.6/10 leaderboard score could mean the recipe
# destroyed the model, or it could mean the base model scores 2.0 on that
# hidden set. We do not know which. This cell settles it.
# ================================================================

# ---------------------------------------------------------------- cell 4: serve the UNCOMPRESSED model
import subprocess, time, os, requests

os.makedirs("logs", exist_ok=True)

def serve(model_path, name="Qwen/Qwen3.5-4B", max_len=33000, port=8000,
          log="logs/vllm.log", extra=None):
    """Launch vLLM detached and wait for /health. Returns the Popen handle."""
    cmd = ["python", "-m", "vllm.entrypoints.openai.api_server",
           "--model", model_path, "--served-model-name", name,
           "--tensor-parallel-size", "1",
           "--dtype", "auto",              # Blackwell: bf16 native, no override
           "--max-model-len", str(max_len),
           "--gpu-memory-utilization", "0.90",
           "--port", str(port)] + (extra or [])
    print(" ".join(cmd))
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    for i in range(180):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"server up after ~{i*10}s"); return p
        except Exception:
            pass
        if p.poll() is not None:
            print("SERVER DIED - last 40 lines:")
            print("".join(open(log).readlines()[-40:]))
            return None
        time.sleep(10)
    print("timed out; check", log)
    return p

server = serve("Qwen/Qwen3.5-4B")     # downloads ~8.7 GB the first time

# ---------------------------------------------------------------- cell 5: BASELINE numbers
!mkdir -p results
# Full official token budget - we can afford it on this card.
!python evaluation/run_math_eval.py --dataset gsm8k --limit 100 \
    --max-new-tokens 32000 --concurrency 16 \
    --output results/w05_baseline_gsm8k.json

!python evaluation/run_math_eval.py --dataset math500 --limit 100 \
    --max-new-tokens 32000 --concurrency 16 \
    --output results/w05_baseline_math500.json

# WRITE THESE INTO EXPERIMENT_LOG.md IMMEDIATELY. This is the single most
# valuable measurement in the project and it must survive the session.

# ---------------------------------------------------------------- cell 6: stop
server.terminate(); server.wait(timeout=120); print("stopped")

# ================================================================
# PHASE 2 - What did Week04 actually cost us?
# Same eval, same sampling, on the submitted 40% RTN checkpoint.
# The gap between this and Phase 1 is the quality budget we are working with.
# ================================================================

# ---------------------------------------------------------------- cell 7: fetch + decompress Week04
W04 = "advay333/23B1225-Week04-Compression-40-Submission01"
from huggingface_hub import snapshot_download
snapshot_download(W04, local_dir="./ckpt_w04_compressed")

!cd Week04/Compression_40/Submission01 && python decompress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path ../../../ckpt_w04_compressed \
    --output_path ../../../restored_w04
!du -sh restored_w04

# ---------------------------------------------------------------- cell 8: serve + eval Week04
server = serve("./restored_w04")
!python evaluation/run_math_eval.py --dataset gsm8k --limit 100 \
    --max-new-tokens 32000 --concurrency 16 \
    --output results/w05_rtn40_gsm8k.json
!python evaluation/run_math_eval.py --dataset math500 --limit 100 \
    --max-new-tokens 32000 --concurrency 16 \
    --output results/w05_rtn40_math500.json
server.terminate(); server.wait(timeout=120)

# ---------------------------------------------------------------- cell 9: the comparison
import json, glob
from pathlib import Path
rows = []
for f in sorted(glob.glob("results/w05_*.json")):
    s = json.load(open(f))["summary"]
    rows.append((Path(f).stem, s["dataset"], s["accuracy"], s["parse_rate"],
                 s["truncation_rate"], s["mean_completion_tokens"]))
print(f"{'run':<28}{'dataset':<10}{'acc':>7}{'parse':>8}{'trunc':>8}{'tok':>9}")
for r in rows:
    print(f"{r[0]:<28}{r[1]:<10}{r[2]:>7.3f}{r[3]:>8.3f}{r[4]:>8.3f}{r[5]:>9.0f}")

# How to read this:
#   accuracy gap baseline -> rtn40   = what RTN int4 cost us. This is the
#                                      number GPTQ has to win back.
#   parse_rate collapse              = damaged output format, the early signal.
#   truncation_rate up + tokens up   = repetition loops, the failure mode that
#                                      the 32K budget makes expensive.
# If the BASELINE itself scores poorly, the problem was never our recipe and
# the whole strategy needs rethinking. That is why Phase 1 runs first.
