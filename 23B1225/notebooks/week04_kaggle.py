# Kaggle runbook - CS6013 Week 03, 40% compression target, submission 01.
#
# Settings: Accelerator = GPU T4 x2, Internet = On, Persistence off.
# Paste each block into its own cell. RUN ONE CELL, READ THE OUTPUT, THEN
# DECIDE. Never "run all" - each step is cheap or gates an expensive one.
#
# Expected wall clock end to end, if nothing breaks: ~75-105 min.
#   cell 5  packing tests          seconds
#   cell 6  budget prediction      ~1 min   (no weights downloaded)
#   cell 7  base model download    ~10-20 min  (8.7 GB)
#   cell 8  compress               ~15-25 min
#   cell 9  upload to HF           ~10-20 min  (~3.4 GB)  <-- BEFORE eval
#   cell 10 decompress             ~10 min
#   cell 11 long generation check  ~5-10 min
#
# Disk: base 8.7 GB + compressed 3.4 GB + restored 8.9 GB = ~21 GB.
# ALL of it goes in /kaggle/temp. /kaggle/working is capped at 20 GB.

# ---------------------------------------------------------------- cell 1: env
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /kaggle/working /kaggle/temp | tail -3
!free -g | head -2

# ---------------------------------------------------------------- cell 2: deps
# Pin transformers to the evaluation environment. Do NOT upgrade torch on
# Kaggle: ~3 GB per session and it risks a CUDA build mismatch. Record what
# you actually got instead.
!pip install -q -U "transformers==5.16.1" "accelerate>=1.14" safetensors huggingface_hub
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| capability", torch.cuda.get_device_capability())
# Benign: pip may print a resolver ERROR about google-adk needing
# google-cloud-bigquery-storage. Unrelated preinstalled package. Ignore.

# ---------------------------------------------------------------- cell 3: secrets + paths
from kaggle_secrets import UserSecretsClient
import os
sec = UserSecretsClient()
os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
GH_TOKEN = sec.get_secret("GH_TOKEN")
os.environ["HF_HOME"] = "/kaggle/temp/hf"          # NOT /kaggle/working (20 GB cap)

ROLL   = "23B1225"
HF_USER = "advay333"
MODEL  = "Qwen/Qwen3.5-4B"
HF_REPO = f"{HF_USER}/{ROLL}-Week04-Compression40-Submission01"

BASE       = "/kaggle/temp/base"
COMPRESSED = "/kaggle/temp/compressed_40"
RESTORED   = "/kaggle/temp/restored_fp16"
for p in (BASE, COMPRESSED, RESTORED):
    os.makedirs(p, exist_ok=True)
print("HF repo target:", HF_REPO)

# ---------------------------------------------------------------- cell 4: repo
!git clone -q https://{GH_TOKEN}@github.com/advay333/CS6013.git /kaggle/working/CS6013
# On later sessions use this instead:
# !git -C /kaggle/working/CS6013 pull
%cd /kaggle/working/CS6013/23B1225
SUB = "Week04/Compression_40/Submission01"

# ---------------------------------------------------------------- cell 5: cheap tests first
# If these fail, nothing downstream means anything. Seconds, CPU only.
!python tests/test_packing.py

# ---------------------------------------------------------------- cell 6: budget BEFORE any download
# Fetches only safetensors headers. Verifies vision tensors are matched and
# predicts the exact artifact ratio. Do not proceed if this says FAIL, or if
# the vision classifier matches nothing.
!python tools/inspect_model.py --model {MODEL} --names-only
!python tools/predict_budget.py --model {MODEL}
# Expected: vision matches 297 tensors under model.visual, architecture DENSE,
# predicted ratio 34.21% against the 40% target.

# ---------------------------------------------------------------- cell 7: download the base model
from huggingface_hub import snapshot_download
p = snapshot_download(MODEL, local_dir=BASE,
                      allow_patterns=["*.json", "*.safetensors", "*.txt",
                                      "tokenizer*", "*.jinja", "merges*", "vocab*"])
print("base at", p)
!du -sh {BASE}

# ---------------------------------------------------------------- cell 8: compress
# Aborts before saving if the artifact would exceed the 40% target.
!cd {SUB} && python compress.py \
    --model_name {MODEL} \
    --checkpoint_path {BASE} \
    --output_path {COMPRESSED}
!du -sh {COMPRESSED} && ls -la {COMPRESSED}

# ---------------------------------------------------------------- cell 9: UPLOAD NOW, before eval
# Nothing in /kaggle/temp survives the session. If the session dies mid-eval
# you keep the artifact and only lose the eval. Do this immediately.
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(HF_REPO, repo_type="model", private=False, exist_ok=True)
api.upload_folder(folder_path=COMPRESSED, repo_id=HF_REPO, repo_type="model")
print("uploaded:", f"https://huggingface.co/{HF_REPO}")
# The checkpoint must be PUBLIC and must contain ONLY what is needed to load,
# decompress and evaluate. No README, no source, no logs.

# ---------------------------------------------------------------- cell 10: decompress to fp16
!cd {SUB} && python decompress.py \
    --model_name {MODEL} \
    --checkpoint_path {COMPRESSED} \
    --output_path {RESTORED}
!du -sh {RESTORED} && ls {RESTORED}

# ---------------------------------------------------------------- cell 11: THE decisive check
# Coherent long reasoning, or a repetition loop? This is the fork everything
# else depends on, and it was never completed in the previous attempt.
import json, torch, transformers
from transformers import AutoConfig, AutoTokenizer

# Load through the MULTIMODAL class the checkpoint declares
# (Qwen3_5ForConditionalGeneration). Do NOT reach for AutoModelForCausalLM:
# vLLM registers only the multimodal class, so a text-only load would drop the
# model.visual.* tower and the checkpoint would not serve.
cfg = AutoConfig.from_pretrained(RESTORED, trust_remote_code=True)
arch = (cfg.architectures or [None])[0]
print("declared architecture:", arch)
cls = getattr(transformers, arch, None) or transformers.AutoModelForImageTextToText
print("loading with:", cls.__name__)

tok = AutoTokenizer.from_pretrained(RESTORED, trust_remote_code=True)
m = cls.from_pretrained(RESTORED, dtype=torch.float16,
                        device_map="auto", trust_remote_code=True).eval()

# The vision tower must have survived the round trip, or vLLM will reject this.
vis = [n for n, _ in m.named_parameters() if ".visual." in n]
print(f"vision tensors present after restore: {len(vis)}  (expected 297)")
assert vis, "VISION TOWER MISSING - do not upload this checkpoint"

Q = ("Let f(x) = x^3 - 6x^2 + 11x - 6. Find the sum of all real roots. "
     "Reason concisely, then give the final answer as \boxed{X}.")
text = tok.apply_chat_template([{"role": "user", "content": Q}],
                               add_generation_prompt=True,
                               enable_thinking=True, tokenize=False)
enc = tok(text, return_tensors="pt").to(m.device)
torch.manual_seed(42)
out = m.generate(**enc, max_new_tokens=4096, do_sample=True, temperature=1.0,
                 top_p=0.95, top_k=20, presence_penalty=None
                 if not hasattr(m.generation_config, "presence_penalty") else 1.5)
gen = out[0][enc["input_ids"].shape[-1]:]
txt = tok.decode(gen, skip_special_tokens=True)
print(txt[:3000])
print("\n--- diagnostics ---")
print("tokens generated :", len(gen), "of 4096")
print("hit the cap      :", len(gen) >= 4096, "  <-- truncation is the 32K proxy signal")
print("boxed present    :", "\boxed" in txt)
# Read the text. Coherent reasoning that reaches an answer = proceed.
# Repetition loops or word salad = the recipe damaged the model; record it in
# EXPERIMENT_LOG.md before changing anything.

# ================================================================
# OFFICIAL EVAL (optional) - run AFTER cell 10 (decompress).
#
# READ THIS FIRST. Two hard facts about running the real harness on Kaggle:
#
# 1. WE RESTORE TO BF16, AND T4 IS sm_75, WHICH HAS NO BF16.
#    vLLM will refuse `--dtype auto` on a bf16 checkpoint here with
#    "Bfloat16 is only supported on GPUs with compute capability of at
#    least 8.0". You MUST pass `--dtype half` on Kaggle. This is a T4
#    limitation only - the graders' GPUs run bf16 natively, and they use
#    `--dtype auto`, so this override is for local proxying ONLY. It also
#    means your Kaggle numbers are fp16 numbers, not bf16 numbers.
#
# 2. THIS IS SLOW. max_new_tokens is 32000 at temperature 1.0 on a T4.
#    Budget 20-45 min for ONE question. Keep `limit` at 1-3 and treat this
#    as a PLUMBING CHECK - proof the checkpoint serves under vLLM at all -
#    not as a measurement. The leaderboard is the real measurement.
#
# Installing vLLM reinstalls torch (~2.5 GB). Do it AFTER decompression, in
# this order, so it cannot disturb the run that produced the checkpoint.
# ================================================================

# ---------------------------------------------------------------- cell 12: install vLLM
!pip install -q vllm
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__,
      "| capability", torch.cuda.get_device_capability())
# If capability is (7, 5) you are on T4 -> --dtype half is mandatory below.

# ---------------------------------------------------------------- cell 13: eval repo + dataset
!git clone -q https://github.com/lavinianongbri/cs6013.git /kaggle/temp/evalrepo
!ls /kaggle/temp/evalrepo/evaluation
# The harness calls load_dataset(dataset_path, split="train") and expects the
# columns: Question, Correct Answer, Incorrect Answer 1..3, Subdomain.
# Idavidrein/gpqa is gated - accept its terms on HF while logged in, or point
# dataset_path at any mirror carrying those exact columns.

# ---------------------------------------------------------------- cell 14: serve the model
# Popen, not `!` - a `!` cell would block forever on a server process.
import subprocess, time, os, requests

os.makedirs("/kaggle/temp/logs", exist_ok=True)
log = open("/kaggle/temp/logs/vllm.log", "w")
server = subprocess.Popen([
    "python", "-m", "vllm.entrypoints.openai.api_server",
    "--model", RESTORED,
    "--served-model-name", "Qwen/Qwen3.5-4B",   # MUST match model_name in config.yaml
    "--tensor-parallel-size", "1",
    "--dtype", "half",                # <-- T4 override; graders use auto
    "--max-model-len", "8192",        # 33000 will likely OOM the KV cache on a
                                      # single T4. Raise once 8192 works.
    "--gpu-memory-utilization", "0.90",
    "--port", "8000",
], stdout=log, stderr=subprocess.STDOUT)

for i in range(120):                  # up to ~20 min for first load
    try:
        if requests.get("http://localhost:8000/health", timeout=2).status_code == 200:
            print(f"server up after ~{i * 10}s"); break
    except Exception:
        pass
    if server.poll() is not None:
        print("SERVER DIED - last 40 log lines:")
        print("".join(open("/kaggle/temp/logs/vllm.log").readlines()[-40:]))
        break
    time.sleep(10)
else:
    print("timed out; check /kaggle/temp/logs/vllm.log")

# ---------------------------------------------------------------- cell 15: point the config at our server
import yaml, pathlib
cfgp = pathlib.Path("/kaggle/temp/evalrepo/evaluation/configs/config.yaml")
cfg = yaml.safe_load(cfgp.read_text())
cfg["dataset_path"] = "Idavidrein/gpqa"     # or a mirror with the same columns
cfg["limit"] = 1                            # PLUMBING CHECK. Raise only if you
                                            # have the GPU hours to spend.
cfg["output"] = "/kaggle/working/eval_week04_c40.json"
cfg["max_new_tokens"] = 8192                # must be <= --max-model-len above
cfgp.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(yaml.safe_dump(cfg, sort_keys=False)[:600])

# ---------------------------------------------------------------- cell 16: run it
!cd /kaggle/temp/evalrepo/evaluation && python run_eval.py --config configs/config.yaml

# ---------------------------------------------------------------- cell 17: read the result
import json
r = json.load(open("/kaggle/working/eval_week04_c40.json"))
print(json.dumps({k: v for k, v in r.items() if k != "predictions"}, indent=2)[:1500])
# accuracy AND parse_rate both matter. parse_rate moves earlier than accuracy
# under quantisation damage - treat it as the primary iteration signal.

# ---------------------------------------------------------------- cell 18: stop the server
server.terminate(); server.wait(timeout=60)
print("server stopped")

# ---------------------------------------------------------------- cell 12: free the big one
# The restored model is regenerable from the compressed checkpoint in minutes.
!rm -rf {RESTORED} && df -h /kaggle/temp | tail -1
