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

# ---------------------------------------------------------------- cell 12: free the big one
# The restored model is regenerable from the compressed checkpoint in minutes.
!rm -rf {RESTORED} && df -h /kaggle/temp | tail -1
