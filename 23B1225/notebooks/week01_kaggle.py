# Kaggle notebook for CS6013 Week 01.
# Settings: Accelerator = GPU T4 x2, Internet = On, Persistence = Variables and Files (off).
# Paste each block into its own cell.

# ---------------------------------------------------------------- cell 1: env
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /kaggle/working /kaggle/temp | tail -3
!free -g | head -2
# T4 is sm_75: fp16 tensor cores, INT8/INT4 paths, NO native bf16.
# Do compression math in fp16. The official eval runs bf16, so re-check any
# borderline config there before trusting a local number.

# ---------------------------------------------------------------- cell 2: deps
# The template pyproject asks for transformers>=5.13 / torch>=2.11. Kaggle's
# base image lags; pin explicitly and record what you actually got.
!pip install -q -U "transformers>=5.13" "accelerate>=1.14" "datasets>=5.0" huggingface_hub
import torch, transformers
print(torch.__version__, transformers.__version__, torch.cuda.get_device_capability())

# ---------------------------------------------------------------- cell 3: secrets + repo
from kaggle_secrets import UserSecretsClient
sec = UserSecretsClient()
HF_TOKEN = sec.get_secret("HF_TOKEN")
GH_TOKEN = sec.get_secret("GH_TOKEN")          # PAT with repo scope
GH_USER  = "YOUR_GITHUB_USERNAME"
ROLL     = "YOUR_ROLL_NO"

import os
os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HF_HOME"] = "/kaggle/temp/hf"      # NOT /kaggle/working (20 GB cap)

!git clone -q https://{GH_TOKEN}@github.com/{GH_USER}/CS6013.git /kaggle/working/CS6013
%cd /kaggle/working/CS6013

# ---------------------------------------------------------------- cell 4: cheap tests first
!python tests/test_roundtrip.py

# ---------------------------------------------------------------- cell 5: the denominator
!python tools/measure_baseline.py --model Qwen/Qwen3.5-4B

# ---------------------------------------------------------------- cell 6: smoke test on a tiny model
# Never debug the pipeline on the 4B. Prove it end to end on a small sibling
# first: same code path, ~3 minutes instead of ~90.
!python evaluation/eval_submission.py \
    --submission code.py \
    --model Qwen/Qwen3-0.6B \
    --limit 1 \
    --work-dir /kaggle/temp/smoke

# ---------------------------------------------------------------- cell 7: the real compress
import json, torch
from recipe.pipeline import compress
from recipe.artifact import audit

cfg = json.load(open("configs/w4g128_e8.json"))
stats = compress("Qwen/Qwen3.5-4B", "/kaggle/temp/w01/compressed.pt",
                 cfg, device="cuda", target_pct=40.0)
audit("/kaggle/temp/w01/compressed.pt", stats["baseline_bytes"])
# Both on_disk_pct and logical_pct must be under 40. If either is not, stop
# here and change the config; do not spend the eval hours.

# ---------------------------------------------------------------- cell 8: restore + evaluate
from recipe.pipeline import restore
restore("Qwen/Qwen3.5-4B", "/kaggle/temp/w01/compressed.pt", "/kaggle/temp/w01/restored")

!python evaluation/run_eval.py \
    --model /kaggle/temp/w01/restored \
    --benchmarks gpqa mmlu_pro \
    --limit 25 \
    --batch-size 1 \
    --dtype bfloat16 \
    --device-map auto \
    --output-dir /kaggle/working/results/week01

# ---------------------------------------------------------------- cell 9: format compliance
# The eval extracts \boxed{X} from free generation. A model that stops emitting
# the format scores zero regardless of what it knows. Track this separately.
import json, glob, re
BOXED = re.compile(r"\\boxed\s*\{\s*([A-Za-z])\s*\}")
for path in glob.glob("/kaggle/working/results/week01/*.json"):
    d = json.load(open(path))
    preds = d.get("predictions", [])
    if not preds:
        continue
    ok = sum(1 for p in preds if BOXED.search(p.get("response", "")))
    print(f"{path}: parseable {ok}/{len(preds)} = {100*ok/len(preds):.1f}%")

# ---------------------------------------------------------------- cell 10: publish
from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
REPO = f"{'YOUR_HF_USERNAME'}/{ROLL}-Week01-Track1-40-Submission01"
api.create_repo(REPO, private=False, exist_ok=True)
api.upload_file(path_or_fileobj="/kaggle/temp/w01/compressed.pt",
                path_in_repo="compressed.pt", repo_id=REPO)
api.upload_file(path_or_fileobj="configs/w4g128_e8.json",
                path_in_repo="config.json", repo_id=REPO)
print("https://huggingface.co/" + REPO)
