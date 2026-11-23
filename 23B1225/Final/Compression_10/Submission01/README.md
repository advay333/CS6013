# CS6013 Efficient AI - Final, Submission 01, 10% compression target

Roll number **23B1225**. Base model **Qwen/Qwen3.5-4B** (multimodal checkpoint).

**Dtype transition: `torch.bfloat16` -> entropy-coded integer codes (`uint8` byte stream, about 1.65 bits per weight on average) with `float16` scales, restored to `torch.bfloat16`.**

| Stage | Dtypes |
| --- | --- |
| Base model | `bfloat16`; the Gated-DeltaNet `linear_attn.A_log` and `linear_attn.norm.weight` tensors are `float32` |
| Compressed checkpoint | the 200 decoder linear weights as integer codes entropy-coded (rANS) into a `uint8` byte stream, with `int32` coder states and frequency tables, one `float16` step per output row and a packed `uint8` sign vector; the tied embedding / `lm_head` as 4-bit codes (rANS-coded `uint8`) with `float16` group scales and `uint8` zero points for a subset of vocabulary rows, their `int32` row indices, and one `float16` vector that every other row is restored to; one `float32` vector used to write the output head; all other tensors (norms, Gated-DeltaNet control tensors, the vision tower) as `bfloat16`, `linear_attn.A_log` as `float32` |
| Restored checkpoint | `bfloat16` everywhere except `linear_attn.A_log`, which stays `float32` as in the base model; `config.json` declares `bfloat16`; the output head is written as its own `lm_head.weight` (`tie_word_embeddings: false`) |

Compressed checkpoint:
<https://huggingface.co/advay333/23B1225-Final-Compression10-Submission01>

### This checkpoint

| | |
| --- | --- |
| Size against the evaluation baseline | **9.569%** of the 8.0585 GiB text baseline (target 10%) |
| Text tensors | 0.7711 GiB - these are what count toward the target |
| Vision tower | 0.6212 GiB - shipped so the checkpoint loads, excluded from the ratio |
| Weights file on disk | about 1.39 GiB (`model.safetensors`) |

---

## Setup

Linux, Python 3.12, an NVIDIA GPU with a CUDA 12.6 or newer driver. Dependencies are pinned in
`pyproject.toml` (PyTorch built for CUDA 12.6). From this directory:

```
uv sync
```

This creates `.venv` in this directory. Run the commands below with `.venv/bin/python`, or after
`source .venv/bin/activate`. Nothing needs to be built or installed as a package.

Optional, only for the training stages of `compress.py` (about 9x faster training; not needed
for decompression):

```
uv pip install --no-deps fla-core flash-linear-attention einops
```

### Resources

Measured on an RTX PRO 6000 (96 GiB):

| | |
| --- | --- |
| `compress.py` compression pass | about 15 minutes, 51.8 GiB peak GPU memory |
| `compress.py` recovery training and the stages around it | about 1.5 hours |
| `compress.py --train_a2` (adapter training, with the optional package above) | about 1.7 hours more |
| `decompress.py` | a few minutes; CPU is enough, no GPU required |

`decompress.py` needs enough RAM to hold the restored model; it decodes one tensor at a time.

## Usage

### Compress

```
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path /path/to/base/checkpoint \
    --output_path /path/to/compressed
```

- `--checkpoint_path` must be a local copy of the base model (a directory with `config.json`).
  `--model_name` is only a placeholder and is never used to find or download the model.
- With no other flags, `compress.py` runs the whole pipeline that built the submitted checkpoint,
  as listed in `compression/recipe.json`: it fetches a trained adapter, merges it into the base
  model, compresses the merged model, then runs a recovery training stage that updates only
  values already stored in the checkpoint (same size) and writes the output head. `--train_a2`
  trains the adapter here instead of fetching it.
- Inputs it fetches, each at a pinned commit (network access needed for compression, not for
  decompression): GPTQ / output-head calibration traces from the public Hugging Face dataset
  [advay333/23B1225-cs6013-traces](https://huggingface.co/datasets/advay333/23B1225-cs6013-traces);
  the adapter, its training set and the list of problems the recovery stage leaves out, from the
  same dataset (`final_compress/`). Until those are
  published, `compression/recipe.json` holds `@PIN` and `compress.py` stops with a message saying
  so before doing any work.
- Intermediate results go to `<output_path>.work` (or `--work_dir`); a rerun skips the stages that
  already finished.
- `--no_training` runs only the compression pass on `--checkpoint_path` as given.
- The run aborts before writing anything if the result would exceed the 10% size target.

### Decompress

```
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path /path/to/compressed \
    --output_path /path/to/restored
```

- `--checkpoint_path` is the compressed checkpoint directory, either produced by `compress.py` or
  downloaded from the Hugging Face link above.
- Nothing is downloaded. The configuration, tokenizer, chat template and processor files are all
  read from the compressed checkpoint; `--model_name` is only logged.
- `--output_path` receives a standard Hugging Face checkpoint directory in `bfloat16`, ready to
  serve with vLLM (`--dtype bfloat16`). Decompression also runs on CPU.

## Checkpoint contents

The compressed checkpoint is a self-contained Hugging Face style directory:

| File | Purpose |
| --- | --- |
| `model.safetensors` | all stored tensors (coded weights, scales, steps, unquantised tensors) |
| `compression_config.json` | per-tensor reconstruction metadata |
| `config.json` | architecture configuration |
| `generation_config.json` | generation defaults |
| `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` | tokenizer, copied from the base model |
| `chat_template.jinja` | chat template, copied from the base model |
| `preprocessor_config.json`, `video_preprocessor_config.json` | processor configuration, copied from the base model |

Nothing else is included: no source code, notebooks, logs or experiment outputs.

## Layout

```
compress.py               entry point: runs the pipeline in compression/recipe.json
decompress.py             entry point: runs decompression
compression/              all compression logic, the recipe and its configuration files
compression/training/     the training stages compress.py runs (adapter, merge, recovery)
decompression/            all decompression logic (imports nothing from compression/)
pyproject.toml            pinned dependencies
README.md
```

No manual source modification is required to run either pipeline.
