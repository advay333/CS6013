# CS6013 Efficient AI - Week 07, Submission 02, 20% compression target

Roll number **23B1225**. Base model **Qwen/Qwen3.5-4B** (multimodal checkpoint).

**Dtype transition: `torch.bfloat16` -> mixed `int3` / `int4` (entropy-coded into a `uint8` byte stream), restored to `torch.bfloat16`.**

| Stage | Dtypes |
| --- | --- |
| Base model | `bfloat16`; the Gated-DeltaNet `linear_attn.A_log` and `linear_attn.norm.weight` tensors are `float32` |
| Compressed checkpoint | quantised weights as 3-bit or 4-bit integer codes, entropy-coded (rANS) into a `uint8` byte stream with `int32` coder states and frequency tables, with `float16` group scales and packed `uint8` zero points (plus, for some tensors, a `float16` per-input-channel pre-scale); the tied embedding / `lm_head` stores 4-bit codes for a subset of vocabulary rows, their `int32` row indices, and one `float16` vector that every other row is restored to; unquantised tensors (including the vision tower) as `bfloat16`; `linear_attn.A_log` as `float32` |
| Restored checkpoint | `bfloat16` everywhere except `linear_attn.A_log`, which stays `float32` as in the base model; `config.json` declares `bfloat16` |

Compressed checkpoint:
<https://huggingface.co/advay333/23B1225-Week07-Compression20-Submission02>

### This checkpoint

| | |
| --- | --- |
| Size against the evaluation baseline | **{{SIZE_FRAC}}%** of the 8.0585 GiB text baseline (target 20%) |
| Text tensors | {{TEXT_GIB}} GiB - these are what count toward the target |
| Vision tower | 0.6212 GiB - shipped so the checkpoint loads, excluded from the ratio |
| Weights file on disk | about {{TOTAL_GIB}} GiB |

---

## Setup

Linux, Python 3.12. Dependencies are pinned in `pyproject.toml` to the course
evaluation environment (PyTorch built for CUDA 12.9). From this directory:

```
uv sync
```

This creates `.venv` in this directory. Run the commands below with
`.venv/bin/python`, or after `source .venv/bin/activate`. Nothing needs to be
built or installed as a package.

### Resources

Measured on the run that produced this checkpoint (RTX PRO 6000, 96 GiB):

| | |
| --- | --- |
| `compress.py` | about {{COMPRESS_MIN}} minutes, {{PEAK_GIB}} GiB peak GPU memory |
| `decompress.py` | a few minutes, CPU only, no GPU required |

`decompress.py` needs enough RAM to hold the restored model; it decodes one
tensor at a time rather than building a second full state dict.

## Usage

### Compress

```
python compress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path /path/to/base/checkpoint \
    --output_path /path/to/compressed
```

- `--checkpoint_path` is a local copy of the base model. If that path does not
  exist, the base model is downloaded from Hugging Face using `--model_name`.
- The defaults reproduce the submitted checkpoint. No other flags and no manual
  steps are needed. The calibration traces are too large for this folder: they
  are downloaded automatically, at a pinned revision, from the public Hugging
  Face dataset
  [advay333/23B1225-cs6013-traces](https://huggingface.co/datasets/advay333/23B1225-cs6013-traces),
  so compression needs network access (decompression does not).
- A CUDA GPU is expected. The run aborts before writing anything if the
  result would exceed the 20% size target; the shipped checkpoint
  measures {{SIZE_FRAC}}%.

### Decompress

```
python decompress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path /path/to/compressed \
    --output_path /path/to/restored
```

- `--checkpoint_path` is the compressed checkpoint directory, either produced by
  `compress.py` or downloaded from the Hugging Face link above.
- Nothing is downloaded. The configuration, tokenizer, chat template and
  processor files are all read from the compressed checkpoint; `--model_name` is
  accepted for interface compatibility and only logged, so any string works
  (including one that is not a valid Hugging Face repository id).
- `--output_path` receives a standard Hugging Face checkpoint directory, ready to
  serve with vLLM (`--dtype bfloat16`). Decompression also runs on CPU.

## Checkpoint contents

The compressed checkpoint is a self-contained Hugging Face style directory:

| File | Purpose |
| --- | --- |
| `model.safetensors` | all stored tensors (entropy-coded codes, scales, zero points, pre-scales, unquantised tensors) |
| `compression_config.json` | per-tensor reconstruction metadata |
| `config.json` | architecture configuration |
| `generation_config.json` | generation defaults |
| `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` | tokenizer, copied from the base model |
| `chat_template.jinja` | chat template, copied from the base model |
| `preprocessor_config.json`, `video_preprocessor_config.json` | processor configuration, copied from the base model |

Nothing else is included. No source code, notebooks, logs or experiment
outputs are shipped with the checkpoint.

## Layout

```
compress.py               entry point: builds the configuration, runs compression
decompress.py             entry point: runs decompression
compression/              all compression logic and the recipe
decompression/            all decompression logic (imports nothing from compression/)
pyproject.toml            pinned dependencies
README.md
```

No manual source modification is required to run either pipeline.
