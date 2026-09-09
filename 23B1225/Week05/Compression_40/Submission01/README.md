# CS6013 Efficient AI - Submission 01, 40% compression target

Roll number **23B1225**. Base model **Qwen/Qwen3.5-4B** (multimodal checkpoint).

**Dtype transition: `torch.bfloat16` -> `int4` / `int8` (packed `uint8`), restored to `torch.bfloat16`.**

The base model publishes `bfloat16`; the compressed checkpoint stores packed
`uint8` codes with `float16` group scales; `decompress.py` reconstructs to
`bfloat16`.

Compressed checkpoint:
<https://huggingface.co/advay333/23B1225-Week05-Compression40-Submission01>

---

## Setup

Python >= 3.12, CUDA 12.6 compatible. From this directory:

```
pip install -e .
```

Dependency versions are pinned in `pyproject.toml` to match the course
evaluation environment.

## Usage

Compress a base checkpoint:

```
python compress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path /path/to/base/checkpoint \
    --output_path /path/to/compressed
```

Reconstruct a full `bfloat16` checkpoint from a compressed one:

```
python decompress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path /path/to/compressed \
    --output_path /path/to/restored_fp16
```

`--checkpoint_path` for `decompress.py` is the compressed checkpoint directory,
either produced by `compress.py` or downloaded from the Hugging Face link above.
`decompress.py` does not download the original model weights; `--model_name` is
used for configuration and tokenizer assets only, and even those are read from
the compressed checkpoint when it contains them.

`--output_path` receives a standard Hugging Face `bfloat16` checkpoint directory,
ready to serve with vLLM.

## Checkpoint contents

The compressed checkpoint is a self-contained Hugging Face style directory:

| File | Purpose |
| --- | --- |
| `model.safetensors` | packed `uint8` codes and `float16` scales |
| `compression_config.json` | per-tensor reconstruction metadata |
| `config.json` | base architecture configuration |
| `generation_config.json` | generation defaults |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` | tokenizer |
| `preprocessor_config.json` | processor, when the base checkpoint ships one |

Nothing else is included. No source code, notebooks, logs or experiment
outputs are shipped with the checkpoint.

## Layout

```
compress.py               entry point, argument parsing only
decompress.py             entry point, argument parsing only
compression/              all compression logic
decompression/            all decompression logic
pyproject.toml
```

No manual source modification is required to run either pipeline.
