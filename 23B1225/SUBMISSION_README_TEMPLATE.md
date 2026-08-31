# Week NN / Track T / target PP%

- Model: Qwen/Qwen3.5-4B
- Config: `config.json`
- Recipe git SHA: see `PROVENANCE.json`
- Hugging Face checkpoint: <url>

## Size

| metric | bytes | % of bf16 baseline |
|---|---|---|
| baseline (published bf16 safetensors) | | 100.00 |
| artifact, sum(numel x itemsize) | | |
| artifact, on disk | | |

## Accuracy

| benchmark | n | accuracy | parseable-answer rate |
|---|---|---|---|

## Method

(one paragraph)

## Track 2 justification

(Only for Track 2 folders. State the kernel path: uniform affine group
quantisation at group size G maps onto a dequant-and-GEMM kernel of the
Marlin/Machete family; codes are byte-aligned and contiguous per output
channel; scales are one fp16 per group loaded into shared memory; no serial
decode, no data-dependent branching, no gather.)

## Reproduce

```bash
python evaluation/eval_submission.py --submission <this dir>/code.py --model Qwen/Qwen3.5-4B
```
