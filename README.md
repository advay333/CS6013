# Compressing a 4-billion-parameter reasoning model to 10–20% of its size

CS6013 (Efficient AI) course project, roll number 23B1225, autumn 2026.

The task: take **Qwen3.5-4B**, an open language model that solves maths problems by "thinking out loud" before answering, and store it in a fraction of its original size:
- **Original size:** 8.06 GiB (2 bytes per weight).
- **Targets:** at most 40%, 20% or 10% of that.

The course then restores every submission to a normal model and scores it on competition maths problems; the final evaluation used recent HMMT problems. The goal is to lose as little accuracy as possible at each size.

This README gives the overview. The full record of every run (what we expected, what happened, what failed) is [`23B1225/EXPERIMENT_LOG.md`](23B1225/EXPERIMENT_LOG.md).

---

## Why the repository looks repetitive

The layout is dictated by the course's submission rules, not by good software design.

- **Graders run each folder on its own.** Every submission is a folder `<roll>/<Week or Final>/Compression_<target>/SubmissionNN/`. The graders clone that one folder, install it with `uv sync` and run its `compress.py` and `decompress.py`. A folder may not import anything from outside itself, so **each submission carries its own full copy of the code**.
- **Compression and decompression may not share code.** Inside a folder, `decompression/` must not import from `compression/`. The file readers and decoders therefore exist twice in the same folder.
- **Submitted folders are frozen.** Once a week's folder was handed in it was never edited, so the history of the project is visible as a series of near-copies:

  | folder | what it is |
  |---|---|
  | `Week01`, `Week04`–`Week06`, `Week08` | weekly submissions. There is no Week02, 03 or 07: Week07's work was renamed Week08 |
  | `Final/Compression_{10,20}` | the final submission, the one that counts |

- **Shared research code lives once, outside the submissions.** `evaluation/`, `training/`, `tools/`, `notebooks/`, `tests/` and `data/` are used to run experiments and are never submitted.

When reading the code, start with `23B1225/Final/Compression_20/Submission01/`; the other submission folders are earlier versions of it.

---

## What we found, in one paragraph

Compressing this model mostly does not make it worse at maths. **It makes it worse at stopping.** The model writes up to 32,000 tokens of reasoning before it must give an answer. A compressed model hesitates more ("Wait, …"), writes longer, and more often runs out of room before writing its answer, which then counts as wrong. On a 30-problem AIME set, a simply rounded 40% model lost 43 points of accuracy, all from unfinished answers: every answer it did give was correct, exactly as for the original. Most of the project went into two things: storing the weights more accurately for the same number of bytes, and teaching the model to finish.

---

## Techniques

Ordered roughly as we adopted them. "Kept" means it is in the final submission.

### Storing the weights in fewer bits

| technique | plain-language idea | status |
|---|---|---|
| **Round-to-nearest (RTN)** | store each weight as a 4-bit (or 3-, 2-bit) integer plus a shared scale per group of 64–128 weights | baseline; the simplest version of this lost 43 points on AIME at 40% |
| **GPTQ / GPTQv2** | round weights one column at a time and adjust the not-yet-rounded weights to cancel the error, measured on real model activations. GPTQv2 matches each layer to the *original* model's outputs, so errors from earlier layers don't pile up | kept (GPTQv2) |
| **AWQ** | scale input channels that carry large activations before rounding | used through the midterm; very small gain; dropped with the new code below |
| **Mixed precision from a sensitivity sweep** | quantise one part of the model at a time, measure how much its outputs change, then give more bits to sensitive parts under a fixed byte budget (a knapsack problem) | kept: the final 20% keeps this per-tensor byte allocation |
| **Vocabulary pruning** | the output layer has a row for each of 248,320 tokens. We keep 62,334 rows that actually appear in English maths text; the rest share one stand-in vector | kept |
| **Entropy coding (rANS)** | after rounding, some integers are far more common than others; a lossless coder stores common values in fewer bits (like a zip file, but designed for this) | kept |
| **Rotation + entropy-coded scalar quantisation ("rot_ecsq")** | multiply each weight matrix by a random ±1 Hadamard rotation so outliers are spread out, choose one step size per row, round with GPTQv2, entropy-code the result. At the same bytes this cut the proxy KL score (below) by ~25% compared with the previous code | kept (final 10% and 20%) |
| **Ternary weights** | weights in {−s, 0, +s} for the 10% target | midterm 10% only; it scored 0 |

**What "size" means here.** Size is how big the stored file is. The decompressor turns it back into a normal 16-bit model before it runs, so **these submissions do not make the model run faster or use less GPU memory**. That was outside the final brief (the course's optional speed track was dropped after the midterm).

### Teaching the compressed model to finish

| technique | plain-language idea | status |
|---|---|---|
| **Hesitation penalty** | lower the score of six "hesitation" tokens ("Wait", " Wait", " wait", "Actually", " Actually", "Maybe") by a fixed amount at every step. We build this into the output layer's weights, so the graders' unmodified server applies it. The TAs confirmed this was allowed | kept (−3 at 20%, −5 at 10%) |
| **Concise self-distillation** | sample the original model many times, keep its *shortest correct* solution per problem (1,460 problems, capped at 24K tokens), and fine-tune the original model on them with LoRA (a small add-on of trainable weights). Merge, then compress | kept (the "A2" model, base of both final submissions) |
| **Zero-byte recovery training (10% only)** | after compressing, train only numbers the file already stores (one scale per weight row, the normalisation layers) to match the uncompressed model's outputs. Better quality, same file size | kept at 10% |
| **Pushing the "stop thinking" token up** | the obvious alternative to a hesitation penalty | did not help (−2.9 points, not significant) |

### Measuring quality cheaply and honestly

- **The graders' own settings, several samples.** Every comparison uses the graders' decoding settings, at least 2 samples per problem where possible, and paired statistics per problem: bootstrap confidence intervals and sign-flip tests. One run on 50 problems has a standard deviation of about 3–4 points even for the uncompressed model.
- **Proxy KL score.** A score that compares the compressed and original model's next-token probabilities on saved reasoning traces, to screen recipes in minutes instead of hours (`evaluation/proxy_kl.py`).
- **Termination vs reasoning split.** A decomposition of every accuracy loss into "did not finish" and "finished but wrong".

---

## Results

Accuracy is the fraction of problems answered correctly. The uncompressed model is "base". All runs use the graders' decoding: temperature 1.0, 32,000-token limit.

**Midterm**, scored by the course on 50 HMMT problems, one sample each. Base scored 43.5 ± 4.12.

| target | our score |
|---|---|
| 40% | 34 |
| 20% | 38 |
| 10% | 0 |

**Final submissions**, measured by us:

| | size | HMMT, 153 problems | 258 problems never trained on (AIME 2025/26, BeyondAIME, OlymMATH) |
|---|---|---|---|
| base | 100% | 0.466 (8 samples) | 0.566 (1 sample) |
| **final 20%** | **19.18%** | **0.542** (2 samples), +0.077, p = 0.001 | **0.651**, +0.085, p = 0.005 |
| final 10% | 9.57% | 0.098 (1 sample) | 0.058 |

How to read these numbers:

- **The 20% model scores above the uncompressed model** on both sets. The gain comes from finishing more often (unfinished answers drop from 50% to 17% on HMMT). When it does answer, it is wrong more often than base.
- **The HMMT number is flattering.** The fine-tuning data included solutions to about 92 of the 153 HMMT problems. The 258-problem set contains none of its training problems, so that is the fairer comparison.
- We have not compared the final 20% against the uncompressed model *with* the hesitation penalty, or against the fine-tuned model before compression. So we cannot say how much compression alone costs.
- **The 10% model is far below base.** Longer recovery training and a stronger penalty took it from 0.039 to 0.098 on HMMT over our first 10% build. It still mostly reasons incorrectly.

The submitted checkpoints are on Hugging Face:
- [advay333/23B1225-Final-Compression20-Submission01](https://huggingface.co/advay333/23B1225-Final-Compression20-Submission01)
- [advay333/23B1225-Final-Compression10-Submission01](https://huggingface.co/advay333/23B1225-Final-Compression10-Submission01)

The reasoning traces and calibration data are in the dataset [advay333/23B1225-cs6013-traces](https://huggingface.co/datasets/advay333/23B1225-cs6013-traces).

---

## Things that did not work

These are recorded in the log because they shaped the final design:

- **AWQ on top of GPTQv2** improved the layer-wise error by about 0.1% of what GPTQv2 already gained. It did shorten outputs at 40%.
- **Lower proxy error did not always mean higher accuracy.**
  - The new rot_ecsq code cut the proxy error by 25% but did not measurably raise HMMT accuracy at 20%.
  - A second round of 10% recovery training lowered the proxy error further but scored slightly worse.
- **The stop-thinking probability as a predictor.** It ranks models reasonably but does not predict, problem by problem, which outputs will run out of room.
- **Below 2 bits per weight, simple compression destroys the model.** Our ternary 10% midterm submission scored 0. Every useful 10% result needed training.
- **A small trainable add-on stored inside the 10% file** (LoRA) improved quality by about as much as the extra bytes would have cost elsewhere, so it was not shipped.

---

## Repository map (`23B1225/`)

| path | contents |
|---|---|
| `Final/Compression_{20,10}/Submission01/` | the final submissions: `compress.py` (fine-tune → merge → compress, and for 10% the recovery training) and `decompress.py` |
| `Week*/` | earlier weekly submissions, frozen as submitted |
| `evaluation/` | maths evaluation, proxy KL, paired statistics, sensitivity sweep |
| `training/` | LoRA / full fine-tuning, distillation and recovery trainer; merge; SFT data builder |
| `tools/` | bit allocation, size prediction, vocabulary census, hesitation-penalty fitting, plots |
| `notebooks/` | the GPU runbooks, one per experiment (marimo, run on a single RTX PRO 6000) |
| `tests/` | unit and end-to-end tests on a tiny version of the model |
| `data/` | pinned problem pools, recipes, vocabulary keep-lists |
| `results/`, `logs/` | outputs: summaries, tables, plots. Large raw traces are on Hugging Face |
| `EXPERIMENT_LOG.md` | the dated record of every run |

**Running a submission.** Each submission folder has its own README with setup and usage. Linux, Python 3.12, `uv sync`, then:

```
python compress.py --model_name Qwen-3.5-4B --checkpoint_path <base model dir> --output_path <out>
python decompress.py --model_name Qwen-3.5-4B --checkpoint_path <out> --output_path <restored>
```
