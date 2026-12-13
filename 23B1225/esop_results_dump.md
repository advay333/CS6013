# ESOP results dump: Qwen3.5-4B compression project (CS6013, roll 23B1225)

Compiled 2026-11-28 from the repo, the logs and saved outputs. Nothing new was run on a GPU.

## Conventions

**Labels**
- **MEASURED** means the number comes from a run.
- **COMPUTED** means it comes from a formula, which is shown.
- **NOT AVAILABLE** means no file in the repo has it.

**Paths**
- Paths are relative to `6013/23B1225/` unless they start with `/`.
- Root docs (`MIDTERM.md`, `FINAL_PLAN.md`, `CLAUDE_CONTEXT.md`) live in the project root, one level above `6013/`.
- `LOG:n` means `EXPERIMENT_LOG.md` line n.

**Rounding**
- Numbers are given as they appear in the source, with no further rounding.
- Values the new scripts computed are rounded as stated.

**Scripts written for this dump.** All three read existing files only.

| script | reads | writes |
|---|---|---|
| `tools/esop_trace_stats.py` | saved generations in `results/` | `results/esop/trace_stats.json` |
| `tools/esop_param_traffic.py` | `tests/fixtures/qwen35_4b_{config,tensors}.json`, `results/meta/hdr_*.json` | `results/esop/param_traffic.json` |
| `tools/esop_bytes_per_problem.py` | the two JSONs above plus the saved generations | `results/esop/bytes_per_problem.json` |

`esop_trace_stats.py` covers token lengths, the max-length rate, marker counts and the gold-in-trace check. `esop_param_traffic.py` covers the parameter census, KV and state sizes, and weight bytes per token.

**Which generations exist locally.** Saved per-sample generations exist in `results/` for these runs only:
- base on the HMMT pool;
- base and 8 Week06–08 models on the dev set (123 problems × 2 seeds);
- base and 5 Week05/06 models on the "322 set" (AIME24 + AIME25 + MATH-500 levels 4–5, seed 42).

The final-phase models (C1 sub20, A1, A2, the submitted 20% and 10%, the penalty runs) have only **summary tables** locally. Their generations are on the HF dataset `advay333/23B1225-cs6013-traces` and were **not** downloaded. Every section F number for those models therefore comes from the logged summaries.

---

## A. Model and evaluation setup

### A1. Model, dtype and baseline size

**Base model**
- `Qwen/Qwen3.5-4B`, the multimodal checkpoint. Architecture class `Qwen3_5ForConditionalGeneration` (LOG:120).
- Local snapshot `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (`results/fin_a2_merge_*.json`, field `base`).

**Baseline dtype**
- bf16. `config.json` says `"dtype": "bfloat16"` (`tests/fixtures/qwen35_4b_config.json`).
- Exceptions: `linear_attn.A_log` (24 tensors) and `linear_attn.norm.weight` are fp32 (README of `Final/Compression_20/Submission01`).

**Baseline size in bytes** (MEASURED from the safetensors headers, `tests/fixtures/qwen35_4b_tensors.json`; summed by `tools/esop_param_traffic.py`)

| part | bytes |
|---|---|
| whole hub checkpoint | 9,319,737,856 |
| text only (no vision, no `mtp.*`) | 8,411,510,272 (7.834 GiB) |
| `mtp.*` (1-layer multi-token-prediction head) | 241,199,104 |
| vision tower (`model.visual.*`, 297 tensors) | 667,028,480 |

**Graders' denominator**
- `size_frac = text_bytes / 1024**3 / 8.0585`. The constant is set as `ORIGINAL_TEXT_GB=8.0585` (`tests/fixtures/grader/eval.sh:115`) and `ORIGINAL_TEXT_GIB = 8.0585` (`Final/Compression_20/Submission01/compression/utils/size_check.py:26`).
- In bytes: 8.0585 × 2^30 = 8,652,748,488.7 B.
- COMPUTED: text + `mtp` in bf16 = 8,411,510,272 + 241,199,104 = 8,652,709,376 B = 8.05846 GiB. The graders' constant matches this rounded to 4 decimals (LOG:456 says the constant includes `mtp`).
- Check: 1,661,303,440 / (8.0585 × 2^30) = 0.191997, which is W08 S02's logged `size_frac` (LOG:2463).
- The vision tower is excluded (LOG:418, MIDTERM.md §3.2).

### A2. Architecture

Source: `tests/fixtures/qwen35_4b_config.json`, `text_config`.

**Core shape**

| field | value |
|---|---|
| layers | 32 |
| hidden size | 2560 |
| MLP intermediate | 9216, SiLU-gated (gate/up/down) |
| vocab | 248,320 embedding rows (tokenizer 248,070 + 250 padding rows, LOG:1460) |
| tied embeddings | **yes** (`tie_word_embeddings: true`; no `lm_head.weight` in the index, LOG:51) |
| max context | `max_position_embeddings` 262,144 |
| context in our evals | vLLM `--max-model-len 33000`, 32,000 new tokens |
| dense or MoE | dense; no tensor contains "expert" (LOG:38) |

**Layer types:** 24 Gated DeltaNet (linear attention) layers and 8 full-attention layers. `full_attention_interval` 4, so full attention sits at layers 3, 7, …, 31.

**Full-attention layers (GQA)**
- 16 query heads, 4 KV heads, head_dim 256.
- `attn_output_gate` true, no attention bias.
- RoPE: `partial_rotary_factor` 0.25, `rope_theta` 1e7, mrope sections [11, 11, 10].

**Gated DeltaNet layers**
- Heads: 16 key heads × 128 and 32 value heads × 128.
- Short causal conv, kernel 4 (`conv1d` [8192, 1, 4]).
- Tensors: `in_proj_qkv` [8192, 2560], `in_proj_z` [4096, 2560], `out_proj` [2560, 4096], `in_proj_a/b` [32, 2560], `A_log` [32] fp32, `dt_bias` [32], `norm` [128].
- `mamba_ssm_dtype` float32.

**Extras:** `mtp_num_hidden_layers` 1, so there is one MTP layer (`mtp.*`, 15 tensors). vLLM never loads it in our serving; it is counted in the graders' denominator (LOG:458).

### A3. Parameter count by component

MEASURED from the tensor manifest. Counted with `tools/esop_param_traffic.py`; output in `results/esop/param_traffic.json`.

| component | params | share of text params (4,205,751,296) |
|---|---|---|
| MLP gate/up/down (96 tensors) | 2,264,924,160 | 53.853% |
| DeltaNet projections: `in_proj_qkv`, `in_proj_z`, `out_proj` (72) | 1,006,632,960 | 23.935% |
| Embedding = LM head (tied, 1 tensor) | 635,699,200 | 15.115% |
| Full-attention q/k/v/o (32) | 293,601,280 | 6.981% |
| DeltaNet control: `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`, DeltaNet norm (144) | 4,723,200 | 0.112% |
| Other norms: input/post-attention/final RMSNorm, q/k norms (81) | 170,496 | 0.004% |
| *not counted:* MTP head (15) | 120,599,552 | – |
| *not counted:* vision tower (297) | 333,514,240 | – |

- The LM head is the same tensor as the embedding because the weights are tied, so it has no separate count.
- In the **final** submissions the restorer writes a separate `lm_head.weight` (`tie_word_embeddings: false`). It equals the decoded embedding except at the 6 penalised rows (LOG:2797).
- LOG:211 gives an older census with the same figures but a different denominator (4,326,350,848 = text + MTP).

### A4. Evaluation protocol

**Decoding.** The graders' request is used in every eval since Week 05 (LOG:195, MIDTERM.md §3.2, `tests/fixtures/grader/eval_config.yaml`):
- temperature 1.0, top_p 0.95, top_k 20, min_p 0;
- presence_penalty 1.5, repetition_penalty 1.0;
- `enable_thinking`, max new tokens 32,000;
- vLLM `--max-model-len 33000`, `--dtype bfloat16`;
- seed 42 for one-sample runs. Other samples use seeds 43, 44, … (sample i = seed 42 + i).

**Answer extraction and grading**
- Extraction takes the content of the **last** `\boxed{…}`, scanning backwards (`evaluation/math_common.py:43`).
- Grading uses the graders' `answers_match` on math-verify 0.9.0 (LOG:1436, LOG:1454).
- `tests/test_math_grading.py` has 36 assertions (LOG:199).

**Truncated outputs.** A completion that hits 32,000 tokens without a box has no parsed answer and is scored **incorrect**. It counts in `truncation_rate` and lowers `parse_rate` (LOG:197, LOG:266).

**Metric**
- Accuracy is the mean of correctness over all samples, i.e. pass@1 averaged over k samples (avg@k).
- `evaluation/analyze_runs.py` averages each problem's samples first. It gives a bootstrap CI over problems and a sign-flip permutation p-value (equal to exact McNemar at k = 1), plus a termination/reasoning split and a length sign test (LOG:1525).
- No maj@k is reported anywhere.

**Benchmarks**

| phase | set | problems | samples / seeds | source |
|---|---|---|---|---|
| Week 05 | GSM8K | 100 | seed 42 | LOG:248 |
| Week 05 | MATH-500 | 100 | seed 42 | LOG:248 |
| Week 05–06 | MATH-500 levels 4–5 | 200 (Week 05), 262 (Week 06) | seed 42 | LOG:301, LOG:1299 |
| Week 05–06 | AIME 2024 | 30 | seed 42 | LOG:1299 |
| Week 06 | AIME 2025 | 30 | seed 42 | LOG:1299 |
| Week 06 | "322 set" = AIME24 + AIME25 + MATH-500 L4–5 | 322 | seed 42 | LOG:1299 |
| Week 07–08 | dev_eval = AIME 2025 (30), AIME 2026 (30), HMMT Feb 2025 (30), HMMT Feb 2026 (33) | 123 | seeds 42/43 (base also 8 samples) | LOG:1430, LOG:2025 |
| Final | `hmmt_eval` = HMMT Feb 2023/2024/2025 ×30, Feb 2026 ×33, Nov 2025 ×30 (MathArena, pinned) | 153 | base: 8 samples; candidates: 2–4 samples | LOG:2303 |
| Final | `hmmt_mid50` = the graders' midterm set: HMMT Feb 2023 ×17, 2024 ×17, 2026 ×16 | 50 | 1 per seed | MIDTERM.md §3.1 |
| Final | `unseen_level` = AIME 2025 (30), AIME 2026 (30), BeyondAIME (98), OlymMATH EN-easy (100) | 258 | 1 sample | LOG:3096 |
| Final | HMMT November 2026 (General 10, Theme 8, Team 10) | 28 | 1 sample, seed 42, graders' final scripts | LOG:3152 |

**Midterm-50 score:** 100 × accuracy, one sample. The graders' base is 43.5 ± 4.12 (MIDTERM.md §2).

**Hardware**
- Week 01–04: Kaggle 2× T4 (LOG:183).
- From Week 05: MoLab, one NVIDIA RTX PRO 6000 Blackwell Server Edition, ~96 GB, sm_120 (LOG:183).

**vLLM version.** The repo has two different versions:
- LOG:245 says "vLLM 0.29.0" for the Week 05 baseline.
- The graders' `pyproject.toml` (`tests/fixtures/grader/pyproject.toml:94`) pins `vllm==0.22.0`, and LOG:2659 says "vLLM 0.22's sampler" for the final-phase runs.
- Which version served each run is not recorded per run.

---

## B. Baseline (uncompressed Qwen3.5-4B), all MEASURED

| set | n | accuracy | other | source |
|---|---|---|---|---|
| GSM8K | 100 × 1 | 0.930 | parse 1.000, trunc 0.000, 2,178 tok | LOG:250 |
| MATH-500 | 100 × 1 | 0.890 | parse 0.940, trunc 0.080, 9,132 tok | LOG:252 |
| MATH-500 L4–5 | 200 × 1 | 0.875 | parse 0.930, trunc 0.085, 11,370 tok | LOG:329 |
| AIME 2024 | 30 × 1 | 0.667 | trunc 0.400 | LOG:334 |
| AIME 2024 | 30 × 4 seeds | 0.675 (120 records) | – | LOG:1226 |
| 322 set (seed 42) | 322 × 1 | 0.885 | AIME24 0.600, AIME25 0.700, MATH-L4–5 0.939; parse 0.929, trunc 0.099, 11,478 tok | LOG:1301–1318 |
| dev_eval (seeds 42/43) | 123 × 2 | 0.524 [0.443, 0.602] | parse 0.569, acc given parsed 0.921, trunc 0.463, 24,867 tok | `results/tables/t08_dev_generation.md` |
| dev_eval, 8 samples | 62 × 8 + 61 × 8 | 0.468 (shard 0), 0.557 (shard 1) | trunc 0.514 / 0.416 | LOG:1607 |
| `hmmt_eval` | 153 × 8 | 0.466 [0.399, 0.533] | parse 0.534, acc given parsed 0.872, trunc 0.502, 25,720 tok | LOG:2348, `results/fin_a2_decl_f153_c24k.md` |
| `hmmt_eval` by year (8 samples) | 30–33 × 8 | Feb 2023 0.512, Feb 2024 0.354, Feb 2025 0.487, Feb 2026 0.436, Nov 2025 0.542 | – | LOG:2349 |
| `hmmt_eval`, seeds 42–43 only | 153 × 2 | 0.477 | trunc 0.487, 25,866 tok, Wait/10k 34.8 | LOG:2542, LOG:2666 |
| midterm-50 (graders' metric) | 50 × 8 seeds | mean 43.0, SD 3.38 | per seed 40/48/44/40/46/40/40/46; seed 42 = 40.0 | LOG:2353 |
| midterm-50, graders' own figure | – | 43.5 ± 4.12 | – | MIDTERM.md §2 |
| unseen_level | 258 × 1 | 0.566 [0.508, 0.624] | parse 0.651, trunc 0.360, 23,861 tok | `results/fin_q4_decl.md` |
| HMMT Nov 2026 | – | **NOT AVAILABLE** (no base run) | – | LOG:3166 |

**Two derived numbers**
- COMPUTED: the pooled 8-sample dev accuracy is (0.468·496 + 0.557·488) / 984 = 0.512.
- MEASURED: on `hmmt_eval` the per-seed SD of the 153-problem mean is 2.72 points. The standard error of a k-seed mean is 2.72 / 1.93 / 1.36 / 0.96 for k = 1/2/4/8 (LOG:2359).

---

## C. Every compressed configuration

**Labels used in the tables**
- **T1** = Track 1 (any technique). **T2** = Track 2 (compression with an explainable CUDA-speedup path; no kernels required).
- "Track 2+" (actual CUDA kernels, bonus) existed in the course spec (`CLAUDE_CONTEXT.md:115`), but **no Track 2+ submission was made**.
- After the midterm there was a single Final submission, Track 1 only (MIDTERM.md §1).

**Bytes.** Our artifacts are **safetensors, not .pt**. "Bytes" below means the graders' counted text bytes (no vision):
- MEASURED where the log or a header gives the figure;
- otherwise COMPUTED as `size_frac × 8.0585 × 2^30` and marked "≈".

### C1. Pipelines

**Shared parts of every GPTQ-family build**
- Rounding: GPTQ column loop, blocksize 128, **no act-order / desc_act**. It is deliberately omitted because it would need a stored permutation (`Final/Compression_20/Submission01/compression/techniques/gptqv2/gptqv2.py:34`).
- GPTQv2 (= GPTAQ, arXiv 2504.02692) uses alpha 0.25.
- Asymmetric zero-including affine int codes, fp16 group scales.
- DeltaNet control tensors and all norms are kept unquantised, bf16 (A_log fp32). They are kept by name, never swept (shipped recipe `control_note`).

**Calibration sets**

| label | contents | tokens | source |
|---|---|---|---|
| W05/W06 | 128 sequences × the last 4K tokens of base traces on AIME24/25 + MATH-500 | 0.5M | LOG:1860 |
| Run 2B "C" / `w07_calib_t12` | 64 full-length base traces, train tiers 1–2, seqlen ≤ 32,768 (pool 1,679 traces, 26.0M tokens) | ~1M per build | LOG:1863, LOG:1928 |
| `w07_calib_t12_dev` | the above plus dev traces (pool 2,177 traces, 34.9M tokens) | – | LOG:1928 |
| A2 calib (`a2_calib_f153_c24k`) | 128 A2-SFT traces ≥ 12,000 completion tokens, seed 42; GPTQ draws 64 × seqlen 32,768 (min length 512) | – | `results/fin_a2_data_f153_c24k_sft.manifest.json`, `Final/Compression_20/.../default_config.json` |

Sequences used per build:
- The B2 and Final 20% builds used 64 sequences, 1.06M tokens (LOG:2762).
- Head-penalty u fit: 24 traces × the last 8,192 tokens, ~195K positions (`compression/head_penalty.json`, LOG:2793).

**Vocabulary pruning, where used**
- The tied embedding keeps **62,334 rows** ("usage v2" keep set) at int4 g64. All dropped rows decode to one fp16 fill vector, the mean of the dropped rows. Codec `affine_int_rows`, int32 row ids (LOG:1720, LOG:1753).
- How the rows were selected (`tools/vocab_census.py`):
  - a floor;
  - every id observed in in-domain text (problems, calibration traces, completions);
  - every id seen ≥ 2× in NuminaMath-1.5 / an OpenR1 shard;
  - v2 also adds the ids of the Run 1A **train** completions (LOG:1471, LOG:1753).
- In-domain text uses only 24,907 distinct ids (LOG:1473).
- Cost on base, MEASURED: proxy KL 0.00027, and a dropped token lands inside top_p at 0.0047% of positions (LOG:1827).

**Hesitation penalty, where used**
- Tokens: "Wait" 13784, " Wait" 13428, " wait" 3655, "Actually" 50821, " Actually" 32645, "Maybe" 20734 (`compression/head_penalty.json`).
- Value: **b = −3** in the 20% builds and **b = −5** in the final 10%.
- Mechanism: **not a training loss.** It is an **edit of the output-head weights**. The untied `lm_head` rows become e_v + b·u, where u ∈ R^2560 is fitted by ridge least squares so that h·u ≈ 1 on calibration hidden states (MEASURED h·u = 0.999 ± 0.029).
- That makes the edit equivalent to a constant **inference-time logit bias** of b on those tokens, but it is stored in the checkpoint and the request is the plain graders' request (LOG:2684, LOG:2703, LOG:2790).
- In E2 the same bias was applied **request-side** (`logit_bias`) on base only (LOG:2660).

**Fine-tuning losses (A1/A2 SFT)**
- SFT cross-entropy on the model's own correct traces.
- Tokens in the window of 256 tokens up to `</think>` are up-weighted ×2 (`--close_window 256 --close_weight 2.0`).
- This is a training-loss weighting on the stop region, **not** a hesitation penalty (LOG:2378, `compression/recipe.json`).

**Configuration table**

| ID | size % (bytes) | track | quantisation and allocation | vocab | fine-tuning | penalty |
|---|---|---|---|---|---|---|
| W04 RTN 40% | 34.31% | T2 | RTN. Predicted recipe w4g128_e8: int8 g256 embedding, int8 g128 down_proj, int4 g128 elsewhere (LOG:59; the shipped recipe file is not re-read here) | full | none | none |
| W05 GPTQ 40% | 36.801% (≈3.184e9) | T2 | GPTQ, `w4g64_mixed`: default int4 g64; int8 g256 on `embed_tokens` / `lm_head`; int8 g128 on `mlp.down_proj` and `linear_attn.in_proj_qkv` (`tests/fixtures/w4g64_mixed.json`). Chosen by a priced headroom sweep (LOG:304–320). W05/W06 calibration | full | none | none |
| W06 S01 40% | 36.801% | T2 | GPTQv2, `w4g64_mixed` | full | none | none |
| W06 S02 40% | 36.813% (≈3.185e9) | T2 | GPTQv2 + AWQ. AWQ scale stored per input channel; taken by 109/200 tensors (LOG:1265) | full | none | none |
| W06 S01 20% | 19.356% (≈1.675e9) | T2 | GPTQv2, flat int3 g128 (`w3g128_flat`) | full | none | none |
| W06 S02 20% | 19.368% (≈1.676e9) | T2 | GPTQv2 + AWQ, flat int3 g128; AWQ on 108/200 tensors | full | none | none |
| C1_alloc (research twin of W07 S01) | 19.519% (≈1.689e9) | T2 | GPTQv2 + AWQ, `a20_sweep`: int3/int4 per (family × depth quarter), chosen by a knapsack over the measured RTN sensitivity sweep (LOG:1799). Calibration C, train-only | pruned 62,334 int4 g64 | none | none |
| W07 = W08 S01 20% | 19.52% (≈1.689e9) | T2 | as C1_alloc, calibration C + dev | pruned | none | none |
| **W08 S02 20%** (midterm 20%) | **19.200%** (1,661,303,440 B, MEASURED, LOG:2763) | T1 | GPTQv2 + AWQ, `a20t1_rans`: knapsack allocation with entropy-coded prices, int4 on all attention, most DeltaNet and the middle MLP bands, int3 elsewhere (LOG:2011); AWQ on 81 tensors (119 `rans_affine_int` + 81 `rans_affine_int_awq`, `results/meta/W07_S02_20_compression_config.json`); rANS entropy coding of the codes | pruned | none | none |
| T1 twin (Run 4) | 19.20% | T1 | as W08 S02, train-only calibration | pruned | none | none |
| W08 S01 10% (midterm 10%) | 9.635% (≈8.337e8) | T2 | GPTQv2 on a ternary grid: 182 ternary g128 + 18 int2 g128 (AWQ). Allocated by knapsack over tern/int2/int3 (LOG:2085) | pruned, int2 g64 | none | none |
| B2 `ecsq_eq` | 19.181% (1,659,669,270 B) | T1 | **rot_ecsq**: per-tensor random-sign Hadamard rotation, per-row fp16 step, entropy-coded scalar codes (rANS), GPTQv2 rounding in the rotated basis, no AWQ. Each of the 200 linears gets exactly W08 S02's bytes (mean 3.523 bpw) (LOG:2742–2766) | pruned (as W08 S02) | none | none |
| C1 sub20 | 19.181% (1,659,679,510 B = B2 + 10,240 B for u) | T1 | as B2, base weights | pruned | none | b = −3 in weights |
| A1 20% | 19.181% | T1 | as B2, compressing the merged A1 model | pruned | LoRA r32 (alpha 2×rank by default), lr 2e-4, all linear families; 1 epoch = 148 steps × 131,072 tokens; 1,389 shortest-correct traces, 20.57M tokens, ≤ 24K (LOG:2922) | b = −3 |
| a2_b15 | 19.181% | T1 | as the Final 20% | pruned | A2 | b = −1.5 |
| **Final 20% (submitted)** `a2_b30`, HF `23B1225-Final-Compression20-Submission01@3a1d0ca` | **19.181%** (`size_frac` 0.191808, LOG:3163) | T1 | rot_ecsq `a20_ecsq_eq` (per-tensor bpw = W08 S02's bytes: range 2.6587–3.7999 bpw over 200 tensors, numel-weighted mean 3.5234; `tests/fixtures/shipped_final_20.json`), GPTQv2 alpha 0.25, no AWQ; A2 calibration | pruned 62,334 int4 g64 | **A2**: LoRA r32, lr 2e-4, SFT, 1 epoch, 131,072 tokens/step, max_len 25,000, close window 256 ×2; data = 1,460 shortest-correct finished traces (one per problem, ≤ 24,000 completion tokens), 21,297,899 completion tokens, median 14,757 (AIME 1983–2024 416, omni_math 880, HMMT 92, others 72); merged into the base | **b = −3**, 6 tokens, in weights |
| Final 10% Q1 base build `flat_1p65` | 9.569% | T1 | rot_ecsq, flat 1.65 bpw on the 200 linears, A2 weights and calibration | pruned int4 g64 | A2 | none |
| Final 10% Q2 (first shipped) | 9.569% (`size_frac` 0.095689) | T1 | as Q1 | pruned | A2, plus zero-byte recovery: row scales g (folded into the fp16 steps) and norms; KL to A2 top-64; lr 3e-4; 4M tokens of A2 SFT traces (P1 problems removed) | b = −3 |
| **Final 10% (submitted)** Q3 `rec_deep_pen_b5`, HF `…Compression10-Submission01@388c84b` | **9.569%** (`size_frac` 0.095689; header text bytes 827,970,790) | T1 | as Q1 | pruned | A2, plus recovery of row scales, norms and the raw DeltaNet tensors (`--recover_extra`); KL to A2 top-32; 12,004,525 tokens (955 traces ≤ 20K); lr 3e-4; 65,536 tokens/step; warmup 10 (`compression/recipe.json`, LOG:3146) | **b = −5** |
| Q5 (not shipped) | 9.569% | T1 | as Q3 | pruned | second recovery round on the whole pool (1,102 traces, 13.9M tokens), lr 1.5e-4 | b = −5 |

The 20% recipes all start from the W08 S02 allocation:
- The midterm 20% (W08 S02) came from the **knapsack over the Run 2A sensitivity sweep**.
- The final 20% keeps that **byte allocation per tensor**: `a20_ecsq_eq` copies W08 S02's stored bytes tensor by tensor (LOG:2742).
- The 10% final is **flat**: equal bpw for every linear. The 20% per-tensor pattern made the proxy KL worse at 1.65 bpw: +0.017 ± 0.003 (LOG:3024).

### C2. Accuracy per configuration, all MEASURED

Δ is against base on the same problems; the sample pairing is given in each source.

**Week 05–06 sets (seed 42)**

| ID | set | acc | Δ vs base | source |
|---|---|---|---|---|
| W04 RTN 40% | GSM8K 100 | 0.920 | −0.010 | LOG:251 |
| W04 RTN 40% | MATH-500 100 | 0.770 | −0.120 (McNemar p 0.000488) | LOG:253, LOG:272 |
| W04 RTN 40% | MATH-L4–5 200 | 0.765 | −0.110 (p 0.000010) | LOG:329 |
| W04 RTN 40% | AIME24 | 0.233 | −0.433 (p 0.000244) | LOG:334 |
| W05 GPTQ 40% | 322 set | 0.866 | −0.019 | LOG:1301, `results/tables/t11_submission_history.md` |
| W06 S01 40% | 322 set | 0.866 | −0.019 (+12/−18, p 0.36) | LOG:1303–1314 |
| W06 S02 40% | 322 set | 0.870 | −0.015 (+11/−16, p 0.44) | same |
| W06 S01 20% | 322 set | 0.820 | −0.065 (+4/−25, p < 0.001) | same |
| W06 S02 20% | 322 set | 0.832 | −0.053 (+9/−26, p 0.006) | same |

Per set for the 322 set (base / S01 / S02):
- 40%: AIME24 0.600 / 0.700 / 0.700, AIME25 0.700 / 0.467 / 0.500, MATH-hard 0.939 / 0.931 / 0.931.
- 20%: AIME24 0.600 / 0.500 / 0.667, AIME25 0.700 / 0.433 / 0.500, MATH-hard 0.939 / 0.901 / 0.889 (LOG:1317).

**dev_eval (123 × 2, seeds 42/43; `results/tables/t08_dev_generation.md`)**

| ID | acc | Δ vs base |
|---|---|---|
| W06 S01 20% | 0.374 | −0.150 [−0.211, −0.093], p 0.000 |
| W06 S02 20% | 0.407 | −0.118 [−0.175, −0.061], p 0.000 |
| C1_alloc | 0.447 | −0.077 [−0.130, −0.024], p 0.009 |
| W07 S01 20% | 0.435 | −0.089 [−0.142, −0.041], p 0.001 |
| W08 S02 20% | 0.459 | −0.065 [−0.118, −0.016], p 0.017 |
| W06 S01 40% | 0.480 | −0.045 [−0.093, +0.008], p 0.112 |
| W06 S02 40% | 0.545 | +0.020 [−0.028, +0.069], p 0.525 |
| T1 twin | 0.4919 | Δ = 0.4919 − 0.5244 = −0.0325 (COMPUTED; no paired test in the log; from `results/esop/trace_stats.json`) |

**`hmmt_eval` (153)**

| ID | n | acc | Δ | source |
|---|---|---|---|---|
| W08 S02 20% | 153 × 2 | 0.395 | −0.082 [−0.134, −0.029], p 0.003 vs base seeds 42–43 | LOG:2543 |
| W08 S02 + penalty (b = −3, weights) | 153 × 2 | 0.493 | +0.016 vs base, p 0.59; +0.098 vs W08 S02, p < 0.001 | LOG:2713 |
| base + penalty (weights; not a compressed config) | 153 × 2 | 0.542 | +0.065 [+0.023, +0.111], p 0.008 | LOG:2710 |
| C1 sub20 | 153 × 4 | 0.492 | +0.013 [−0.018, +0.044], p 0.47 vs base, same seeds 0–3 | LOG:2830 |
| A1 20% | 153 × 4 | 0.518 | +0.039 [+0.002, +0.080], p 0.053 | LOG:2936 |
| A1 20%, clean 103 | 103 × 2 | 0.541 | +0.039, p 0.105 | LOG:2939 |
| a2_b15 | 153 × 2 | 0.539 | +0.074 [+0.029, +0.122], p 0.003 | `results/fin_a2_decl_f153_c24k.md` |
| **Final 20% a2_b30** | 153 × 2 (samples 4–5) | **0.542** | **+0.077 [+0.033, +0.122], p 0.001, 49/21** (vs base 8 samples) | same |
| Final 10% Q2 (b = −3) | 153 × 1 | 0.039 | −0.427 COMPUTED vs base 0.466 (8-sample mean, unpaired) | `results/fin_q3_decl.md` |
| **Final 10% Q3 b5** | 153 × 1 | **0.098** | +0.059 vs Q2, p 0.021; −0.368 COMPUTED vs base 0.466 | same |
| Q5 | 153 × 2 | 0.072 | −0.020 vs Q3 (0.092 on the same 2 samples), p 0.43 | LOG:3124 |

**Midterm-50**

| ID | score | source |
|---|---|---|
| W08 S02 20% | official **38**; our eval.sh rehearsal 38.0; 8-seed mean 36.25, SD 2.71 | LOG:2463, LOG:2466 |
| W06 S02 40% | official **34** | MIDTERM.md §2 |
| W08 S01 10% | official **0** | MIDTERM.md §2 |
| C1 sub20 | 42.5 (4 seeds) | LOG:2836 |
| Final 20% | 50.0 (seed 42; midterm-50 problems were **in its training data**) | LOG:2992 |
| Final 10% Q2 | 10.0 | LOG:3064 |
| Final 10% Q3 | 12.0 | LOG:3088 |

**unseen_level (258 × 1; `results/fin_q4_decl.md`)**

| ID | acc | Δ vs base |
|---|---|---|
| Final 20% | 0.651 | +0.085 [+0.027, +0.143], p 0.005, 40/18 |
| Final 10% | 0.058 | −0.508 [−0.570, −0.446], p 0.000, 0/131 |

**HMMT Nov 2026 (28 × 1, graders' final scripts; LOG:3164)**
- Final 20%: 15/28 = 53.6.
- Final 10%: 5/28 = 17.9.
- No base run.

### C3. The 20% model that matches or beats baseline: evidence strength

The final 20% (a2_b30, 19.181%) is measured on three sets.

**`hmmt_eval`**
- 0.542 vs base 0.466 (+0.077 [+0.033, +0.122], p 0.001, 49 better / 21 worse problems).
- n = 153 problems × 2 samples (samples 4–5) against base × 8.
- **Caveat:** A2's SFT data includes traces of ~92 HMMT problems. LOG:2950 says "92 HMMT problems"; the manifest counts 92 HMMT traces. So this set mixes recall and generalisation.

**Unseen 61 (`hmmt_eval` problems with no SFT trace)**
- 0.148 vs base 0.049 (+0.098 [+0.033, +0.164], p 0.007, 13/2), on fresh samples.
- These are the hardest problems: only 26 of 61 were solved by any model (LOG:2976).

**unseen_level 258 (never trained or calibrated on)**
- 0.651 vs 0.566 (+0.085, p 0.005, 40/18).
- 1 sample.
- It beats base on all four sources (AIME25 17 = 17, AIME26 23 vs 20, BeyondAIME 47 vs 39, OlymMATH 81 vs 70).

**How the gain splits.** The gain is entirely termination: truncation 0.502 → 0.173 on `hmmt_eval` and 0.36 → 0.089 on unseen_level. Reasoning is a cost: accuracy given parsed 0.872 → 0.631 on `hmmt_eval` and 0.869 → 0.709 on unseen_level. As a decomposition on `hmmt_eval`, termination is −0.205 and reasoning +0.128 (`results/fin_a2_decl_f153_c24k.md`).

**Variance and limits**
- Base per-seed SD 2.72 points on `hmmt_eval` (LOG:2359).
- The 2-seed candidate means carry an SE of ~1.93 points, unpaired.
- The choice of b (−3 vs −1.5) is a coin flip: +0.003, p 1.0.
- No paired comparison of the Final 20% against **base + penalty** or against **A2 bf16** exists. **NOT AVAILABLE.**
- For scale: base + penalty scored 0.542 on samples 0–1 (LOG:2710).

**Earlier "matches baseline" claims, which are weaker**
- C1 sub20 is +0.013, p 0.47 (4 seeds).
- W08 S02 + penalty is +0.016, p 0.59 (2 seeds).
- Neither is a significant difference.

**"88% of baseline at 20%"**
- The string "88%" appears in no project document I searched: MIDTERM, FINAL_PLAN, CLAUDE_CONTEXT, WEEK07_PLAN, EXPERIMENT_LOG.
- COMPUTED ratios that round to 88% all come from the **Week08 Compression_20 Submission02** checkpoint (Track 1 rANS, 19.20%, the midterm 20%):
  - dev_eval: 0.459 / 0.524 = **0.876** (`t08_dev_generation.md`);
  - official midterm score over our own 8-seed base mean on midterm-50: 38 / 43.0 = **0.884** (LOG:2353).
- Over the graders' quoted baseline instead, the same score gives 38 / 43.5 = 0.874, which rounds to 87%.
- Other 20% ratios, for reconciliation:

| model | set | ratio |
|---|---|---|
| C1_alloc | dev | 0.447 / 0.524 = 0.853 (the log says "keeps 85%", LOG:2040) |
| W08 S02 | `hmmt_eval` | 0.395 / 0.477 = 0.828 |
| W06 S02 20% | 322 set | 0.832 / 0.885 = 0.940 |
| Final 20% | `hmmt_eval` | 0.542 / 0.466 = 1.163 |
| Final 20% | unseen_level | 0.651 / 0.566 = 1.150 |

---

## D. Ablations

### D1. 20%, everything fixed except one step (proxy KL, MEASURED)

Setup: 88 dev traces. Flat int3 for the first steps, calibration C train-only (LOG:2288, `results/w07p_run4.json`, LOG:1990).

| step | change | proxy KL |
|---|---|---|
| 1 | RTN flat int3 | 0.328 |
| 2 | + GPTQ | 0.0546 |
| 3 | + GPTQv2 | 0.0516 |
| 4 | + AWQ (Run 2B "C") | 0.0499 |
| 5 | + vocab pruning + int4 embedding (C2, 17.34%) | 0.0364 |
| 6 | + sensitivity allocation (C1_alloc, 19.52%) | 0.0212 |
| 7 | + rANS **and** the entropy-priced re-allocation `a20t1_rans` (Track 1 twin, 19.20%; two changes) | 0.0129 |

- Accuracy at these steps exists only for C1 (0.447) and the T1 twin (0.492 computed from traces) on dev.
- Steps 1–5: **NOT AVAILABLE** as accuracy.

### D2. 20% final phase on `hmmt_eval`, accuracy and length (MEASURED)

| step | config | acc | trunc | mean tok | source |
|---|---|---|---|---|---|
| quantisation only (rANS, allocated, pruned) | W08 S02 | 0.395 | 0.582 | 27,100 | LOG:2543 |
| + penalty | W08 S02 + pen | 0.493 | 0.467 | NOT AVAILABLE in the log | LOG:2713 |
| new codec + penalty | C1 sub20 | 0.492 | 0.428 | 24,867 | LOG:2830 |
| + fine-tuning A1 | A1 20% | 0.518 | 0.255 (clean 103) | 22.6K | LOG:2936–2941 |
| + fine-tuning A2 | Final 20% | 0.542 | 0.173 | 20,550 | `fin_a2_decl` |
| reference: base | – | 0.466 (8 samples) / 0.477 (2 seeds) | 0.502 / 0.487 | 25,720 / 25,866 | – |

**The order differs from "quant → +vocab → +FT → +penalty".**
- Vocab pruning was already in W08 S02.
- The penalty came before fine-tuning.
- No 20% build with fine-tuning but no penalty was evaluated on HMMT. **NOT AVAILABLE.**
- Measured without compression: A1 **bf16** without the penalty has Wait/10k 27.7 and scores +0.003 vs base + penalty (LOG:2944).
- bf16 A1 → A1 20% build (quantisation + penalty): −0.024 on the clean 103 (p 0.59, 2 seeds) (LOG:2943).

### D3. 40%

- The steps are W04 RTN (34.31%) → W05 GPTQ → W06 GPTQv2 → W06 GPTQv2 + AWQ. Accuracies and lengths are in C2 and F.
- No 40% build ever had vocab pruning, fine-tuning or the penalty: **NOT AVAILABLE**.
- W04 and W05 also differ in recipe (w4g128_e8 vs w4g64_mixed), so step 1 is not a single-variable change.

---

## E. Sensitivity sweeps

**Run 2A (LOG:1776; `results/w07s_sweep_all.json`)**
- Method:
  - one unit = one weight family in one depth quarter, plus the embedding (8 families × 4 bands + 1 = 33 units);
  - each unit is fake-quantised **alone** with RTN g128 at int4, int3, int2 and ternary, with the rest bf16;
  - metric = teacher-forced proxy KL(base‖candidate) over base's top-64 tokens plus a tail bucket (`evaluation/proxy_kl.py`), on 24 of the 88 dev traces;
  - 137 configs, 171 min, 27 GiB peak, no-op KL 3.6e-7.
- **Most sensitive per parameter** (int3, KL per 100M params):

| family | KL per 100M |
|---|---|
| full attention q/k/v | 0.0180 |
| full attention o | 0.0173 |
| DeltaNet out | 0.0062 |
| DeltaNet z | 0.0054 |
| DeltaNet in_proj_qkv | 0.0042 |
| MLP up | 0.0040 |
| MLP down | 0.0027 |
| MLP gate | **0.0023 (least)** |

- The single most sensitive unit is the **tied embedding/head**: int3 0.0257, int4 0.0060.
- **Most sensitive depth band:** layers 8–15 for almost every family (int3 mlp_up 0.0133 there vs ~0.005 elsewhere). Layers 24–31 are the least sensitive for DeltaNet and attention.

**Additivity**
- The sweep tested it: whole-model KL vs the sum of unit KLs (`results/tables/t13_additivity.md`).

| format | sum of units | whole model | whole / sum |
|---|---|---|---|
| int4 | 0.0439 | 0.0446 | **1.02** |
| int3 | 0.1953 | 0.3586 | **1.84** |
| int2 | 1.281 | 6.722 | **5.25** |
| ternary | 3.419 | 7.76 | **2.27** |

- So the units are additive at 4 bits and super-additive below.
- After GPTQv2 + AWQ, measured KL was a near-constant 0.24–0.26 of the summed RTN unit KLs at 20%, but 0.79 at 10% (LOG:2222).

**10% units, RTN (LOG:1818)**
- Ternary beats int2 on MLP: up 0.114 vs 0.191.
- Ternary is catastrophic on DeltaNet out/z: dn_out layers 0–7 at 1.45 vs 0.025.

**E7, Fisher allocation (LOG:2553; `results/fin_e7_fisher_alloc.md`)**
- RTN, equal bytes, 24 traces.
- Fisher at band granularity equals our KL sweep (KL 0.0874–0.0918 vs 0.0873).
- Per-tensor allocation gives −9%, per-256-row tile −20% (0.0700 / 0.0674). Every trace is better.
- Tile bits were never built into a codec.

**E3, rate–distortion of codes (LOG:2572; `results/fin_e3_rate_distortion.md`)**
- 16 tensors.
- Hadamard + entropy-coded scalar quantisation with a per-row step has 0.30–0.72× the error of our GPTQ entropy-coded code at 3.0–3.5 bpw.
- At entropy-coded rates VQ/RVQ lose to scalar ECSQ by 1.3–1.4×.

**Weight error carries no family signal (LOG:500)**
- The RTN int3 relative error spread is 7% across all families, and depth is flat.

---

## F. Reasoning-trace behaviour (from saved generations)

### F1. Lengths and truncation

Source: `results/esop/trace_stats.json`, from `tools/esop_trace_stats.py`. Tokens are completion tokens as recorded by vLLM. Max-limit = `truncated` flag, i.e. hit 32,000 tokens.

**dev_eval, 123 × 2**

| model | acc | % hit max | mean | median | p90 | max | mean correct (n) | mean incorrect (n) |
|---|---|---|---|---|---|---|---|---|
| base | 0.5244 | 46.34 | 24,866.9 | 30,474.5 | 32,000 | 32,000 | 18,667.3 (129) | 31,702.4 (117) |
| W06 S01 20% | 0.374 | 56.91 | 26,349.1 | 32,000 | 32,000 | 32,000 | 17,886.5 (92) | 31,404.7 (154) |
| W06 S02 20% | 0.4065 | 50.81 | 25,676.4 | 32,000 | 32,000 | 32,000 | 17,810.2 (100) | 31,064.3 (146) |
| C1_alloc | 0.4472 | 53.25 | 25,947.0 | 32,000 | 32,000 | 32,000 | 18,772.5 (110) | 31,749.9 (136) |
| W07 S01 20% | 0.435 | 56.10 | 26,389.9 | 32,000 | 32,000 | 32,000 | 19,188.8 (107) | 31,933.1 (139) |
| W08 S02 20% | 0.4593 | 52.85 | 25,702.6 | 32,000 | 32,000 | 32,000 | 18,404.2 (113) | 31,903.5 (133) |
| T1 twin | 0.4919 | 50.00 | 25,496.2 | 31,983.5 | 32,000 | 32,000 | 19,049.8 (121) | 31,736.2 (125) |
| W06 S01 40% | 0.4797 | 50.00 | 25,345.7 | 31,970.0 | 32,000 | 32,000 | 18,457.8 (118) | 31,695.4 (128) |
| W06 S02 40% | 0.5447 | 42.28 | 24,015.8 | 27,826.5 | 32,000 | 32,000 | 17,670.3 (134) | 31,607.8 (112) |

**322 set, seed 42**

| model | acc | % hit max | mean | median | p90 | max | mean correct (n) | mean incorrect (n) |
|---|---|---|---|---|---|---|---|---|
| base | 0.8851 | 9.94 | 11,478.1 | 8,003 | 31,922.6 | 32,000 | 9,292.1 (285) | 28,315.9 (37) |
| W05 GPTQ 40% | 0.8665 | 10.87 | 12,091.8 | 8,790.5 | 32,000 | 32,000 | 9,548.4 (279) | 28,594.7 (43) |
| W06 S01 40% | 0.8665 | 10.87 | 11,921.3 | 7,994 | 32,000 | 32,000 | 9,212.9 (279) | 29,494.1 (43) |
| W06 S02 40% | 0.8696 | 9.94 | 10,984.4 | 7,570.5 | 31,000.2 | 32,000 | 8,419.3 (280) | 28,085.6 (42) |
| W06 S01 20% | 0.8199 | 13.66 | 13,313.2 | 8,793.5 | 32,000 | 32,000 | 9,681.4 (264) | 29,844.3 (58) |
| W06 S02 20% | 0.8323 | 13.66 | 13,294.1 | 9,745 | 32,000 | 32,000 | 10,128.0 (268) | 29,007.2 (54) |

**`hmmt_eval` base, 153 × 8:** acc 0.4657, 50.25% hit max, mean 25,720.2, median 32,000, p90 32,000, max 32,000. Correct mean 19,206.0 (570); incorrect mean 31,397.7 (654).

**Final-phase models: summary values only**
- Per-sample generations are not local, so median, p90 and the correct/incorrect split are **NOT AVAILABLE** without downloading the HF traces.
- Mean tokens and truncation (MEASURED, from summary tables):

| model | set | mean tok | trunc | source |
|---|---|---|---|---|
| W08 S02 | `hmmt_eval` ×2 | 27,100 | 0.582 | LOG:2543 |
| C1 sub20 | `hmmt_eval` ×4 | 24,867 | 0.428 | LOG:2830 |
| A1 20% | clean 103 | 22.6K | 0.255 | LOG:2941 |
| Final 20% | `hmmt_eval` | 20,550 | 0.173 | `fin_a2_decl` |
| Final 20% | unseen 61 | 27,218 | 0.336 | `fin_a2_decl` |
| Final 20% | unseen_level | 18,319 | 0.089 | `fin_q4_decl` |
| Final 10% | `hmmt_eval` | 25,518 | 0.399 | `fin_q3_decl` |
| Final 10% | unseen_level | 25,921 | 0.380 | `fin_q4_decl` |
| W04 RTN 40% | MATH-500 | 11,595 (base 9,132) | 0.160 | LOG:253 |
| W04 RTN 40% | MATH-L4–5 | 15,678 (base 11,370) | 0.205 | LOG:333 |

### F2. Hesitation markers

**Without the penalty: local generations**
- Case-insensitive whole-word regex counts, **per 1k completion tokens** (`results/esop/trace_stats.json`).
- These are text matches. The logged "Wait/10k" values come from `evaluation/analyze_runs.py` and are a separate count, so the two series agree only roughly. Base dev: 3.502/1k here vs 33.6/10k logged.

| model (set) | wait | but | alternatively | hmm | actually | maybe |
|---|---|---|---|---|---|---|
| base (dev) | 3.502 | 1.112 | 0.017 | 0.0 | 0.440 | 0.515 |
| W06 S01 20% (dev) | 5.130 | 1.276 | 0.008 | 0.0 | 0.462 | 1.040 |
| W06 S02 20% (dev) | 8.141 | 1.480 | 0.011 | 0.0 | 0.461 | 0.985 |
| C1_alloc (dev) | 3.854 | 1.245 | 0.013 | 0.0 | 0.481 | 0.530 |
| W07 S01 20% (dev) | 3.940 | 1.222 | 0.012 | 0.0 | 0.454 | 0.626 |
| W08 S02 20% (dev) | 3.702 | 1.084 | 0.010 | 0.0 | 0.457 | 0.449 |
| T1 twin (dev) | 3.665 | 1.150 | 0.013 | 0.0 | 0.443 | 0.526 |
| W06 S01 40% (dev) | 3.494 | 1.159 | 0.015 | 0.0 | 0.455 | 0.559 |
| W06 S02 40% (dev) | 3.496 | 1.123 | 0.015 | 0.0 | 0.450 | 0.539 |
| base (322) | 2.483 | 0.886 | 0.043 | 0.0 | 0.323 | 0.427 |
| W05 GPTQ 40% (322) | 2.721 | 0.944 | 0.041 | 0.0 | 0.335 | 0.422 |
| W06 S01 40% (322) | 2.590 | 0.917 | 0.043 | 0.0 | 0.313 | 0.439 |
| W06 S02 40% (322) | 2.562 | 0.898 | 0.041 | 0.0 | 0.333 | 0.427 |
| W06 S01 20% (322) | 3.259 | 1.008 | 0.038 | 0.0 | 0.298 | 0.640 |
| W06 S02 20% (322) | 3.704 | 1.041 | 0.036 | 0.0 | 0.299 | 0.728 |
| base (`hmmt_eval` ×8) | 3.547 | 1.211 | 0.012 | 0.0 | 0.464 | 0.569 |

**Earlier marker measurements (MEASURED, LOG:368, per 10K tokens)**

| marker | MATH-hard base → RTN40 | AIME base → RTN40 |
|---|---|---|
| Wait | 23.7 → 36.0 | 31.3 → 78.6 |
| But wait | 0.5 → 0.9 | 0.7 → 1.3 |
| Actually | 2.5 → 3.1 | 2.9 → 4.1 |

- Token-level counts by outcome (LOG:2638): "Wait" (13784) 18.1 per 10K tokens in correct traces vs 24.7 in truncated ones.
- "Hmm" and "Alternatively" are essentially unused by this model (LOG:2645).

**With the penalty**
- No local generations exist. Logged Wait/10k (from `analyze_runs`):

| model | Wait/10k | source |
|---|---|---|
| base | 34.8 | LOG:2666 |
| base + request penalty `wait_m2` | 6.7 | LOG:2667 |
| base + request penalty `wait_m5` | 0.6 | LOG:2668 |
| base + request penalty `hes_m3` | 3.1 | LOG:2669 |
| base + weight penalty b = −3 | 3.1 | LOG:2712 |
| W08 S02 | 36.8 → 3.1 with the penalty (C1 sub20) | LOG:2827 |
| a2_b30 (`hmmt_eval`) | 2.3 | `fin_a2_decl` |
| a2_b15 (`hmmt_eval`) | 6.9 | `fin_a2_decl` |
| Final 20% (unseen_level) | 2.4, vs base 31.3 | `fin_q4_decl` |
| Final 10% (unseen_level) | 0.5 | `fin_q4_decl` |

- Counts for but/alternatively/hmm/actually/maybe with the penalty: **NOT AVAILABLE** locally.

### F3. Correct answer present in failed traces

COMPUTED by string match on local generations, **integer golds only**. Three checks:
- **boxed:** `\boxed{gold}` appears anywhere in the text;
- **number:** the gold appears as a standalone number;
- **number, ≥ 3 digits:** the same, restricted to golds with at least 3 digits, which cuts chance matches.

| model (set) | failures checkable | boxed gold in text | number match | number, ≥ 3 digits (n) |
|---|---|---|---|---|
| base (dev) | 80 | 0.0% | 41.3% | 34.9% (63) |
| W06 S01 20% (dev) | 107 | 0.0% | 30.8% | 21.7% (83) |
| W06 S02 20% (dev) | 101 | 0.0% | 24.8% | 19.8% (81) |
| C1_alloc (dev) | 100 | 0.0% | 41.0% | 37.8% (82) |
| W07 S01 20% (dev) | 94 | 0.0% | 38.3% | 32.4% (74) |
| W08 S02 20% (dev) | 95 | 0.0% | 37.9% | 29.6% (71) |
| T1 twin (dev) | 89 | 0.0% | 39.3% | 35.2% (71) |
| W06 S01 40% (dev) | 90 | 0.0% | 44.4% | 39.1% (69) |
| W06 S02 40% (dev) | 75 | 0.0% | 41.3% | 39.3% (61) |
| base (322) | 30 | 3.3% | 50.0% | 43.5% (23) |
| W06 S01 20% (322) | 44 | 0.0% | 45.5% | 31.3% (32) |
| W06 S02 20% (322) | 40 | 2.5% | 35.0% | 15.4% (26) |
| base (`hmmt_eval` ×8) | 341 | 0.29% | 46.3% | 37.7% (265) |

- Splits by truncated vs finished-wrong are in the JSON.
- A number match is weak evidence: the number may occur as an intermediate value without being the derived answer. The boxed-gold rate (≈0–3%) is the strict version.
- Most failures are truncations (dev base: 77 of 80 checkable).

---

## G. Efficiency measurements

**What is served**
- **No inference kernels were written or used.** All submissions, Track 2 included, decompress to a **dense bf16** Hugging Face checkpoint, and vLLM serves it with its standard kernels (README, `decompress.py`).
- So there is no Marlin, ExLlama or custom CUDA.
- No inference-time dequantisation happens: dequantisation is a one-off at decompress time.
- **Track 2 speedups: NOT AVAILABLE** (never measured).

**Compression and decompression cost**
- All on RTX PRO 6000, 96 GB. Sources: `results/tables/t10_costs.md`, LOG:829, LOG:1269, LOG:2766, LOG:2824.

| build | compress | peak GPU | decompress |
|---|---|---|---|
| W06 S01 40% (GPTQv2) | 9.31 min | 21.18 GiB | – |
| W06 S01 20% | 19.76 min | 21.77 GiB | – |
| W06 S02 40% | 10.3 min | 22.0 GiB | 2.9 min (graders' path) |
| W06 S02 20% | 24.1 min | 21.9 GiB | 5.01 min (graders' path) |
| C1_alloc | 25.14 min | 55.24 GiB | 3.82 min |
| W08 S02 (T1) | 23.39 min | 51.81 GiB | 3.98 min |
| W07 S01 (T2) | – | – | 3.90 min (graders' path) |
| Run 4 RTN | 4.26 min | 7.97 GiB | 4.85 min |
| B2 rot_ecsq | 19.5 min | – | 3.34 min |
| C1 sub20 | 21.0 min | – | 3.4 min |
| Final 20% (README) | ~25 min | 51.8 GiB | "a few minutes", CPU is enough |
| Final 20% (P0.7) | – | – | 3.5 min, offline (LOG:2990) |
| Final 10% | – | – | 3.4 min (LOG:3086) |

- rANS decode overhead: 3.98 vs 3.90 min for the T1 vs T2 restore (LOG:2201).
- `compress.py --train_a2` adds ~1.7 h (README).

**Generation throughput (vLLM, aggregate, long contexts)**
- ~1.65K tok/s sustained at 192 concurrent sequences; per-sequence 8.4–11.8 tok/s (LOG:2908).
- 1.8–2.0K tok/s at max_num_seqs 96. At 256 sequences the KV cache filled and throughput fell from 5.8K to ~1K tok/s (LOG:1580).

**Proxy KL cost:** base pass 5.8 min, each candidate ~4.7 min on 1.85M tokens, ~20 GiB peak (LOG:1662).

**Training throughput (LOG:2483, LOG:2923)**

| config | without fla (tok/s) | peak GiB |
|---|---|---|
| LoRA r16 at 8K / 16K / 32K | 750 / 445 / 265 | 21.8 at 16K, 34.8 at 32K |
| full FT, fp32 master, at 8K / 16K / 32K | 828 / 520 / 324 | 66.0 at 16K, 77.1 at 32K |

- With flash-linear-attention kernels: ~3,950 tok/s; the A1 epoch took 99 min.

**Latency per token and inference peak memory:** **NOT AVAILABLE.** Never measured beyond the aggregate throughput above.

---

## H. Computed memory traffic (batch-1 decode)

All COMPUTED by `tools/esop_param_traffic.py` and `tools/esop_bytes_per_problem.py`; outputs in `results/esop/`.

**H1. Weight bytes read per decode token**
- The **served** model is dense bf16 for **every** config, so the bytes are identical for all of them:
  - W = all decoder weights (in their stored dtypes) + the full LM-head matrix + 1 embedding row = 7,140,111,872 + 1,271,398,400 + 5,120 = **8,411,515,392 B**.
  - Vision and `mtp` are not read.
  - Vocab pruning does not shrink the served head: dropped rows are restored as the fill vector at full shape.
- **Hypothetical**, if the weights were read in their compressed form (W ≈ counted text bytes from the artifact headers; scales, zeros, rANS tables, u and kept tensors included):

| checkpoint | text bytes |
|---|---|
| W08 S02 / midterm 20% | 1,661,303,440 |
| Final 20% | 1,659,664,510 (header sum; reproduces the logged `size_frac` 0.191808. 1,659,679,510 in LOG:2824 is C1 sub20, a different build) |
| midterm 10% | 833,656,132 |
| Final 10% | 827,970,790 |

  - For checkpoints without a header in `results/meta/`, use `size_frac × 8.0585 × 2^30`.
  - This ignores that entropy-coded (rANS) codes cannot be read without a decoder in the matmul. No such kernel exists.

**H2. KV cache and recurrent state**
- Full attention, 8 layers, GQA, bf16 KV: 8 × 2 (K, V) × 4 KV heads × 256 head_dim × 2 B = **32,768 B per context token**. The 24 DeltaNet layers add **no** per-token cache.
- DeltaNet recurrent state, constant in context length, fp32 per `mamba_ssm_dtype`:
  - 24 × (32 value heads × 128 × 128) × 4 B = **50,331,648 B**;
  - plus conv state 24 × 8,192 channels × 3 × 2 B = 1,179,648 B.
- vLLM's actual state dtype was not checked in the repo.

**H3. Context length at which KV bytes read per step equal weight bytes**
- L* = W / 32,768.

| case | L* |
|---|---|
| served bf16 (all configs) | **256,699 tokens**, beyond the 33,000 serving limit, so weights dominate every step |
| hypothetical compressed read, W08 S02 | 50,699 |
| hypothetical compressed read, Final 20% | 50,649 |
| hypothetical compressed read, midterm 10% | 25,441 |
| hypothetical compressed read, Final 10% | 25,268 |

**H4. Bytes moved per problem, from measured trace lengths**
- Per sample: bytes = T·(W + S) + 32,768·(T·P + T(T−1)/2), with T completion tokens, P prompt tokens and S = 51,511,296 B of state.
- Prefill, activations and state writes are excluded.
- Per correct = total over samples / number correct.

| set | model | served: TB per sample | served: TB per correct | KV share | hyp. compressed: TB per sample | hyp. compressed: TB per correct |
|---|---|---|---|---|---|---|
| dev | base | 222.0 | 423.4 | 5.21% | n/a (uncompressed) | n/a |
| dev | W06 S01 20% | 235.6 | 630.1 | 5.36% | 58.1 | 155.4 |
| dev | W06 S02 20% | 229.4 | 564.2 | 5.26% | 56.4 | 138.8 |
| dev | C1_alloc | 231.9 | 518.6 | 5.31% | 57.5 | 128.5 |
| dev | W07 S01 20% | 236.0 | 542.5 | 5.35% | 58.6 | 134.6 |
| dev | W08 S02 20% | 229.8 | 500.2 | 5.32% | 56.3 | 122.5 |
| dev | T1 twin | 227.8 | 463.1 | 5.28% | 55.7 | 113.2 |
| dev | W06 S01 40% | 226.4 | 472.0 | 5.26% | 93.9 | 195.8 |
| dev | W06 S02 40% | 214.2 | 393.3 | 5.12% | 88.7 | 162.8 |
| 322 | base | 101.0 | 114.1 | 3.83% | n/a | n/a |
| 322 | W05 GPTQ 40% | 106.4 | 122.8 | 3.83% | 43.2 | 49.9 |
| 322 | W06 S01 40% | 105.0 | 121.2 | 3.90% | 42.7 | 49.2 |
| 322 | W06 S02 40% | 96.5 | 111.0 | 3.68% | 39.1 | 45.0 |
| 322 | W06 S01 20% | 117.5 | 143.3 | 4.10% | 27.8 | 33.9 |
| 322 | W06 S02 20% | 117.3 | 141.0 | 4.12% | 27.8 | 33.4 |
| `hmmt_eval` | base ×8 | 229.8 | 493.4 | 5.27% | n/a | n/a |

- KV share = KV bytes / total served bytes. The rest is weights (~94–96%) plus DeltaNet state (~0.6%).
- The source JSON stores these values in **GB** (1e9 B); the table divides by 1,000 to give TB (1e12 B).
- The final-phase models have no per-record lengths locally.
  - Mean tokens alone underestimate the quadratic KV term, so that table is **NOT AVAILABLE**.
  - For scale, the weight term alone with the served W is mean tokens × W: COMPUTED 20,550 × 8.41 GB = 172.9 TB per sample for the Final 20% on `hmmt_eval`, vs 25,720 × 8.41 GB = 216.3 TB for base (8.41 GB = 8,411,515,392 B).

---

## I. Negative results and surprises

Each item gives what was measured, then the explanation the log offered. "Why" is the log's view, not a separate finding.

1. **Compression breaks termination more than reasoning.**
   - W04 RTN 40% loses 0.433 on AIME, all of it to truncation; accuracy given parsed is 1.000 in both models (LOG:334–345).
   - Why: more "Wait" (1.5–2.5×) leads to longer outputs, which then overrun 32K. It is not repetition loops: only 2 of 23 truncated outputs loop (LOG:350–386).
2. **AWQ added almost nothing on the objective.** The gain was 0.09–0.11% of GPTQv2's gain over RTN (LOG:1277).
   - Why: GPTQ error feedback plus zero-including groups already cover it.
   - Its one significant effect was shorter outputs at 40% (LOG:1334).
3. **`lq(</think>)` failed per problem.** Spearman with length/truncation was −0.12 to +0.14 (LOG:2213), although it ranks models (0.76, LOG:2436).
4. **New long-trace calibration with 4K tail windows hurt the stop probability** (LOG:1869).
   - Why: a window that starts mid-trace begins with an empty DeltaNet state.
5. **Termination loss was the same (0.056–0.059) in every Week07 recipe** (LOG:2189). Lower KL bought reasoning, not stopping.
6. **Pushing `</think>` (+3) does nothing:** −0.029, p 0.32 (LOG:2680). `</think>` is in base's top-20 at only 0.9% of positions. Removing hesitation works; pushing the stop token does not.
7. **The B2 codec's −25% proxy KL did not show on HMMT.** C1 vs W08 S02 + penalty: −0.023, p 0.46 (LOG:2838).
8. **Fine-tuning plus the penalty over-shortens.**
   - Accuracy given parsed fell to 0.690 (A1) and 0.631 (A2); the gains come from termination with a reasoning cost (LOG:2941, `fin_a2_decl`).
   - Selecting b on all 153 problems was a coin flip (LOG:2972).
9. **10%: post-training quantisation alone is destroyed.**
   - Midterm score 0; proxy KL 1.20; lq(</think>) −6.3 (LOG:2226).
   - Even with recovery, the final 10% is −0.508 on unseen_level, and all of that loss is reasoning (LOG:3120).
   - A second recovery round lowered KL (0.1439 → 0.1400) but not accuracy (−0.020, p 0.43) (LOG:3124).
10. **Smaller pieces that did not work**
    - The 20% per-tensor bit pattern did not transfer to 1.65 bpw (LOG:3024).
    - A LoRA recovery adapter (dense r8) did not pay for its bytes: −0.036 KL against a cost of ~+0.04 (LOG:3058).
    - lzma on codes is worse than bit-packing (LOG:1842).
    - Shrinking the kept vocabulary below 62K wrecks the end of traces, probably because `<|im_end|>` drops out of the keep set (LOG:2622).
11. **Leaderboard noise.** Two near-identical models scored 8.71 vs 7.5 (LOG:1633).
    - Our 40% scored 34 at the midterm despite local parity with base.
12. **Infrastructure failures**
    - W06 S02 20% failed at the graders' `uv sync` (LOG:1638).
    - eval.sh keyed by roll only (LOG:1196).
    - A request one token over the context limit blocked a shard (LOG:1586).
    - `Path.with_suffix` cut run names at "lr0.0002" (LOG:2928).

---

## J. Infrastructure

**Repo layout (`6013/23B1225/`)**

| folder | contents |
|---|---|
| `Week01`–`Week08`, `Final/Compression_{10,20}/Submission01` | submissions, each a self-contained `compress.py`, `decompress.py`, `compression/`, `decompression/`, `pyproject.toml` |
| `evaluation/` | `math_common`, `run_math_eval`, `generate_traces`, `proxy_kl`, `analyze_runs`, `sensitivity_sweep`, `compare_runs` |
| `training/` | `train.py`: LoRA / full / QAT / recover; SFT, top-K KL, close-window weighting; resumable, HF checkpoints. Plus `merge.py`, `build_sft.py` |
| `tools/` | e.g. `predict_budget`, `allocate_bits`, `vocab_census`, `head_bias`, `apply_recovery`, `rd_codes`, `code_entropy`, `termination_screen`, `hmmt_report`, pool builders, plotting |
| `notebooks/` | marimo MoLab runbooks, one per run |
| `tests/` | 28+ test files; `test_compress_training.py` has 70 checks |
| `data/pools/` | pinned problem pools with a manifest |
| `results/`, `logs/` | outputs |
| `EXPERIMENT_LOG.md` | the run log |

**Libraries**
- Submission pins (`Final/Compression_20/Submission01/pyproject.toml`): Python 3.12, torch 2.11.0 (cu126 index), transformers 5.16.1, accelerate 1.14.0, huggingface-hub 1.29.0, safetensors 0.8.0, tokenizers 0.23.1, numpy 2.2.6.
- Graders' eval env: vLLM 0.22.0, cu129 (`tests/fixtures/grader/pyproject.toml`).
- Dev-only: gptqmodel 7.5.0 (reference oracle, LOG:584), math-verify 0.9.0, latex2sympy2-extended 1.11.0, antlr4 4.13.2, matplotlib (LOG:1454), marimo, flash-linear-attention / fla-core (optional training speed-up).

**GPU-hours used:** **NOT AVAILABLE** as a total; nothing in the repo tracks it. The individual run times quoted in G and the log are measured, e.g. Run 1A dev shards 2.3 h + 2.1 h (LOG:1584) and the E8 run 110 min (LOG:2516).

**Reusable pieces**
- Paired evaluation: `analyze_runs`, with bootstrap, sign-flip test and the termination/reasoning split.
- Teacher-forced proxy KL with termination log-probs.
- GPTQv2 (+AWQ) for a hybrid DeltaNet model.
- The rot_ecsq codec and rANS coder.
- The knapsack bit allocator.
- Vocabulary pruning codec.
- Head-weight logit-bias editing (`tools/head_bias.py`).
- Zero-byte recovery training.
- Resumable LoRA/SFT/KL trainer.
- The pinned pools.
- The trace dataset on HF.

---

## K. Literature and resources referenced in the repo

**What the repo does and does not record**
- Only one paper carries an identifier in the repo: **GPTQv2 / GPTAQ, arXiv 2504.02692** (`Final/Compression_20/Submission01/compression/techniques/gptqv2/gptqv2.py:9`).
- The others below are **named only**, with no link stored, so no links are given.
- The reference implementation used is `gptqmodel/quantization/gptaq.py` from gptqmodel 7.5.0 (LOG:644).

**Methods named in the log and plans (link NOT IN REPO)**
- GPTQ.
- AWQ.
- QuaRot, SpinQuant (LOG:549).
- CALDERA, LQER, FLRQ (LOG:557).
- QuIP#, AQLM (LOG:562).
- QTIP, TWN (ternary weight networks).
- rANS (asymmetric numeral systems).
- A "COLM 2025 study of quantized reasoning models" (LOG:533).
- Minitron-style pruning, EoRA, AutoRound, ECQ (MIDTERM.md §5).
- Wanda, SparseGPT (MIDTERM.md §4; LOG:240).

**Repos referenced**
- `github.com/lavinianongbri/cs6013`: graders' evaluation; midterm commit `0a7f184`, final scripts `ad04e90`.
- `github.com/apd10/CS6013Fall_ProjectEval` @ `31e1a8d`, the earlier eval.
- gptqmodel.
- flash-linear-attention.

**Datasets**
- Pinned revisions are in `data/pools/manifest.json`.
- MathArena: aime_2025, aime_2026, hmmt_feb_2024/2025/2026, hmmt_nov_2025, brumo_2025, smt_2025, cmimc_2025, apex_2025.
- di-zhang-fdu/AIME_1983_2024, HuggingFaceH4/aime_2024, AI-MO/aimo-validation-amc.
- Hothan/OlympiadBench, KbsdJames/Omni-MATH.
- DAPO-Math-17k.
- BeyondAIME (ByteDance-Seed), OlymMATH (RUC-AIBOX) (LOG:3097).
- NuminaMath-1.5, an OpenR1 shard (vocab census, LOG:1474).

**Our HF repos**
- Public dataset `advay333/23B1225-cs6013-traces`.
- Submission repos `advay333/23B1225-Final-Compression{20,10}-Submission01`.

---

## L. Timeline

From the `EXPERIMENT_LOG.md` dates.

| date (2026) | milestone |
|---|---|
| 09-04 | rebuild to the course spec; architecture facts measured |
| Week 04 | RTN 40% submitted, board 1.6/10 |
| 09-10 | first baseline; the termination failure identified |
| 09-12 | hesitation mechanism ("Wait") measured |
| Week 05 | GPTQ 40%, board 6.4 |
| 09-20/21 | Week06 GPTQv2 (20%, 40%); board 2.84 / 8.71 |
| 09-28 – 10-01 | GPTQv2 + AWQ (S02); board 40% 7.5; 20% failed at the graders' uv sync |
| 10-01 – 10-05 | Week07: pools, vocab census and pruning, proxy KL, sensitivity sweep, calibration ablation, allocated recipes, rANS Track 1, ternary 10%, dev generation evals; renamed Week08 on 10-05 |
| 11-07 | midterm results: 20% 38, 40% 34, 10% 0; structure changed to one Final submission, Track 1, 10%/20% |
| 11-08 | base on HMMT (8 seeds), E8 thinking budget, E5, E7, E3, training harness, E4 |
| 11-09 | E6 embedding layouts; E2 design |
| 11-15 | E2 hesitation penalties; penalty through the weights |
| 11-16 – 11-17 | rot_ecsq codec (B2); C1 sub20 |
| 11-17 – 11-18 | A1 self-distillation |
| 11-19 | A2 picked; **20% locked** and pushed to HF `@3a1d0ca` |
| 11-21 – 11-23 | 10% Q1–Q3; **10% shipped** `@388c84b` (Q3 b5); Q4 unseen eval; Q5 not shipped |
| 11-23 | models due 23:59; P0.9 rehearsal through the graders' final scripts OK |
| 11-24 | report due 23:59 |

- **Still running:** nothing is recorded as running.
- **Final leaderboard position:** **NOT AVAILABLE**; no final scores are in the repo.
- **Midterm rank:** 20% tied 5th of 22 (MIDTERM.md §2).

---

## M. Claim check

**1. "Near-baseline accuracy at 40% size using GPTQ and AWQ alone." — PARTLY.**
- For: W06 S02 40% (GPTQv2 + AWQ, 36.813%) scored 0.870 vs base 0.885 on the 322 set (p 0.44) and 0.545 vs 0.524 on dev (p 0.525). Both are statistically indistinguishable from base (LOG:1322, t08).
- For: no training or penalty was used.
- But: the course's official midterm score for that checkpoint was **34 vs base 43.5 ± 4.12 (−2.3σ)** (MIDTERM.md §2).
- Wording: "GPTQ" here means GPTQv2, and the recipe also kept `in_proj_qkv` at int8 (a mixed recipe).

**2. "Baseline accuracy at 20% size using sensitivity sweeps, vocabulary pruning, fine-tuning and a hesitation-token penalty." — TRUE, and it exceeds baseline. Three caveats.**
- The Final 20% (19.181%) contains all four ingredients:
  - the per-tensor byte allocation inherited from the sweep-based knapsack;
  - 62,334-row vocabulary pruning;
  - A2 LoRA SFT;
  - b = −3 on 6 hesitation tokens.
- Results: `hmmt_eval` +0.077, p 0.001; unseen-61 +0.098, p 0.007; unseen_level +0.085, p 0.005.
- Caveat (a): it also uses a new codec (rot_ecsq) and GPTQv2.
- Caveat (b): the HMMT number includes trained-on problems.
- Caveat (c): it is not compared with base + penalty or with A2 bf16 (NOT AVAILABLE). For scale, A1 20% vs base + penalty was −0.010, p 0.80.

**3. "Compression changes reasoning-trace length." — TRUE.**
- Direction: post-training quantisation makes traces **longer**:
  - RTN 40%: MATH-500 mean 9,132 → 11,595 tokens;
  - W06 20%: longer than base on 205 vs 94 problems, p < 0.001 (LOG:1535);
  - C1: longer on 56 vs 27, p 0.002;
  - W08 S02 on HMMT: longer on 78 vs 24, p < 0.001.
- Exception: AWQ at 40% made traces shorter (178 vs 117 problems, p < 0.001).
- The final pipeline, with fine-tuning and the penalty, makes traces **shorter** than base: 20,550 vs 25,720 mean, shorter on 134/9 problems.
- So the change from compression alone is longer, and the training and penalty reverse it.

**4. "The hesitation penalty shortens traces without losing accuracy." — TRUE for overall accuracy; PARTLY for accuracy when the model answers.**
- On base (request-side): mean tokens fall ~2.4K, shorter on ~92/153 problems (p < 0.001), and accuracy **rises** +0.046 to +0.059 (LOG:2672).
- On base (through the weights): +0.065, p 0.008.
- On W08 S02: +0.098, p < 0.001.
- But accuracy given parsed falls (base 0.854 → 0.78–0.80), so it costs reasoning per answer.
- It wins overall because many more problems finish (termination +0.085–0.094 vs reasoning −0.032–0.042, LOG:2673).
- The evidence is 2 seeds; the best of 4 configs was picked after the fact without a p correction (LOG:2676).

---

## N. Feasibility: logging per-step attention or top-k attended KV positions

Analysis only; nothing was run.

**What can be logged**
- Only the **8 full-attention layers** (3, 7, …, 31) have attention over KV positions. The 24 Gated DeltaNet layers hold a fixed-size recurrent state and have **no per-position attention scores** to log.

**Current codebase**
- Generation runs through **vLLM** (FlashAttention-style fused kernels, KV in paged blocks). It exposes no attention probabilities. Getting them there would mean patching vLLM's attention backend, so it is impractical.
- `evaluation/proxy_kl.py` and `training/train.py` load the model with **transformers** (`cls.from_pretrained(..., dtype=bfloat16)`, `proxy_kl.py:142`) and run **teacher-forced** forward passes over **saved traces** of up to 32K tokens on one 96 GB GPU (LOG:1662).
- So the practical path is a **replay**: feed a saved trace (prompt + completion) once, teacher-forced. The attention row at position t is exactly what the model attended to when it generated token t+1, because a causal model gives the same result decoded or replayed (up to bf16/kernel numerics). This needs no decoding loop.

**What it would take**
1. Register forward hooks on the 8 `self_attn` modules to capture post-RoPE q and k. Alternatively, run those layers with an eager attention implementation.
2. Recompute the scores per **query block**, because the full matrix per layer at 32K is 16 heads × 32K × 32K × 4 B ≈ 64 GB fp32 (COMPUTED), which is too big to materialise.
3. Apply softmax with the causal mask and keep either the full rows (small problems) or top-k per head/query.
4. Handle GQA: 16 query heads share 4 KV heads, so top-k can be kept per query head or aggregated per KV head.
5. Estimated effort: a ~100–200-line tool reusing `proxy_kl.tokenize_trace` and `load_model`. Runtime is roughly one proxy pass per trace plus the score recomputation.

**Log size** (COMPUTED, per problem of T = 25,000 completion tokens, all 8 layers)

| what is stored | formula | size |
|---|---|---|
| full causal attention, fp16, per query head | 8 × 16 × 2 B × T²/2 ≈ 128·T² B | **≈ 80 GB** (only feasible for a few short problems or a few layers/heads) |
| top-k = 32 per query head, int32 index + fp16 score (6 B per entry) | 8 × 16 × 32 × 6 B × T = 24,576 B × T | **≈ 614 MB** |
| top-32 aggregated per KV head | 8 × 4 × 32 × 6 B × T | **≈ 154 MB** |
| top-32 averaged over all heads | 8 × 32 × 6 B × T | **≈ 38 MB** |

So top-k logs for "a few problems" come to tens to hundreds of MB each, which is easily feasible.
