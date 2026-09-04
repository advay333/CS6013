# Experiment log

The report is 40% of each evaluation and explicitly asks what failed. Every
row here is a sentence you will not have to reconstruct in November.
One row per GPU run, appended the same day. No retroactive edits.

| date | run id | config | target | logical % | on-disk % | GPQA | MMLU-Pro | parseable % | GPU min | what I expected | what happened |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-09-04 | w03-predict | w4g128_e8 | 40% | 34.21% predicted | - | - | - | - | 0 | an analytic prediction from the remote safetensors headers, no download | 34.21%, 5.474 bits/param, 5.8 points of margin under target |
| 2026-09-04 | w03-smoke-0.6B | smoke_w4g128 | none | 36.13% | 36.14% | - | - | - | ~2 | compress -> decompress -> generate to work end to end on the new spec | worked after two fixes; coherent CoT, correct answer to 17*24 |

## Failed runs (keep these)

### YYYY-MM-DD — <one-line title>
- Hypothesis:
- Change:
- Result:
- Why I think it failed:
- What I would try instead:


---

## 2026-09-04 — rebuild to the new spec

Rebuilt the submission against the new contract (`compress.py` / `decompress.py`
entry points, `compression/` + `decompression/` packages, safetensors HF-style
checkpoint directory, fp16 restore). Ported the packing, plan, quantiser,
budget and pipeline logic from the old `recipe/` package; deleted the dead
old-harness files. Left `Week01/Track01_10/Submission01` untouched — it is a
frozen, already-submitted folder.

### Open questions closed by measurement

Fetched `model.safetensors.index.json` and the safetensors headers for
`Qwen/Qwen3.5-4B` over HTTP range requests — no weights downloaded.

- **Dense, not MoE.** Zero tensors contain "expert". The PDF's "sparse MoE"
  description of the Qwen3.5 family does not apply to the 4B. 32 layers: 24
  `linear_attn` (Gated DeltaNet) + 8 `self_attn`, dense MLP throughout. The
  earlier dense parameter estimate stands and the bit-allocation strategy does
  not need to change.
- **Vision naming confirmed.** 297 tensors under a single prefix,
  `model.visual.`, 636.1 MiB in fp16. The guessed segment patterns matched on
  the first try. Excluded from both sides of the ratio.
- **Language tensors are under `model.language_model.`**, not `model.`. The
  recipe's `fnmatch` globs (`*embed_tokens.weight`, `*down_proj.weight`) match
  through the extra path segment, so no rule changes were needed — but this
  would have silently sent everything to the `default` rule under a
  prefix-anchored matcher.
- **`lm_head.weight` is absent from the index**, confirming tied embeddings.
- **Undocumented `mtp.*` module found**: a one-layer Multi-Token Prediction
  head (15 tensors) sitting outside `model.`. Not vision, so it is counted as
  language and compressed like any other block. Kept, since vLLM can use it for
  speculative decoding.

### Predicted budget, 40% target

Language baseline 8,251.9 MiB over 4,326,350,848 params. Recipe `w4g128_e8`
(int8 g256 embedding, int8 g128 `down_proj`, int4 g128 elsewhere) predicts
**2,823.0 MiB = 34.21%, 5.474 bits/param**. Target budget is 6.40 bits/param,
so there are ~5.8 points of unspent headroom — worth spending on a sensitivity
sweep once a valid submission exists.

The embedding alone is 613.35 MiB at 8.09 b/w — 21.7% of the whole artifact.
It is the first place to look when moving to the 20% and 10% targets.

## Failed runs (keep these)

### 2026-09-04 — `from_config` is an Auto-class method
- Hypothesis: the decompression skeleton could be built with
  `cls.from_config(cfg)` for whatever class the checkpoint names.
- Change: `resolve_class` returns the concrete class from
  `config.architectures[0]`, then `build_skeleton` called `.from_config` on it.
- Result: `AttributeError: type object 'Qwen3ForCausalLM' has no attribute
  'from_config'`. Caught on the 0.6B smoke test, not on the 4B.
- Why it failed: `from_config` exists only on the `Auto*` classes. A concrete
  `PreTrainedModel` subclass exposes `_from_config` (which transformers wraps
  in `no_init_weights`) or plain construction.
- What I did instead: `_instantiate_empty` tries `from_config`, then
  `_from_config(dtype=...)`, then `_from_config`, then a `no_init_weights`
  constructor, and prints which path it took.

### 2026-09-04 — grouped quantisation would have inflated `conv1d.weight`
- Hypothesis: every 2-D-or-larger tensor above the size threshold is safe to
  group-quantise along its last dimension at g128.
- Change: none yet — caught by reading the real tensor list before running.
- Result: Gated DeltaNet ships `linear_attn.conv1d.weight` with shape
  (channels, 1, kernel) where kernel is ~4. Grouping along the last dimension
  would pad 4 up to a full group of 128, storing ~32x the bytes and quantising
  mostly padding.
- Why it would have failed silently: the budget assertion is a ceiling, not a
  floor. The artifact would still have come in under 40%, so nothing would have
  complained; only quality would have suffered.
- What I did instead: `plan.assign` now keeps any tensor whose last dimension
  is shorter than the group size in fp16 (these are negligible in the budget),
  and `rtn_quantize` clamps `group_size` to the axis length as defense in depth.

### 2026-09-04 — made `decompression/` standalone
- Concern: `decompression/dequantize.py` imported `rtn_dequantize`, the
  artifact reader and the skeleton builder from `compression/`. The spec says
  all decompression logic lives under `decompression/`, and structure
  violations are a 0 grade — not worth arguing after the fact.
- Change: duplicated the unpacking primitives, the artifact reader, the
  architecture resolver and the dequantiser into `decompression/`. Neither
  package now imports the other. Removed the skeleton builder from
  `compression/modeling.py`, where it was dead code.
- Cost: real duplication, so the two halves can drift. Mitigated by the
  `format` string (`cs6013-q-v2`) being version-checked on load, which turns a
  drift into a loud failure rather than silently wrong weights.
- Verified: ran `decompress.py` with `compression/` deleted from the folder.
  The output is bit-identical to the combined-package path — same sha256 over
  `model.safetensors`, 1,192,134,784 bytes.
