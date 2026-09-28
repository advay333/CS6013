"""Calibration data for GPTQv2.

Copied verbatim from the gptq technique so that technique is untouched; the
calibration requirements are identical.

GPTQ needs activations, which means real forward passes over representative
text, and the measurements decided what representative means here.

The Week04 checkpoint lost 0.103 of 0.110 accuracy on MATH-500 levels 4-5 to
TERMINATION failure, not reasoning: accuracy-given-parsed moved only
0.941 -> 0.933, and on AIME it did not move at all (1.000 -> 1.000). Every one
of the 36 and 23 unparsed completions was a truncation. The mechanism is
hesitation - "Wait" density rose 1.52x on MATH-hard and 2.51x on AIME while
every other discourse marker stayed flat - which inflates token count ~38% and
overruns the 32K budget.

So calibration traces must be (a) complete, ending in \\boxed{...} and EOS, and
(b) CONFIDENT - low hesitation. Calibrating on rambling traces would teach the
quantiser to preserve exactly the behaviour we are trying to remove. Building
the JSONL from evaluation results is a separate job (tools/make_calibration.py).

JSONL format, one object per line:
    {"text": "<full chat-templated prompt + completion>"}
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch


def load_traces(path: str | Path, limit: int | None = None) -> list[str]:
    """Read calibration texts from a JSONL file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"calibration file not found: {p}")
    texts = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line).get("text")
            if t:
                texts.append(t)
    if limit:
        texts = texts[:limit]
    if not texts:
        raise ValueError(f"no usable traces in {p}")
    return texts


@torch.no_grad()
def build_batches(tokenizer, texts: list[str], n_samples: int = 128,
                  seq_len: int = 4096, seed: int = 42,
                  min_len: int = 512) -> list[torch.Tensor]:
    """Tokenise traces into calibration batches of at most `seq_len` tokens.

    Sequence length matters more than usual for this model. Qwen3.5 is a hybrid
    with 24 Gated-DeltaNet layers carrying a recurrent state, so activation
    statistics at token 12000 are not the statistics at token 500. The failure
    we are chasing appears at 10-16K tokens; standard GPTQ calibrates at 2048.

    Returns a list of [1, n] int64 tensors, min_len <= n <= seq_len.
    """
    rng = random.Random(seed)
    pool = list(texts)
    rng.shuffle(pool)

    batches: list[torch.Tensor] = []
    skipped_short = 0
    for text in pool:
        if len(batches) >= n_samples:
            break
        ids = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"]
        n = ids.shape[1]
        if n < min_len:
            skipped_short += 1
            continue
        # Take the TAIL, not a random window: the end of a trace is where the
        # model commits to an answer, and committing is what we must preserve.
        batches.append(ids if n <= seq_len else ids[:, -seq_len:])

    if not batches:
        raise ValueError(f"no calibration sequence reached min_len={min_len} tokens")

    lens = [b.shape[1] for b in batches]
    print(f"[calib-v2] {len(batches)} sequences  tokens min={min(lens)} max={max(lens)} "
          f"total={sum(lens):,}"
          + (f"  (skipped {skipped_short} shorter than {min_len})" if skipped_short else ""))
    return batches
