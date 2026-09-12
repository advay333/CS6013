"""Calibration data for GPTQ.

GPTQ needs activations, which means real forward passes over representative
text. What counts as representative is not obvious here, and the measurements
decided it for us.

The Week04 checkpoint lost 0.103 of 0.110 accuracy on MATH-500 levels 4-5 to
TERMINATION failure, not reasoning: accuracy-given-parsed moved only
0.941 -> 0.933, and on AIME it did not move at all (1.000 -> 1.000). Every one
of the 36 and 23 unparsed completions was a truncation. The mechanism is
hesitation - "Wait" density rose 1.52x on MATH-hard and 2.51x on AIME while
every other discourse marker stayed flat - which inflates token count ~38% and
overruns the 32K budget.

So calibration traces must be (a) complete, ending in \\boxed{...} and EOS, and
(b) CONFIDENT - low hesitation. Calibrating on rambling traces would teach the
quantiser to preserve exactly the behaviour we are trying to remove.

This module deliberately depends on nothing outside `compression/`: the
submission folder has to stand alone. Building the JSONL from evaluation
results is a separate job, done by `tools/make_calibration.py`.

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
            obj = json.loads(line)
            t = obj.get("text")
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
    """Tokenise traces into fixed-length calibration batches.

    Sequence length matters more than usual for this model. Qwen3.5 is a hybrid
    with 24 Gated-DeltaNet layers carrying a recurrent state, so activation
    statistics at token 12000 are not the statistics at token 500 - the state
    has evolved. The failure we are chasing appears at 10-16K tokens. Standard
    GPTQ calibrates at 2048, which would optimise for a regime we do not fail
    in. Default here is 4096 and longer is better if time allows.

    Returns a list of [1, seq_len] int64 tensors.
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
        if n <= seq_len:
            batches.append(ids)                      # short trace: use whole
        else:
            # Take the TAIL, not a random window: the end of a trace is where
            # the model commits to an answer, and committing is the behaviour
            # we are trying to preserve.
            batches.append(ids[:, -seq_len:])

    if not batches:
        raise ValueError(
            f"no calibration sequence reached min_len={min_len} tokens; "
            f"traces may be empty or the tokenizer may be wrong")

    lens = [b.shape[1] for b in batches]
    print(f"[calib] {len(batches)} sequences  "
          f"tokens min={min(lens)} max={max(lens)} total={sum(lens):,}"
          + (f"  (skipped {skipped_short} shorter than {min_len})"
             if skipped_short else ""))
    return batches


def default_path(here: Path) -> Path | None:
    """The calibration set shipped with the submission, if present.

    `compress.py` defaults to this so the pipeline reproduces our artifact
    without any manual step, as the spec requires. If it is absent the caller
    falls back to RTN rather than failing.
    """
    p = here / "calibration_data" / "math_traces.jsonl"
    return p if p.exists() else None
