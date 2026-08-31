"""Config -> per-tensor scheme assignment.

A config is a small dict (loaded from JSON/YAML) so that a submission is
fully described by `code.py` + `config.json`, and reproducing a leaderboard
entry means checking out one git SHA.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass

KEEP = "keep"
INT = "int"


@dataclass(frozen=True)
class Scheme:
    kind: str            # "int" | "keep"
    bits: int = 16
    group_size: int = 128

    def label(self) -> str:
        if self.kind == KEEP:
            return "fp16"
        return f"int{self.bits}_g{self.group_size}"


def _to_scheme(d: dict) -> Scheme:
    return Scheme(kind=d.get("kind", INT), bits=int(d.get("bits", 4)),
                  group_size=int(d.get("group_size", 128)))


def assign(name: str, numel: int, ndim: int, config: dict) -> Scheme:
    """Pick a scheme for one tensor. First matching rule wins."""
    # Tiny tensors (norms, biases, conv kernels) are a rounding error in the
    # budget and are the most numerically sensitive things in the model.
    if ndim < 2 or numel < int(config.get("keep_below", 1 << 20)):
        return Scheme(kind=KEEP)

    for rule in config.get("rules", []):
        if fnmatch.fnmatch(name, rule["match"]):
            return _to_scheme(rule["scheme"])

    return _to_scheme(config["default"])
