"""Config -> per-tensor scheme assignment.

A submission is fully described by its entry points plus one JSON recipe, so
reproducing a leaderboard entry means checking out one commit. First matching
rule wins.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from math import prod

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


def assign(name: str, shape, config: dict) -> Scheme:
    """Pick a scheme for one tensor."""
    shape = tuple(shape)
    ndim = len(shape)
    numel = prod(shape) if shape else 1

    # Tiny tensors (norms, biases, dt_bias) are a rounding error in the budget
    # and are the most numerically sensitive things in the model.
    if ndim < 2 or numel < int(config.get("keep_below", 1 << 20)):
        return Scheme(kind=KEEP)

    scheme = None
    for rule in config.get("rules", []):
        if fnmatch.fnmatch(name, rule["match"]):
            scheme = _to_scheme(rule["scheme"])
            break
    if scheme is None:
        scheme = _to_scheme(config["default"])

    # Grouping runs along the LAST dimension. A tensor whose last dim is
    # shorter than the group size (Gated-DeltaNet `conv1d.weight` is
    # (channels, 1, kernel) with kernel ~4) would be padded up to a full group:
    # that inflates storage many times over AND quantises mostly padding.
    # These tensors are negligible in the budget, so keep them fp16.
    if shape[-1] < scheme.group_size:
        return Scheme(kind=KEEP)

    return scheme
