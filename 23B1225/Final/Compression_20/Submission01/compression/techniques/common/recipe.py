"""Recipe planning: recipe JSON -> the storage format of each tensor.

The recipe fixes the FORMAT of every tensor before any technique runs: kept
exactly, or intN with a given group size. Techniques then choose the VALUES
inside that format (RTN rounds, GPTQ compensates). Because the format alone
determines the size, a recipe can be priced without running anything.

Shared by every technique that reads this recipe format. First matching rule
wins. Ported unchanged from the Week05 `plan.py`.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from math import prod
from pathlib import Path

KEEP = "keep"
INT = "int"
TERNARY = "ternary"      # codecs/ternary.py: {-s, 0, +s} per group
ECSQ = "ecsq"            # codecs/rot_ecsq.py: rotated, per-row step, rANS; GPTQv2 targets only


def load_recipe(path: str | Path) -> dict:
    """The recipe JSON, with any `keep_rows` file path (vocabulary pruning)
    resolved relative to the recipe file, like the configs resolve theirs."""
    with open(path, encoding="utf-8") as f:
        recipe = json.load(f)
    schemes = [recipe.get("default", {})] + [r.get("scheme", {}) for r in recipe.get("rules", [])]
    for s in schemes:
        if s.get("keep_rows") and not Path(s["keep_rows"]).is_absolute():
            s["keep_rows"] = str((Path(path).parent / s["keep_rows"]).resolve())
    return recipe


def validate_recipe(path: str | Path) -> None:
    """Raise if the recipe file is missing or malformed."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"recipe not found: {path}")
    recipe = load_recipe(p)
    if "default" not in recipe:
        raise ValueError(f"recipe {p.name} has no 'default' scheme")
    for rule in recipe.get("rules", []):
        if "match" not in rule or "scheme" not in rule:
            raise ValueError(f"recipe {p.name}: malformed rule {rule}")


def resolve_relative(config_path: str | Path, value: str | None) -> str | None:
    """Config files name their recipe and data relative to themselves."""
    if not value or Path(value).is_absolute():
        return value
    return str((Path(config_path).parent / value).resolve())


@dataclass(frozen=True)
class Scheme:
    kind: str            # "int" | "keep"
    bits: int = 16
    group_size: int = 128
    keep_rows: str | None = None     # JSON {"ids": [...]}: store only these rows (affine_int_rows)
    fill: str = "mean_dropped"       # what every other row decodes to
    bpw: float = 0.0                 # ecsq: target bits per weight, all side data included
    lam: float = 0.0                 # ecsq: rate-aware rounding weight (0 = off)

    def label(self) -> str:
        if self.kind == KEEP:
            return "fp16"
        if self.kind == TERNARY:
            return f"tern_g{self.group_size}"
        if self.kind == ECSQ:
            return f"ecsq{self.bpw:g}"
        return f"int{self.bits}_g{self.group_size}" + ("_rows" if self.keep_rows else "")


def _to_scheme(d: dict) -> Scheme:
    return Scheme(kind=d.get("kind", INT), bits=int(d.get("bits", 4)),
                  group_size=int(d.get("group_size", 128)), keep_rows=d.get("keep_rows"),
                  fill=d.get("fill", "mean_dropped"), bpw=float(d.get("bpw", 0.0)),
                  lam=float(d.get("lam", 0.0)))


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

    # rot_ecsq has no groups; it rotates and quantises 2-D weights only.
    if scheme.kind == ECSQ:
        return scheme if ndim == 2 else Scheme(kind=KEEP)

    # Grouping runs along the LAST dimension. A tensor whose last dim is
    # shorter than the group size (Gated-DeltaNet `conv1d.weight` is
    # (channels, 1, kernel) with kernel ~4) would be padded up to a full group:
    # that inflates storage many times over AND quantises mostly padding.
    # These tensors are negligible in the budget, so keep them fp16.
    if shape[-1] < scheme.group_size:
        return Scheme(kind=KEEP)

    return scheme
