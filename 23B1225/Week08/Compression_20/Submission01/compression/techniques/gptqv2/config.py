"""GPTQv2Config: recipe, calibration data, the kernel's knobs, and AWQ.

With `use_awq` on, each target also gets an activation-aware per-input-channel
scale (see awq.py) and the referee chooses among plain and scaled candidates on
the same objective. With it off, behaviour is exactly the Submission01 technique.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...utils.contracts import TechniqueConfig
from ..common.recipe import load_recipe, resolve_relative, validate_recipe
from .awq import DEFAULT_GRID
from .calibration import HF_PREFIX, resolve_calibration
from .gptqv2 import DEFAULT_ALPHA


@dataclass(frozen=True)
class GPTQv2Config(TechniqueConfig):
    recipe: str = ""
    calibration: str = ""            # JSONL of {"text": ...} traces (local path once loaded)
    calibration_source: str = ""     # what the config named: a path or hf://repo@rev/path
    calib_samples: int = 128
    calib_seqlen: int = 4096
    calib_min_len: int = 512
    calib_seed: int = 42
    percdamp: float | None = None    # None: bit-dependent, see gptqv2.default_percdamp
    blocksize: int = 128
    tokenizer: str | None = None     # None: the path the model was loaded from

    # GPTQv2
    alpha: float = DEFAULT_ALPHA     # 0 makes this exactly GPTQ
    compare_v1: bool = True          # also run alpha=0 per tensor, as a diagnostic

    # AWQ (see awq.py). Off by default so an old config means what it meant.
    use_awq: bool = False
    awq_grid: int = DEFAULT_GRID     # alphas searched in [0, 1], 0 included
    awq_exclude: tuple = ()          # fnmatch patterns of tensors never scaled

    @classmethod
    def from_json(cls, path) -> "GPTQv2Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["recipe"] = resolve_relative(path, data.get("recipe"))
        source = data.get("calibration") or ""
        if source.startswith(HF_PREFIX):
            data["calibration_source"] = source
            data["calibration"] = resolve_calibration(source)
        else:
            data["calibration"] = resolve_relative(path, source)
            data["calibration_source"] = data["calibration"]
        if "awq_exclude" in data:        # JSON has lists; the dataclass is frozen
            data["awq_exclude"] = tuple(data["awq_exclude"])
        return cls.from_dict(data)

    def validate(self) -> None:
        if self.name != "gptqv2":
            raise ValueError(f"GPTQv2Config.name must be 'gptqv2', got '{self.name}'")
        validate_recipe(self.recipe)
        if not self.calibration or not Path(self.calibration).is_file():
            raise ValueError(f"calibration file not found: {self.calibration!r}")
        if self.calib_samples <= 0 or self.blocksize <= 0:
            raise ValueError("calib_samples and blocksize must be positive")
        if not 0 < self.calib_min_len <= self.calib_seqlen:
            raise ValueError(f"need 0 < calib_min_len <= calib_seqlen, got "
                             f"{self.calib_min_len} and {self.calib_seqlen}")
        if self.percdamp is not None and self.percdamp <= 0:
            raise ValueError(f"percdamp must be positive or null, got {self.percdamp}")
        if self.alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}")
        if self.awq_grid < 2:
            raise ValueError(f"awq_grid must be >= 2 (alpha 0 and at least one more), "
                             f"got {self.awq_grid}")
        if not all(isinstance(p, str) for p in self.awq_exclude):
            raise ValueError(f"awq_exclude must be a list of patterns, got {self.awq_exclude!r}")

    def load_recipe(self) -> dict:
        return load_recipe(self.recipe)
