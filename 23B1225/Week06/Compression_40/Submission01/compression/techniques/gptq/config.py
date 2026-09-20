"""GPTQConfig: recipe, calibration data, and the GPTQ kernel's knobs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...utils.contracts import TechniqueConfig
from ..common.recipe import load_recipe, resolve_relative, validate_recipe


@dataclass(frozen=True)
class GPTQConfig(TechniqueConfig):
    recipe: str = ""
    calibration: str = ""            # JSONL of {"text": ...} traces
    calib_samples: int = 128
    calib_seqlen: int = 4096
    calib_min_len: int = 512
    calib_seed: int = 42
    percdamp: float | None = None    # None: bit-dependent default, see gptq.default_percdamp
    blocksize: int = 128
    tokenizer: str | None = None     # None: the path the model was loaded from

    @classmethod
    def from_json(cls, path) -> "GPTQConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["recipe"] = resolve_relative(path, data.get("recipe"))
        data["calibration"] = resolve_relative(path, data.get("calibration"))
        return cls.from_dict(data)

    def validate(self) -> None:
        if self.name != "gptq":
            raise ValueError(f"GPTQConfig.name must be 'gptq', got '{self.name}'")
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

    def load_recipe(self) -> dict:
        return load_recipe(self.recipe)
