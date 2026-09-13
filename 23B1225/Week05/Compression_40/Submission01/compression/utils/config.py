"""CompressConfig: everything the pipeline is told, validated before any load."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

# Per-width ceilings on relative reconstruction error, used by validation to
# catch a silently scrambled tensor. Each is 3x the WORST tensor under RTN with
# the w4g64_mixed recipe on Qwen/Qwen3.5-4B (MoLab, 2026-09-14):
#
#   label  tensors  median   worst    ceiling = 3 x worst
#   int4     144    0.0922   0.1024   0.31
#   int8      57    0.0060   0.0070   0.021
#   raw      225    0.0000   0.0022   0.0066   (fp32 linear_attn.norm stored bf16)
#
# int2 and int3 have no 4B measurement yet (no recipe uses them); they keep
# the provisional values, 3x RTN error on Gaussian weights, until one does.
DEFAULT_ERROR_CEILINGS = {
    "raw": 0.0066,
    "int2": 1.35,
    "int3": 0.60,
    "int4": 0.31,
    "int8": 0.021,
}


@dataclass(frozen=True)
class CompressConfig:
    model_name: str
    checkpoint_path: str | None
    output_path: str
    technique: str
    technique_config_path: str
    device: str = "cuda"
    target_pct: float | None = 40.0
    size_margin_pct: float = 0.25
    allow_fallback: bool = False
    fallback_technique: str = "rtn"
    fallback_config_path: str | None = None
    error_ceilings: dict = field(default_factory=lambda: dict(DEFAULT_ERROR_CEILINGS))

    def validate(self, known_techniques) -> None:
        problems = []
        if not self.output_path:
            problems.append("output_path is empty")
        if not self.model_name and not self.checkpoint_path:
            problems.append("need model_name or checkpoint_path")
        if self.technique not in known_techniques:
            problems.append(f"unknown technique '{self.technique}'; "
                            f"known {sorted(known_techniques)}")
        if not Path(self.technique_config_path).is_file():
            problems.append(f"technique config not found: {self.technique_config_path}")
        if self.target_pct is not None and not 0 < self.target_pct <= 100:
            problems.append(f"target_pct must be in (0, 100], got {self.target_pct}")
        if self.size_margin_pct < 0:
            problems.append(f"size_margin_pct must be >= 0, got {self.size_margin_pct}")
        if self.allow_fallback:
            if self.fallback_technique not in known_techniques:
                problems.append(f"unknown fallback technique '{self.fallback_technique}'")
            if not self.fallback_config_path or not Path(self.fallback_config_path).is_file():
                problems.append("allow_fallback needs an existing fallback_config_path")
        if problems:
            raise ValueError("invalid CompressConfig:\n  - " + "\n  - ".join(problems))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
