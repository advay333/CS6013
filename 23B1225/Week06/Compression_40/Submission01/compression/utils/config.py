"""CompressConfig: everything the pipeline is told, validated before any load."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

# Per-width ceilings on relative reconstruction error, used by validation to
# catch a silently scrambled tensor. Each is 3x the WORST tensor under RTN on
# the real Qwen/Qwen3.5-4B weights, measured over every tensor a recipe may
# quantise (the DeltaNet control parameters are pinned to keep, so they are
# excluded) at every group size we might use:
#
#   tools/measure_rtn_error.py -> results/rtn_error_4b.json, 2026-09-20,
#   273 tensors x 9 (bits, group_size) combinations, CPU, 3.2 min.
#
#   width  worst    at        3x worst   ceiling
#   int2   0.5563   g128      1.669      1.70
#   int3   0.2505   g128      0.752      0.76
#   int4   0.1171   g128      0.351      0.36     (0.1024 at g64 -> 0.307)
#   int8   0.0078   g256      0.023      0.024    (0.0069 at g128 -> 0.021)
#   raw    0.0022   -         0.0066     0.0066   (fp32 linear_attn.norm in bf16)
#
# The worst tensor is layers.31.self_attn.o_proj.weight at every width.
#
# These are WIDER than the Week05 values, which were correct for the w4g64_mixed
# recipe but not for the group sizes a 20% recipe needs. The Week05 int3 ceiling
# of 0.60 was a provisional Gaussian estimate and would have aborted a valid
# int3 g128 run in validation, after the full GPTQ pass and before saving.
#
# The 3x factor is margin for GPTQ, which deliberately RAISES weight error to
# lower output error, so a technique may legitimately land above the RTN worst.
# This is a corruption tripwire, not a quality bar; quality is judged by the
# Hessian-weighted error the technique reports, not here.
DEFAULT_ERROR_CEILINGS = {
    "raw": 0.0066,
    "int2": 1.70,
    "int3": 0.76,
    "int4": 0.36,
    "int8": 0.024,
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
