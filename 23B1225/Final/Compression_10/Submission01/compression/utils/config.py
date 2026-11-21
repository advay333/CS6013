"""CompressConfig: everything the pipeline is told, validated before any load."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

# Per-width ceilings on relative reconstruction error. This is a CORRUPTION
# TRIPWIRE, not a quality bar: it exists to catch a tensor whose stored bytes
# do not mean what the metadata says, and nothing else. Quality is judged by
# the Hessian-weighted / asymmetric scores the techniques report.
#
# Derived from what corruption actually looks like, measured on a real 4B
# tensor (layers.3.self_attn.k_proj.weight, 2026-09-21):
#
#   all-zeros tensor        1.00      <- the MILDEST corruption mode
#   random tensor           1.41
#   scrambled codes         1.49      <- what test_validation injects
#   clean RTN int4 g64      0.0923
#   clean RTN int8 g256     0.0066
#
# and from what the techniques legitimately produce (tools/measure_rtn_error.py
# -> results/rtn_error_4b.json, 273 tensors x 9 settings):
#
#   width  RTN worst   ceiling   headroom over RTN   margin below all-zeros
#   int2   0.5563      1.20      2.2x                (see the int2 note)
#   int3   0.2505      0.80      3.2x                1.3x
#   int4   0.1171      0.50      4.3x                2.0x
#   int8   0.0078      0.15      19x                 6.7x
#   raw    0.0022      0.0066    3x                  raw is near-exact storage,
#                                                    so it stays tight
#
# WHY THESE ARE WIDER THAN THE 3x-RTN VALUES THEY REPLACE. GPTQ, and GPTQv2
# more so, deliberately INCREASE weight error to reduce output error - that is
# the entire point of error compensation, and it is visible directly: RTN has
# lower Frobenius error than GPTQ while carrying twice the Hessian-weighted
# error. A ceiling calibrated at 3x the RTN worst therefore penalises exactly
# the techniques we want to use. GPTQv2 on the tiny test model produced int8
# tensors at 0.0318 and 0.0354, against a 3x-RTN ceiling of 0.024: a valid run
# aborting in validation after the full GPU pass.
#
# THE int2 CAVEAT, stated plainly: legitimate int2 RTN error is already 0.56
# and an all-zeros tensor scores 1.00, so there is under 2x between "correct"
# and "destroyed". The int2 ceiling catches scrambled codes (1.49) and a random
# tensor (1.41) but NOT an all-zeros tensor. At 2 bits this check is weak and
# the other validation steps - coverage, codec registration, geometry, finite
# decode, vision hashes - carry the load.
#
# These are deliberately loose. Validation PRINTS the per-label max and median
# on every run, so the first real 4B GPTQv2 run reports what the techniques
# actually produce and these can be tightened against evidence rather than
# guessed downward.
DEFAULT_ERROR_CEILINGS = {
    "raw": 0.0066,
    "int2": 1.20,
    # Ternary: same weak-check caveat as int2 (legitimate TWN error on a
    # Gaussian is ~0.5, all-zeros scores 1.00), so the same tripwire.
    "tern": 1.20,
    "int3": 0.80,
    # rot_ecsq: the 10% builds run it at 1.2-1.9 bpw, where legitimate error is int2-like
    # (RTN 0.60 at 1.2 bpw on real tensors; GPTQv2's error feedback lifts it, 0.81 measured
    # at 1.0 bpw, up to 0.95 on the tiny model's out_proj), so it gets int2's tripwire:
    # scrambled codes still fail. (The 20% folder keeps 0.80: it runs ecsq at >= 2.7 bpw.)
    "ecsq": 1.20,
    "int4": 0.50,
    "int8": 0.15,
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
    # Track 1: rANS-code the integer codes after the technique (pipeline step 4b).
    entropy_code: bool = False
    # Hesitation penalty in the head (pipeline step 6b): a HeadPenaltyConfig JSON, or None.
    head_penalty_path: str | None = None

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
        if self.head_penalty_path and not Path(self.head_penalty_path).is_file():
            problems.append(f"head penalty config not found: {self.head_penalty_path}")
        if self.allow_fallback:
            if self.fallback_technique not in known_techniques:
                problems.append(f"unknown fallback technique '{self.fallback_technique}'")
            if not self.fallback_config_path or not Path(self.fallback_config_path).is_file():
                problems.append("allow_fallback needs an existing fallback_config_path")
        if problems:
            raise ValueError("invalid CompressConfig:\n  - " + "\n  - ".join(problems))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
