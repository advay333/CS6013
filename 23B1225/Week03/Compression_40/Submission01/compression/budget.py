"""Analytic size accounting.

Rule: never start a GPU run without knowing what the artifact will weigh.

The measured quantity is the compressed checkpoint's state dict:
sum(numel * element_size). Vision-tower bytes are excluded from BOTH the
numerator and the denominator, so `baseline_bytes` must be the fp16
*language-only* total and vision tensors must be added with vision=True.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def bits_per_weight(bits: int, group_size: int, scale_bits: int = 16,
                    zero_bits: int | None = None) -> float:
    """Amortised bits/weight for group-wise affine quantisation, including
    scale and zero-point overhead. This is the number that has to sit under
    0.16 * target_pct."""
    if group_size <= 0:
        raise ValueError("pass an explicit group size (channel length for per-channel)")
    zb = bits if zero_bits is None else zero_bits
    return bits + (scale_bits + zb) / group_size


@dataclass
class TensorCost:
    name: str
    numel: int
    scheme: str
    bytes: int
    vision: bool = False

    @property
    def bpw(self) -> float:
        return 8.0 * self.bytes / max(self.numel, 1)


@dataclass
class Budget:
    """`baseline_bytes` is the fp16 language-only, tie-deduplicated total."""
    baseline_bytes: int
    items: list[TensorCost] = field(default_factory=list)

    def add(self, name: str, numel: int, scheme: str, nbytes: int,
            vision: bool = False) -> None:
        self.items.append(TensorCost(name, numel, scheme, int(nbytes), vision))

    @property
    def counted(self) -> list[TensorCost]:
        return [i for i in self.items if not i.vision]

    @property
    def total_bytes(self) -> int:
        return sum(i.bytes for i in self.counted)

    @property
    def vision_bytes(self) -> int:
        return sum(i.bytes for i in self.items if i.vision)

    @property
    def total_params(self) -> int:
        return sum(i.numel for i in self.counted)

    @property
    def ratio(self) -> float:
        return self.total_bytes / max(self.baseline_bytes, 1)

    def report(self, top: int = 15) -> str:
        lines = [
            "--- budget (vision excluded from both sides) ---",
            f"language params : {self.total_params:,}",
            f"baseline fp16   : {self.baseline_bytes / 2**20:,.1f} MiB",
            f"compressed      : {self.total_bytes / 2**20:,.1f} MiB",
            f"ratio           : {100 * self.ratio:.2f}%  "
            f"({8.0 * self.total_bytes / max(self.total_params, 1):.3f} bits/param)",
            f"vision (kept, uncounted): {self.vision_bytes / 2**20:,.1f} MiB",
            "",
            "largest counted contributors:",
        ]
        for it in sorted(self.counted, key=lambda x: -x.bytes)[:top]:
            lines.append(
                f"  {it.bytes / 2**20:9.2f} MiB  {it.bpw:5.2f} b/w  "
                f"{it.scheme:<18} {it.name}"
            )
        return "\n".join(lines)

    def assert_under(self, target_pct: float, margin_pct: float = 1.0) -> None:
        """Fail loudly before wasting GPU hours."""
        limit = (target_pct - margin_pct) / 100.0
        if self.ratio > limit:
            raise RuntimeError(
                f"config lands at {100 * self.ratio:.2f}% of the fp16 language "
                f"baseline, over the {target_pct}% target "
                f"(required margin {margin_pct}%). Aborting before save."
            )
