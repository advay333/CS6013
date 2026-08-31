"""Analytic size accounting.

Rule: never start a GPU run without knowing what the artifact will weigh.
`plan_cost` answers that from the config alone, in seconds, on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def bits_per_weight(bits: int, group_size: int, scale_bits: int = 16,
                    zero_bits: int | None = None) -> float:
    """Amortised bits/weight for group-wise integer quantisation.

    group_size <= 0 means one scale per output channel; pass the channel
    length as group_size in that case so the overhead is charged correctly.
    """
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

    @property
    def bpw(self) -> float:
        return 8.0 * self.bytes / max(self.numel, 1)


@dataclass
class Budget:
    baseline_bytes: int
    items: list[TensorCost] = field(default_factory=list)

    def add(self, name: str, numel: int, scheme: str, nbytes: int) -> None:
        self.items.append(TensorCost(name, numel, scheme, int(nbytes)))

    @property
    def total_bytes(self) -> int:
        return sum(i.bytes for i in self.items)

    @property
    def total_params(self) -> int:
        return sum(i.numel for i in self.items)

    @property
    def ratio(self) -> float:
        return self.total_bytes / self.baseline_bytes

    def report(self, top: int = 12) -> str:
        lines = [
            f"params      : {self.total_params:,}",
            f"baseline    : {self.baseline_bytes / 2**20:,.1f} MiB",
            f"compressed  : {self.total_bytes / 2**20:,.1f} MiB",
            f"ratio       : {100 * self.ratio:.2f}%  "
            f"({8.0 * self.total_bytes / max(self.total_params, 1):.3f} bits/param)",
            "",
            "largest contributors:",
        ]
        for it in sorted(self.items, key=lambda x: -x.bytes)[:top]:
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
                f"config lands at {100 * self.ratio:.2f}% of baseline, "
                f"over the {target_pct}% target (margin {margin_pct}%)"
            )
