"""Technique registry. The pipeline looks techniques up here by name; adding a
technique means adding its folder and one line below, never editing the
pipeline."""

from __future__ import annotations

from .gptq.apply import GPTQTechnique
from .rtn.apply import RTNTechnique

TECHNIQUES = {t.name: t for t in (RTNTechnique, GPTQTechnique)}
