"""The contract between the pipeline and a compression technique.

The pipeline is technique-agnostic: it loads the model, guards the vision
tower, and after the technique has run it validates, measures and saves. The
technique only decides how each eligible tensor is encoded. Everything that
crosses that boundary is defined here, and nowhere else, so the pipeline can
consume any technique's output without knowing which technique produced it.

Each technique supplies, in its own folder:
    * a `TechniqueConfig` subclass   - what the technique needs to be told
    * a `TechniqueInput` subclass    - what it needs at run time (always the model)
    * a `Technique` subclass         - build_input() and apply()

The output type, `EncodedModel`, is deliberately NOT per-technique. A
technique may subclass it to carry extra diagnostics, but the fields the
pipeline reads are fixed here.
"""

from __future__ import annotations

import dataclasses
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TechniqueConfig(ABC):
    """Everything a technique is told before the model is loaded."""

    name: str

    @abstractmethod
    def validate(self) -> None:
        """Raise if the config cannot work. Runs BEFORE the model loads, so a
        bad recipe or a missing calibration file costs seconds, not a 4B load."""

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "TechniqueConfig":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "TechniqueConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            # A typo in a config key must not silently fall back to a default.
            raise ValueError(
                f"{cls.__name__}: unknown config keys {unknown}; "
                f"expected a subset of {sorted(known)}")
        return cls(**data)


@dataclass
class TechniqueInput:
    """What a technique receives at run time. Subclasses add their own fields
    (calibration batches, a tokenizer, ...)."""

    model: nn.Module
    eligible: tuple[str, ...]   # deduplicated, non-vision state-dict names
    device: str


@dataclass(frozen=True)
class EncodedEntry:
    """One tensor, encoded. `codec` names the storage layout and must exist in
    both `compression.codecs.ENCODERS` and `decompression.codecs.DECODERS`."""

    codec: str
    tensors: dict[str, torch.Tensor]   # field name -> stored tensor
    params: dict                        # codec parameters, JSON-serialisable
    produced_by: str                    # the technique that actually produced it


@dataclass
class EncodedModel:
    """A technique's complete output: exactly one entry per eligible name."""

    entries: dict[str, EncodedEntry]
    technique: str
    technique_config: dict
    diagnostics: dict = field(default_factory=dict)


class Technique(ABC):
    """Base class every technique implements.

    The three class attributes are checked when the subclass is DEFINED, so a
    technique that forgets one fails at import time rather than halfway
    through a 4B run. An intermediate base class that is not meant to be used
    directly can opt out by setting `_abstract = True` in its own body.
    """

    name: ClassVar[str]
    config_cls: ClassVar[type[TechniqueConfig]]
    input_cls: ClassVar[type[TechniqueInput]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("_abstract", False):
            return

        name = getattr(cls, "name", None)
        if not isinstance(name, str) or not name:
            raise TypeError(f"{cls.__name__} must define a non-empty `name`")

        config_cls = getattr(cls, "config_cls", None)
        if not (isinstance(config_cls, type) and issubclass(config_cls, TechniqueConfig)):
            raise TypeError(
                f"{cls.__name__}.config_cls must be a TechniqueConfig subclass, "
                f"got {config_cls!r}")

        input_cls = getattr(cls, "input_cls", None)
        if not (isinstance(input_cls, type) and issubclass(input_cls, TechniqueInput)):
            raise TypeError(
                f"{cls.__name__}.input_cls must be a TechniqueInput subclass, "
                f"got {input_cls!r}")

    @abstractmethod
    def build_input(self, model: nn.Module, eligible: tuple[str, ...],
                    config: TechniqueConfig, device: str) -> TechniqueInput:
        """Prepare everything `apply` needs. Owned by the technique so the
        pipeline never has to know that, say, GPTQ wants calibration data."""

    @abstractmethod
    def apply(self, inp: TechniqueInput) -> EncodedModel:
        """Encode every eligible tensor. May mutate `inp.model`."""

    def run(self, model: nn.Module, eligible: tuple[str, ...],
            config: TechniqueConfig, device: str) -> EncodedModel:
        """What the pipeline calls. Type-checks both sides of the boundary, so
        a technique handing back the wrong thing fails here, by name."""
        if not isinstance(config, self.config_cls):
            raise TypeError(
                f"technique '{self.name}' expects {self.config_cls.__name__}, "
                f"got {type(config).__name__}")

        inp = self.build_input(model, tuple(eligible), config, device)
        if not isinstance(inp, self.input_cls):
            raise TypeError(
                f"technique '{self.name}'.build_input returned "
                f"{type(inp).__name__}, expected {self.input_cls.__name__}")

        out = self.apply(inp)
        if not isinstance(out, EncodedModel):
            raise TypeError(
                f"technique '{self.name}'.apply returned {type(out).__name__}, "
                f"expected EncodedModel")
        bad = [k for k, e in out.entries.items() if not isinstance(e, EncodedEntry)]
        if bad:
            raise TypeError(
                f"technique '{self.name}' returned non-EncodedEntry values for "
                f"{bad[:5]}")
        return out
