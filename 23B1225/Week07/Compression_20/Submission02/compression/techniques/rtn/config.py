"""RTNConfig: which recipe to apply."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...utils.contracts import TechniqueConfig
from ..common.recipe import load_recipe, resolve_relative, validate_recipe


@dataclass(frozen=True)
class RTNConfig(TechniqueConfig):
    recipe: str = ""   # path to a recipe JSON; relative paths resolve against the config file

    @classmethod
    def from_json(cls, path) -> "RTNConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["recipe"] = resolve_relative(path, data.get("recipe"))
        return cls.from_dict(data)

    def validate(self) -> None:
        if self.name != "rtn":
            raise ValueError(f"RTNConfig.name must be 'rtn', got '{self.name}'")
        validate_recipe(self.recipe)

    def load_recipe(self) -> dict:
        return load_recipe(self.recipe)
