"""Round-to-nearest over every eligible tensor, as the recipe dictates."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...utils.contracts import EncodedEntry, EncodedModel, Technique, TechniqueInput
from ..common.encode import encode_default
from .config import RTNConfig


@dataclass
class RTNInput(TechniqueInput):
    recipe: dict = field(default_factory=dict)
    recipe_path: str = ""


class RTNTechnique(Technique):
    name = "rtn"
    config_cls = RTNConfig
    input_cls = RTNInput

    def build_input(self, model, eligible, config, device):
        return RTNInput(model=model, eligible=eligible, device=device,
                        recipe=config.load_recipe(), recipe_path=config.recipe)

    @torch.no_grad()
    def apply(self, inp: RTNInput) -> EncodedModel:
        sd = inp.model.state_dict()
        entries: dict[str, EncodedEntry] = {}
        counts: dict[str, int] = {}
        for name in inp.eligible:
            entries[name], label = encode_default(name, sd[name], inp.recipe, inp.device, self.name)
            counts[label] = counts.get(label, 0) + 1

        print(f"[rtn] encoded {len(entries)} tensors: "
              + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
        return EncodedModel(
            entries=entries,
            technique=self.name,
            technique_config={"name": self.name, "recipe_path": inp.recipe_path,
                              "recipe": inp.recipe},
            diagnostics={"scheme_counts": counts},
        )
