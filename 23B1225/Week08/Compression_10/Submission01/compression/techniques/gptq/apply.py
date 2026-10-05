"""GPTQ technique: sequential GPTQ for decoder-layer Linears, the default
encode for everything else."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...utils.contracts import EncodedEntry, EncodedModel, Technique, TechniqueInput
from ..common.encode import encode_default
from .calibration import build_batches, load_traces
from .config import GPTQConfig
from .sequential import gptq_targets, quantize_sequential


@dataclass
class GPTQInput(TechniqueInput):
    recipe: dict = field(default_factory=dict)
    recipe_path: str = ""
    batches: list = field(default_factory=list)
    percdamp: float | None = None
    blocksize: int = 128
    calibration: str = ""


class GPTQTechnique(Technique):
    name = "gptq"
    config_cls = GPTQConfig
    input_cls = GPTQInput

    def build_input(self, model, eligible, config: GPTQConfig, device):
        from transformers import AutoTokenizer

        tok_path = config.tokenizer or getattr(model, "name_or_path", None)
        if not tok_path:
            raise ValueError("no tokenizer: set GPTQConfig.tokenizer, the model has no name_or_path")
        tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        batches = build_batches(tokenizer, load_traces(config.calibration),
                                n_samples=config.calib_samples, seq_len=config.calib_seqlen,
                                seed=config.calib_seed, min_len=config.calib_min_len)
        return GPTQInput(model=model, eligible=eligible, device=device,
                         recipe=config.load_recipe(), recipe_path=config.recipe,
                         batches=batches, percdamp=config.percdamp,
                         blocksize=config.blocksize, calibration=config.calibration)

    @torch.no_grad()
    def apply(self, inp: GPTQInput) -> EncodedModel:
        model = inp.model
        targets = gptq_targets(model, inp.recipe, inp.eligible)
        sd = model.state_dict()

        # Everything GPTQ does not touch, encoded from the pristine model first.
        entries: dict[str, EncodedEntry] = {}
        counts: dict[str, int] = {}
        for name in inp.eligible:
            if name not in targets:
                entries[name], label = encode_default(name, sd[name], inp.recipe, inp.device, "rtn")
                counts[label] = counts.get(label, 0) + 1
        print(f"[gptq] {len(targets)} GPTQ targets; {len(entries)} other tensors encoded: "
              + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))

        model.to(inp.device)
        try:
            seq_entries, diag = quantize_sequential(model, inp.batches, targets, inp.device,
                                                    percdamp=inp.percdamp,
                                                    blocksize=inp.blocksize)
        finally:
            model.to("cpu")

        missing = sorted(set(targets) - set(seq_entries))
        if missing:
            raise RuntimeError(f"GPTQ produced no entry for {len(missing)} targets: {missing[:5]}")
        entries.update(seq_entries)

        chosen = [d["chosen"] for d in diag.values()]
        summary = {"targets": len(targets), "gptq_chosen": chosen.count("gptq"),
                   "rtn_chosen": chosen.count("rtn"),
                   "gptq_exceptions": sum("gptq_exception" in d for d in diag.values())}
        print(f"[gptq] {summary}")
        return EncodedModel(
            entries=entries,
            technique=self.name,
            technique_config={"name": self.name, "recipe_path": inp.recipe_path,
                              "recipe": inp.recipe, "calibration": inp.calibration,
                              "calib_batches": len(inp.batches),
                              "calib_tokens": int(sum(b.shape[1] for b in inp.batches)),
                              "percdamp": inp.percdamp, "blocksize": inp.blocksize},
            diagnostics={"summary": summary, "per_tensor": diag, "other_counts": counts},
        )
