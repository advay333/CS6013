"""GPTQv2 technique: sequential asymmetric-calibration GPTQ for decoder-layer
Linears, the default encode for everything else.

Identical in shape to the gptq technique - same recipe, same codec, same RTN
referee, same treatment of everything it does not quantise itself - so the two
are directly comparable. The only differences are the asymmetry term in the
kernel and the second activation stream the driver carries to compute it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...utils.contracts import EncodedEntry, EncodedModel, Technique, TechniqueInput
from ..common.encode import encode_default
from .calibration import build_batches, load_traces
from .config import GPTQv2Config
from .sequential import gptqv2_targets, quantize_sequential_v2


@dataclass
class GPTQv2Input(TechniqueInput):
    recipe: dict = field(default_factory=dict)
    recipe_path: str = ""
    batches: list = field(default_factory=list)
    alpha: float = 0.25
    percdamp: float | None = None
    blocksize: int = 128
    compare_v1: bool = True
    use_awq: bool = False
    awq_grid: int = 20
    awq_exclude: tuple = ()
    calibration: str = ""


class GPTQv2Technique(Technique):
    name = "gptqv2"
    config_cls = GPTQv2Config
    input_cls = GPTQv2Input

    def build_input(self, model, eligible, config: GPTQv2Config, device):
        from transformers import AutoTokenizer

        tok_path = config.tokenizer or getattr(model, "name_or_path", None)
        if not tok_path:
            raise ValueError("no tokenizer: set GPTQv2Config.tokenizer, the model has "
                             "no name_or_path")
        tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        batches = build_batches(tokenizer, load_traces(config.calibration),
                                n_samples=config.calib_samples, seq_len=config.calib_seqlen,
                                seed=config.calib_seed, min_len=config.calib_min_len)
        return GPTQv2Input(model=model, eligible=eligible, device=device,
                           recipe=config.load_recipe(), recipe_path=config.recipe,
                           batches=batches, alpha=config.alpha,
                           percdamp=config.percdamp, blocksize=config.blocksize,
                           compare_v1=config.compare_v1, use_awq=config.use_awq,
                           awq_grid=config.awq_grid, awq_exclude=config.awq_exclude,
                           calibration=config.calibration_source or config.calibration)

    @torch.no_grad()
    def apply(self, inp: GPTQv2Input) -> EncodedModel:
        model = inp.model
        targets = gptqv2_targets(model, inp.recipe, inp.eligible)
        sd = model.state_dict()

        # Everything GPTQv2 does not touch, encoded from the pristine model first.
        entries: dict[str, EncodedEntry] = {}
        counts: dict[str, int] = {}
        for name in inp.eligible:
            if name not in targets:
                entries[name], label = encode_default(name, sd[name], inp.recipe,
                                                      inp.device, "rtn")
                counts[label] = counts.get(label, 0) + 1
        print(f"[gptqv2] {len(targets)} targets; {len(entries)} other tensors encoded: "
              + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
        print(f"[gptqv2] alpha {inp.alpha}  compare_v1 {inp.compare_v1}  "
              f"use_awq {inp.use_awq}  awq_grid {inp.awq_grid}  "
              f"awq_exclude {list(inp.awq_exclude)}")

        model.to(inp.device)
        try:
            seq_entries, diag = quantize_sequential_v2(
                model, inp.batches, targets, inp.device, alpha=inp.alpha,
                percdamp=inp.percdamp, blocksize=inp.blocksize,
                compare_v1=inp.compare_v1, use_awq=inp.use_awq,
                awq_grid=inp.awq_grid, awq_exclude=tuple(inp.awq_exclude))
        finally:
            model.to("cpu")

        missing = sorted(set(targets) - set(seq_entries))
        if missing:
            raise RuntimeError(f"GPTQv2 produced no entry for {len(missing)} targets: "
                               f"{missing[:5]}")
        entries.update(seq_entries)

        chosen = [d["chosen"] for d in diag.values()]
        summary = {"targets": len(targets),
                   "gptqv2_chosen": chosen.count("gptqv2") + chosen.count("gptqv2+awq"),
                   "rtn_chosen": chosen.count("rtn") + chosen.count("rtn+awq"),
                   "chosen_by_candidate": {c: chosen.count(c) for c in sorted(set(chosen))},
                   "gptqv2_exceptions": sum("gptqv2_exception" in d for d in diag.values())}

        # What the asymmetry term actually bought, per tensor, on identical
        # Hessians and identical streams. This is the number Phase 3 compares,
        # so it goes in the artifact metadata, not only into the run log.
        #
        # Reported as DIFFERENCES, never ratios: asymmetric_score drops a
        # W-independent constant, so score_a / score_b is meaningless while
        # score_a - score_b is exactly the quantity being optimised.
        both = [(d["gptqv2_score"], d["gptq_score"]) for d in diag.values()
                if d.get("gptqv2_score") is not None and d.get("gptq_score") is not None]
        if both:
            deltas = sorted(v2 - v1 for v2, v1 in both)
            summary["v2_minus_v1"] = {
                "n": len(deltas),
                "median": round(deltas[len(deltas) // 2], 6),
                "best": round(deltas[0], 6),
                "worst": round(deltas[-1], 6),
                "improved": sum(d < 0 for d in deltas),
            }
        # What AWQ bought: best AWQ candidate minus the plain GPTQv2 candidate,
        # per tensor, on the same objective. Negative means AWQ helped. The
        # referee only takes the AWQ candidate when this is negative.
        if inp.use_awq:
            gains, alphas = [], []
            for d in diag.values():
                sc = d.get("scores", {})
                awq_best = min((sc[k] for k in ("rtn+awq", "gptqv2+awq") if k in sc),
                               default=None)
                if awq_best is not None and "gptqv2" in sc:
                    gains.append(awq_best - sc["gptqv2"])
                if d.get("awq_alpha") is not None:
                    alphas.append(d["awq_alpha"])
            gains.sort()
            alphas.sort()
            summary["awq"] = {
                "tensors_with_awq_candidate": len(gains),
                "awq_chosen": sum(c.endswith("+awq") for c in chosen),
                "awq_minus_plain_median": round(gains[len(gains) // 2], 6) if gains else None,
                "awq_minus_plain_best": round(gains[0], 6) if gains else None,
                "improved": sum(g < 0 for g in gains),
                "alpha_median": round(alphas[len(alphas) // 2], 4) if alphas else None,
                "alpha_zero": sum(a == 0 for a in alphas),
                "guard_rejected_tensors": sum(bool(d.get("awq_guard_rejected"))
                                              for d in diag.values()),
            }
        asym = [d["asymmetry"] for d in diag.values() if d.get("asymmetry") is not None]
        if asym:
            asym.sort()
            summary["asymmetry"] = {"median": round(asym[len(asym) // 2], 4),
                                    "max": round(asym[-1], 4)}
        print(f"[gptqv2] {summary}")

        return EncodedModel(
            entries=entries,
            technique=self.name,
            technique_config={"name": self.name, "recipe_path": inp.recipe_path,
                              "recipe": inp.recipe, "calibration": inp.calibration,
                              "calib_batches": len(inp.batches),
                              "calib_tokens": int(sum(b.shape[1] for b in inp.batches)),
                              "alpha": inp.alpha, "percdamp": inp.percdamp,
                              "blocksize": inp.blocksize, "use_awq": inp.use_awq,
                              "awq_grid": inp.awq_grid,
                              "awq_exclude": list(inp.awq_exclude)},
            diagnostics={"summary": summary, "per_tensor": diag, "other_counts": counts},
        )
