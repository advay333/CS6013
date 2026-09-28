"""The GPTQ technique on a tiny random Qwen3.5, on CPU.

  1. Argument capture: replaying each decoder layer with the arguments captured
     for its layer type reproduces the model's own layer outputs exactly, under
     eager attention, where full-attention layers need their causal mask.
     Replaying layer 0's arguments everywhere (the pre-M4 driver) does not.
  2. The technique: every target gets an entry, the live model's weights equal
     the decoded entries (so later layers were calibrated on what we ship), and
     everything GPTQ does not quantise is encoded exactly as RTN encodes it.
  3. The full pipeline runs with GPTQ and passes validation.
  4. GPTQConfig refuses a missing calibration file and resolves relative paths.

    python tests/test_gptq_technique.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

# The submission under test. Week05 and Week06/Submission01 are frozen and
# already submitted; the suite follows the tree being developed. Compression_40 is the target that still
# carries w4g64_mixed, which test_rtn_equivalence pins against.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import transformers  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from compression.techniques.gptq.apply import GPTQInput, GPTQTechnique  # noqa: E402
from compression.techniques.gptq.config import GPTQConfig  # noqa: E402
from compression.techniques.gptq.sequential import (  # noqa: E402
    capture_inputs, find_decoder_layers, gptq_targets, layer_type,
)
from compression.techniques.rtn.apply import RTNTechnique  # noqa: E402
from compression.techniques.rtn.config import RTNConfig  # noqa: E402
from test_pipeline_tiny import TinyPipeline, make_config  # noqa: E402
from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def batches(n=4, length=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 500, (1, length), generator=g) for _ in range(n)]


class TinyGPTQ(GPTQTechnique):
    """Random token batches instead of tokenised traces: the tiny checkpoint
    has no tokenizer."""

    def build_input(self, model, eligible, config, device):
        return GPTQInput(model=model, eligible=eligible, device=device,
                         recipe=config.load_recipe(), recipe_path=config.recipe,
                         batches=batches(), percdamp=config.percdamp,
                         blocksize=config.blocksize, calibration=config.calibration)


def write_gptq_config(work: Path) -> Path:
    (work / "recipe.json").write_text(json.dumps(TINY_RECIPE), encoding="utf-8")
    (work / "calib.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    p = work / "gptq.json"
    p.write_text(json.dumps({"name": "gptq", "recipe": "recipe.json", "calibration": "calib.jsonl",
                             "calib_seqlen": 64, "calib_min_len": 8, "blocksize": 16}),
                 encoding="utf-8")
    return p


def test_capture_replay(base: Path) -> None:
    print("per-type argument capture reproduces the model's layer outputs (eager attention):")
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base), dtype=torch.float32, attn_implementation="eager").eval()
    layers, prefix = find_decoder_layers(model)
    check(prefix == "model.language_model.layers", f"decoder layers found at {prefix}")
    types = [layer_type(l) for l in layers]
    check(set(types) == {"linear_attention", "full_attention"}, f"layer types {types}")

    bs = batches(n=2)
    hiddens, kwargs_by_type = capture_inputs(model, layers, bs, "cpu")

    outs = {}
    hooks = [l.register_forward_hook(lambda m, a, o, i=i: outs.__setitem__(i, o.detach()))
             for i, l in enumerate(layers)]
    with torch.no_grad():
        model(bs[0], use_cache=False)
    for h in hooks:
        h.remove()

    h_own = h_l0 = hiddens[0]
    worst_own = worst_l0 = 0.0
    with torch.no_grad():
        for i, layer in enumerate(layers):
            h_own = layer(h_own, **kwargs_by_type[types[i]][0])
            h_l0 = layer(h_l0, **kwargs_by_type[types[0]][0])
            worst_own = max(worst_own, (h_own - outs[i]).abs().max().item())
            worst_l0 = max(worst_l0, (h_l0 - outs[i]).abs().max().item())
    check(worst_own == 0.0, f"own-type arguments: max abs difference {worst_own:.2e}")
    check(worst_l0 > 1e-3, f"layer-0 arguments everywhere: max abs difference {worst_l0:.2e} "
                           f"(the bug this capture fixes)")


def test_technique(base: Path, work: Path) -> None:
    print("\nGPTQ technique on the tiny model:")
    cfg = GPTQConfig.from_json(write_gptq_config(work))
    cfg.validate()

    def fresh():
        return transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(base), dtype=torch.bfloat16)

    model = fresh()
    sd0 = {k: v.clone() for k, v in model.state_dict().items()}
    eligible = tuple(k for k in sd0 if "visual" not in k and k != "lm_head.weight")
    targets = gptq_targets(model, cfg.load_recipe(), eligible)
    out = TinyGPTQ().run(model, eligible, cfg, "cpu")

    check(set(out.entries) == set(eligible), f"{len(out.entries)} entries, one per eligible name")
    chosen = {out.entries[k].produced_by for k in targets}
    s = out.diagnostics["summary"]
    check(s["targets"] == len(targets) and s["gptq_chosen"] > 0 and s["gptq_exceptions"] == 0,
          f"{len(targets)} targets: GPTQ chosen for {s['gptq_chosen']}, RTN referee for "
          f"{s['rtn_chosen']}, {s['gptq_exceptions']} exceptions")
    check(chosen <= {"gptq", "rtn"}, f"targets record who produced them: {sorted(chosen)}")

    sd1 = model.state_dict()
    mismatch = [k for k in targets
                if not torch.equal(sd1[k], affine_int.dequantize(out.entries[k].tensors,
                                                                 out.entries[k].params).to(sd1[k].dtype))]
    check(not mismatch, "live model weights equal the decoded entries for every target")
    untouched = [k for k in sd0 if k not in targets and not torch.equal(sd0[k], sd1[k])]
    check(not untouched, "nothing but the targets was modified")

    rtn_cfg_path = work / "rtn.json"
    rtn_cfg_path.write_text(json.dumps({"name": "rtn", "recipe": str(work / "recipe.json")}), encoding="utf-8")
    rtn = RTNTechnique().run(fresh(), eligible, RTNConfig.from_json(rtn_cfg_path), "cpu")
    others = [k for k in eligible if k not in targets]
    diff = [k for k in others
            if out.entries[k].params != rtn.entries[k].params
            or any(not torch.equal(out.entries[k].tensors[f], rtn.entries[k].tensors[f])
                   for f in out.entries[k].tensors)]
    check(not diff, f"the {len(others)} non-target tensors are encoded exactly as RTN encodes them")


def test_pipeline(base: Path, work: Path) -> None:
    print("\nfull pipeline with GPTQ:")
    saved = TECHNIQUES["gptq"]
    TECHNIQUES["gptq"] = TinyGPTQ
    try:
        cfg = replace(make_config(work, base, "out_gptq"), technique="gptq",
                      technique_config_path=str(write_gptq_config(work)))
        on_disk = TinyPipeline(cfg).flow()
    finally:
        TECHNIQUES["gptq"] = saved
    meta = json.loads((work / "out_gptq" / "compression_config.json").read_text(encoding="utf-8"))
    produced = {e["produced_by"] for e in meta["entries"].values()}
    check(meta["technique"]["name"] == "gptq" and "gptq" in produced,
          f"artifact records technique gptq; producers {sorted(produced)}")
    check(meta["validation"]["compared_to_reference"] > 0 and on_disk["size_frac"] > 0,
          "validation and post-save checks passed")


def test_config(work: Path) -> None:
    print("\nGPTQConfig:")
    p = write_gptq_config(work)
    cfg = GPTQConfig.from_json(p)
    check(Path(cfg.calibration).is_absolute() and Path(cfg.recipe).is_absolute(),
          "relative recipe and calibration paths resolve against the config file")
    try:
        replace(cfg, calibration=str(work / "missing.jsonl")).validate()
        check(False, "missing calibration file should fail validation")
    except ValueError as exc:
        check("calibration file not found" in str(exc), "missing calibration file fails before any load")
    shipped = GPTQConfig.from_json(_SUB / "compression" / "techniques" / "gptq" / "default_config.json")
    check(shipped.name == "gptq" and shipped.calib_seqlen == 4096,
          "shipped default_config.json parses")
    try:
        shipped.validate()
        check(True, "shipped config validates: recipe and calibration traces are in the submission")
    except ValueError as exc:
        check(False, f"shipped config does not validate: {exc}")
    sys.path.insert(0, str(_SUB))
    import compress
    # Not cosmetic: the spec requires the defaults to reproduce the submitted
    # artifact with no extra flags, so this must track whatever shipped.
    check(compress.DEFAULT_TECHNIQUE == "gptqv2",
          f"compress.py defaults to the submitted technique, got "
          f"{compress.DEFAULT_TECHNIQUE!r}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")
        test_capture_replay(base)
        test_technique(base, work)
        test_pipeline(base, work)
        test_config(work)
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
