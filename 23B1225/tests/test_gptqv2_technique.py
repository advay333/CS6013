"""The GPTQv2 technique end to end on a tiny random Qwen3.5, on CPU.

The kernel is covered by test_gptqv2.py. What is only testable here is the
TWO-STREAM DRIVER, which is where GPTQv2 can go wrong in ways the maths cannot:

  1. Layer 0 must show ZERO asymmetry - nothing upstream is quantised yet, so
     the two streams are the same tensor and dXXT must be exactly zero. If it
     is not, the full-precision stream is being contaminated by the quantised
     one, and the method is calibrating against the wrong reference.
  2. Later layers must show NON-ZERO asymmetry. If they do not, the streams
     are not diverging, which means inps_fp is secretly the quantised stream
     and GPTQv2 has silently degenerated into GPTQ.
  3. alpha=0 through the whole driver must reproduce the gptq technique
     bit-for-bit. That is the end-to-end form of the reduction test, and it is
     what actually proves the fp stream is not contaminated: if inps_fp were
     the quantised stream, alpha=0 would still match, but (1) would fail; if
     the driver mis-propagated either stream, this would fail.

Plus the structural guarantees the gptq technique also has: one entry per
eligible tensor, the live model matching what we ship, non-targets encoded
exactly as RTN encodes them, and the whole pipeline passing validation.

    python tests/test_gptqv2_technique.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

# The submission under test. Week05 is frozen and already passed; the suite
# follows the tree being developed.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission01"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import transformers  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from compression.techniques.gptqv2.apply import GPTQv2Input, GPTQv2Technique  # noqa: E402
from compression.techniques.gptqv2.config import GPTQv2Config  # noqa: E402
from compression.techniques.gptqv2.sequential import (  # noqa: E402
    find_decoder_layers, gptqv2_targets)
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


class TinyGPTQv2(GPTQv2Technique):
    """Random token batches instead of tokenised traces: the tiny checkpoint
    has no tokenizer."""

    def build_input(self, model, eligible, config, device):
        return GPTQv2Input(model=model, eligible=eligible, device=device,
                           recipe=config.load_recipe(), recipe_path=config.recipe,
                           batches=batches(), alpha=config.alpha,
                           percdamp=config.percdamp, blocksize=config.blocksize,
                           compare_v1=config.compare_v1,
                           calibration=config.calibration)


def write_config(work: Path, **extra) -> Path:
    (work / "recipe.json").write_text(json.dumps(TINY_RECIPE), encoding="utf-8")
    (work / "calib.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    p = work / f"gptqv2{extra.get('tag', '')}.json"
    body = {"name": "gptqv2", "recipe": "recipe.json", "calibration": "calib.jsonl",
            "calib_seqlen": 64, "calib_min_len": 8, "blocksize": 16}
    body.update({k: v for k, v in extra.items() if k != "tag"})
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def layer_index(key: str) -> int:
    import re
    return int(re.search(r"layers\.(\d+)\.", key).group(1))


def test_two_streams(base: Path, work: Path) -> None:
    print("the two activation streams:")
    cfg = GPTQv2Config.from_json(write_config(work))
    cfg.validate()
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base), dtype=torch.bfloat16)
    sd0 = {k: v.clone() for k, v in model.state_dict().items()}
    eligible = tuple(k for k in sd0 if "visual" not in k and k != "lm_head.weight")
    targets = gptqv2_targets(model, cfg.load_recipe(), eligible)
    layers, _ = find_decoder_layers(model)
    check(len(layers) >= 2, f"tiny model has {len(layers)} decoder layers, enough to diverge")

    out = TinyGPTQv2().run(model, eligible, cfg, "cpu")
    diag = out.diagnostics["per_tensor"]

    first = min(layer_index(k) for k in targets)
    zero = {k: diag[k]["asymmetry"] for k in targets if layer_index(k) == first}
    later = {k: diag[k]["asymmetry"] for k in targets if layer_index(k) > first}

    check(all(v == 0.0 for v in zero.values()),
          f"layer {first} (the first with targets): asymmetry is exactly zero for all "
          f"{len(zero)} targets - the streams are identical there")
    if later:
        nonzero = sum(v > 0 for v in later.values())
        check(nonzero == len(later),
              f"later layers: asymmetry is non-zero for {nonzero}/{len(later)} targets "
              f"(max {max(later.values()):.4f}) - the streams genuinely diverge")
    else:
        check(False, "no targets beyond the first layer; cannot test divergence")

    return out, targets, eligible, sd0, model


def test_structure(out, targets, eligible, sd0, model, base: Path, work: Path) -> None:
    print("\nstructural guarantees:")
    check(set(out.entries) == set(eligible),
          f"{len(out.entries)} entries, one per eligible name")

    s = out.diagnostics["summary"]
    check(s["targets"] == len(targets) and s["gptqv2_exceptions"] == 0,
          f"{len(targets)} targets, {s['gptqv2_chosen']} took GPTQv2, "
          f"{s['rtn_chosen']} fell to the RTN referee, {s['gptqv2_exceptions']} exceptions")
    produced = {out.entries[k].produced_by for k in targets}
    check(produced <= {"gptqv2", "rtn"}, f"targets record who produced them: {sorted(produced)}")
    check("v2_minus_v1" in s,
          f"compare_v1 recorded the like-for-like delta: {s.get('v2_minus_v1')}")

    sd1 = model.state_dict()
    mismatch = [k for k in targets
                if not torch.equal(sd1[k], affine_int.dequantize(
                    out.entries[k].tensors, out.entries[k].params).to(sd1[k].dtype))]
    check(not mismatch, "live model weights equal the decoded entries for every target")
    untouched = [k for k in sd0 if k not in targets and not torch.equal(sd0[k], sd1[k])]
    check(not untouched, "nothing but the targets was modified")

    rtn_cfg = work / "rtn.json"
    rtn_cfg.write_text(json.dumps({"name": "rtn", "recipe": str(work / "recipe.json")}),
                       encoding="utf-8")
    fresh = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base), dtype=torch.bfloat16)
    rtn = RTNTechnique().run(fresh, eligible, RTNConfig.from_json(rtn_cfg), "cpu")
    others = [k for k in eligible if k not in targets]
    diff = [k for k in others
            if out.entries[k].params != rtn.entries[k].params
            or any(not torch.equal(out.entries[k].tensors[f], rtn.entries[k].tensors[f])
                   for f in out.entries[k].tensors)]
    check(not diff,
          f"the {len(others)} non-target tensors are encoded exactly as RTN encodes them")


def test_alpha_zero_matches_gptq(base: Path, work: Path) -> None:
    """alpha=0 through the whole driver must reproduce the gptq technique's
    own output - the end-to-end version of the kernel reduction test."""
    print("\nalpha=0 through the driver equals the gptq technique:")
    from compression.techniques.gptq.apply import GPTQInput, GPTQTechnique
    from compression.techniques.gptq.config import GPTQConfig

    class TinyGPTQ(GPTQTechnique):
        def build_input(self, model, eligible, config, device):
            return GPTQInput(model=model, eligible=eligible, device=device,
                             recipe=config.load_recipe(), recipe_path=config.recipe,
                             batches=batches(), percdamp=config.percdamp,
                             blocksize=config.blocksize, calibration=config.calibration)

    def fresh():
        return transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            str(base), dtype=torch.bfloat16)

    m1 = fresh()
    eligible = tuple(k for k in m1.state_dict() if "visual" not in k
                     and k != "lm_head.weight")
    v2_cfg = GPTQv2Config.from_json(write_config(work, alpha=0.0, compare_v1=False,
                                                 tag="_a0"))
    a = TinyGPTQv2().run(m1, eligible, v2_cfg, "cpu")

    (work / "gptq_ref.json").write_text(json.dumps(
        {"name": "gptq", "recipe": str(work / "recipe.json"),
         "calibration": str(work / "calib.jsonl"), "calib_seqlen": 64,
         "calib_min_len": 8, "blocksize": 16}), encoding="utf-8")
    b = TinyGPTQ().run(fresh(), eligible, GPTQConfig.from_json(work / "gptq_ref.json"), "cpu")

    diff = [k for k in eligible
            if a.entries[k].params != b.entries[k].params
            or any(not torch.equal(a.entries[k].tensors[f], b.entries[k].tensors[f])
                   for f in a.entries[k].tensors)]
    check(not diff,
          f"alpha=0 reproduces the gptq technique bit-for-bit on all {len(eligible)} "
          f"tensors" + (f"; {len(diff)} differ, e.g. {diff[:3]}" if diff else ""))


def test_pipeline(base: Path, work: Path) -> None:
    print("\nfull pipeline with GPTQv2:")
    saved = TECHNIQUES.get("gptqv2")
    TECHNIQUES["gptqv2"] = TinyGPTQv2
    try:
        cfg = replace(make_config(work, base, "out_v2"), technique="gptqv2",
                      technique_config_path=str(write_config(work, tag="_pipe")))
        on_disk = TinyPipeline(cfg).flow()
    finally:
        TECHNIQUES["gptqv2"] = saved
    meta = json.loads((work / "out_v2" / "compression_config.json").read_text(encoding="utf-8"))
    produced = {e["produced_by"] for e in meta["entries"].values()}
    check(meta["technique"]["name"] == "gptqv2",
          f"artifact records technique {meta['technique']['name']}; producers {sorted(produced)}")
    check(meta["technique"]["config"]["alpha"] == 0.25
          and meta["technique"]["config"]["use_awq"] is False,
          "artifact records alpha and use_awq, so the run is reproducible from metadata")
    check(meta["validation"]["compared_to_reference"] > 0 and on_disk["size_frac"] > 0,
          "validation and post-save checks passed")


def test_config(work: Path) -> None:
    print("\nGPTQv2Config:")
    cfg = GPTQv2Config.from_json(write_config(work))
    check(Path(cfg.calibration).is_absolute() and Path(cfg.recipe).is_absolute(),
          "relative recipe and calibration paths resolve against the config file")
    try:
        replace(cfg, use_awq=True).validate()
        check(False, "use_awq=True should be refused until Phase 2")
    except ValueError as exc:
        check("not implemented" in str(exc),
              "use_awq=True fails loudly rather than silently running without AWQ")
    try:
        replace(cfg, alpha=-1.0).validate()
        check(False, "negative alpha should fail")
    except ValueError as exc:
        check("alpha" in str(exc), "negative alpha fails validation")
    try:
        replace(cfg, calibration=str(work / "missing.jsonl")).validate()
        check(False, "missing calibration file should fail validation")
    except ValueError as exc:
        check("calibration file not found" in str(exc),
              "missing calibration file fails before any load")

    shipped = GPTQv2Config.from_json(
        _SUB / "compression" / "techniques" / "gptqv2" / "default_config.json")
    check(shipped.name == "gptqv2" and shipped.alpha == 0.25 and shipped.use_awq is False,
          f"shipped default_config.json parses: alpha {shipped.alpha}, "
          f"use_awq {shipped.use_awq}")
    try:
        shipped.validate()
        check(True, "shipped config validates: recipe and calibration traces are in the "
                    "submission")
    except ValueError as exc:
        check(False, f"shipped config does not validate: {exc}")
    check("gptqv2" in TECHNIQUES and TECHNIQUES["gptqv2"].name == "gptqv2",
          f"registered in the technique registry: {sorted(TECHNIQUES)}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")
        out, targets, eligible, sd0, model = test_two_streams(base, work)
        test_structure(out, targets, eligible, sd0, model, base, work)
        test_alpha_zero_matches_gptq(base, work)
        test_pipeline(base, work)
        test_config(work)
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
