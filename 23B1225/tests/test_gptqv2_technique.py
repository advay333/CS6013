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
  3. alpha=0 through the whole driver must reproduce the gptq technique, up to
     rounding-boundary flips (see compare_entries - bit-equality is the wrong
     assertion here and the measurement is in its docstring). This is what
     proves the fp stream is not contaminated: if inps_fp were the quantised
     stream, alpha=0 would still match, but (1) would fail; if the driver
     mis-propagated either stream, this would fail wholesale rather than at
     the boundary.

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

# The submission under test. Week01-Week06 are frozen and already submitted;
# the suite follows the tree being developed. The w4g64_mixed recipe the
# size and recipe tests pin against lives in tests/fixtures.
_SUB = Path(__file__).resolve().parents[1] / "Week07" / "Compression_20" / "Submission01"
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

# Tolerance for the driver comparison, in units of one quantisation step.
# Measured: a 1e-7 relative perturbation of H - the scale of a BLAS
# reduction-order difference between platforms - flips 0.018% of codes, each by
# exactly +/-1 step. A genuinely different weight moves most of the tensor by
# many steps, so these thresholds separate the two by orders of magnitude.
MAX_CODE_STEP_UNITS = 2.0     # no single weight may move more than 2 steps
MAX_CODE_FRACTION = 0.01      # and under 1% may move more than half a step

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
    has no tokenizer.

    Everything except the batches comes from the REAL build_input's field
    list. Hand-listing the fields here once silently dropped use_awq, and a test
    configured for AWQ ran without it and looked fine."""

    def build_input(self, model, eligible, config, device):
        return GPTQv2Input(model=model, eligible=eligible, device=device,
                           recipe=config.load_recipe(), recipe_path=config.recipe,
                           batches=batches(), alpha=config.alpha,
                           percdamp=config.percdamp, blocksize=config.blocksize,
                           compare_v1=config.compare_v1,
                           use_awq=config.use_awq, awq_grid=config.awq_grid,
                           awq_exclude=tuple(config.awq_exclude),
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


def compare_entries(a, b):
    """Compare two encodings of the same tensor, tolerant of rounding-boundary
    flips but nothing else. Returns (problem or None, description).

    Bit-equality is the WRONG assertion between two driver implementations, and
    this is measured, not assumed. GPTQ chooses each code with
    round(w / scale + zero); a weight sitting within an ULP of a .5 boundary
    lands on either side depending on the last bit of the Hessian. A 1e-7
    relative perturbation of H - the scale of a BLAS reduction-order difference
    between two platforms - was measured to flip 23 of 131072 codes (0.018%),
    each by exactly +/-1, max |dW| under one quantisation step. That is exactly
    what MoLab showed: 1 tensor of 55 differing, everything else identical,
    while `test_gptqv2.test_reduces_to_gptq_exactly` passed there - which is
    where bit-equality IS provable, because the same H goes into the same
    sequence of operations.

    So: metadata must match exactly, raw tensors must match exactly, and codes
    may differ only at the boundary. A genuine bug - a contaminated stream, a
    mis-propagated hidden state - changes the weight wholesale, not by one step
    in 0.02% of positions.
    """
    if a.params != b.params:
        return "params differ", f"{a.params} != {b.params}"
    if a.codec != b.codec:
        return "codec differs", f"{a.codec} != {b.codec}"

    if a.codec == "raw":
        # A cast, no rounding boundary: must be exact.
        same = torch.equal(a.tensors["w"], b.tensors["w"])
        return (None if same else "raw tensor differs"), "exact" if same else "differs"

    if all(torch.equal(a.tensors[f], b.tensors[f]) for f in a.tensors):
        return None, "bit-identical"

    # Not byte-identical. Compare the DECODED weights in units of each group's
    # own quantisation step, which is the only scale on which "the same answer"
    # means anything. Comparing stored bytes is the wrong level: GPTQ derives
    # each group's scale from the error-updated W, so a perturbed Hessian
    # perturbs the scales too, not just the codes.
    wa = affine_int.dequantize(a.tensors, a.params).to(torch.float32)
    wb = affine_int.dequantize(b.tensors, b.params).to(torch.float32)
    gs, pad = int(a.params["group_size"]), int(a.params["pad"])
    rows, groups = a.tensors["scales"].shape
    step = a.tensors["scales"].to(torch.float32).reshape(rows, groups, 1)

    def _grid(w):
        w = w.reshape(rows, -1)
        if pad:
            w = torch.nn.functional.pad(w, (0, pad))
        return w.reshape(rows, groups, gs)

    # |dW| in units of one code step. A boundary flip is ~1; a genuinely
    # different weight is many, across most of the tensor.
    units = (_grid(wa) - _grid(wb)).abs() / step.clamp(min=1e-12)
    worst = float(units.max())
    frac = float((units > 0.5).float().mean())
    desc = (f"max |dW| {worst:.2f} code steps, {100 * frac:.4f}% of weights moved "
            f"more than half a step")
    if worst > MAX_CODE_STEP_UNITS or frac > MAX_CODE_FRACTION:
        return "decoded weights differ beyond rounding boundaries", desc
    return None, desc


def test_alpha_zero_matches_gptq(base: Path, work: Path) -> None:
    """alpha=0 through the whole driver must reproduce the gptq technique's
    own output - the end-to-end version of the kernel reduction test, up to
    rounding-boundary flips. See compare_entries for why not bit-equality."""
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

    problems, boundary, exact = [], [], 0
    for k in eligible:
        why, desc = compare_entries(a.entries[k], b.entries[k])
        if why:
            problems.append(f"{k}: {why} ({desc})")
        elif desc == "bit-identical" or desc == "exact":
            exact += 1
        else:
            boundary.append(f"{k.replace('model.language_model.', '')}: {desc}")

    check(not problems,
          f"alpha=0 reproduces the gptq technique on all {len(eligible)} tensors "
          f"({exact} bit-identical, {len(boundary)} differing only at rounding "
          f"boundaries)" + (f"; PROBLEMS: {problems[:3]}" if problems else ""))
    for _b in boundary:
        print(f"         boundary-level difference, within tolerance: {_b}")


def test_compare_entries_tolerance() -> None:
    """The tolerance above only ever fires on another platform, so exercise it
    here deliberately: a 1e-7 perturbation of H must be ACCEPTED, and a real
    difference must still be REJECTED. Otherwise the loosened assertion is
    untested code that quietly accepts anything."""
    print("\nthe boundary tolerance itself:")
    from compression.techniques.gptq.gptq import HessianAccumulator, gptq_quantize
    from compression.utils.contracts import EncodedEntry

    torch.manual_seed(0)
    _in, _out, _tok = 512, 256, 64
    _mix = torch.randn(_in, _in) / _in ** 0.5
    _acc = HessianAccumulator(_in, device="cpu")
    for _ in range(8):
        _acc.add(torch.randn(_tok, _in) @ _mix + 0.1 * torch.randn(_tok, _in))
    _H = _acc.H.clone()
    _W = torch.randn(_out, _in) * 0.02

    def _entry(H, W, bits=4, gs=64):
        _t, _p = gptq_quantize(W, H, bits, gs, percdamp=0.01, blocksize=128)
        return EncodedEntry(affine_int.NAME, _t, _p, "test")

    _base = _entry(_H, _W)
    _g = torch.Generator().manual_seed(1)
    _pert = _H * (1 + 1e-7 * torch.randn(_H.shape, generator=_g))
    _pert = (_pert + _pert.t()) / 2
    _why, _desc = compare_entries(_base, _entry(_pert, _W))
    check(_why is None and _desc != "bit-identical",
          f"a 1e-7 perturbation of H is accepted as boundary-level: {_desc}")

    # A genuinely different weight must be rejected, not absorbed.
    _why, _desc = compare_entries(_base, _entry(_H, torch.randn(_out, _in) * 0.02))
    check(_why is not None, f"a different weight is rejected: {_why} ({_desc})")

    # So must a different recipe, which changes the metadata.
    _why, _desc = compare_entries(_base, _entry(_H, _W, bits=3, gs=128))
    check(_why == "params differ", f"different bits/group size is rejected: {_why}")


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
        check(True, "use_awq=True validates (AWQ is implemented in Submission02)")
    except ValueError as exc:
        check(False, f"use_awq=True should validate now: {exc}")
    try:
        replace(cfg, use_awq=True, awq_grid=1).validate()
        check(False, "awq_grid=1 should fail: the search needs alpha 0 and at least one more")
    except ValueError as exc:
        check("awq_grid" in str(exc), "awq_grid < 2 fails validation")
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

    # Week07 ships its calibration as hf://owner/repo@<commit>/path (too large
    # for the folder). The suite runs offline: stub the download with a local
    # file, and check the spec is pinned (resolve_calibration rejects anything
    # but a full commit id).
    import huggingface_hub
    default_path = _SUB / "compression" / "techniques" / "gptqv2" / "default_config.json"
    raw_source = json.loads(default_path.read_text(encoding="utf-8"))["calibration"]
    stub_file = work / "stub_calibration.jsonl"
    stub_file.write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    real_download = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = lambda *a, **k: str(stub_file)
    try:
        shipped = GPTQv2Config.from_json(default_path)
    finally:
        huggingface_hub.hf_hub_download = real_download
    check(shipped.calibration_source == (raw_source if raw_source.startswith("hf://")
                                         else shipped.calibration),
          f"shipped calibration source recorded as named: {raw_source}")
    # Submission02 ships AWQ on, and compare_v1 off: the v2-vs-v1 question was
    # settled on the real model (194/194 improved) and dropping it pays for the
    # extra AWQ kernel run.
    check(shipped.name == "gptqv2" and shipped.alpha == 0.25 and shipped.use_awq is True
          and shipped.compare_v1 is False,
          f"shipped default_config.json parses: alpha {shipped.alpha}, "
          f"use_awq {shipped.use_awq}, compare_v1 {shipped.compare_v1}")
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
        test_compare_entries_tolerance()
        test_pipeline(base, work)
        test_config(work)
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
