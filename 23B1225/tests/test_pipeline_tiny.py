"""End-to-end pipeline run on a tiny random Qwen3.5 checkpoint, on CPU.

Exercises the real flow - real transformers load, fp32 restore, vision guard,
tie dedup, RTN technique, validation, size check, save, post-save checks -
with only the tokenizer copy stubbed, since the tiny checkpoint has none.
Then runs the graders' measurement and vision-zeroing scripts on the output.

    python tests/test_pipeline_tiny.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

# The submission under test. Week05 and Week06/Submission01 are frozen and
# already submitted; the suite follows the tree being developed. Compression_40 is the target that still
# carries w4g64_mixed, which test_rtn_equivalence pins against.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FIX = Path(__file__).resolve().parent / "fixtures"

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from compression import pipeline as pipeline_mod  # noqa: E402
from compression.pipeline import Pipeline  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from compression.techniques.rtn.apply import RTNTechnique  # noqa: E402
from compression.techniques.rtn.config import RTNConfig  # noqa: E402
from compression.utils.config import CompressConfig  # noqa: E402
from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def load_grader(name: str):
    spec = importlib.util.spec_from_file_location(name, FIX / "grader" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TinyPipeline(Pipeline):
    """The real pipeline, asset copy included. Kept as a name other tests import;
    the tiny base checkpoint ships stand-in asset files like the real repo."""


@dataclass(frozen=True)
class FailingConfig(RTNConfig):
    def validate(self) -> None:
        pass


class FailingTechnique(RTNTechnique):
    name = "failing"
    config_cls = FailingConfig

    def apply(self, inp):
        # Simulate GPTQ dying halfway after mutating weights in place.
        for p in inp.model.parameters():
            p.data.zero_()
        raise RuntimeError("simulated technique failure")


def make_config(work: Path, base: Path, out_name: str, **kw) -> CompressConfig:
    recipe = work / "recipe.json"
    recipe.write_text(json.dumps(TINY_RECIPE), encoding="utf-8")
    rtn_cfg = work / "rtn.json"
    rtn_cfg.write_text(json.dumps({"name": "rtn", "recipe": str(recipe)}), encoding="utf-8")
    fail_cfg = work / "failing.json"
    fail_cfg.write_text(json.dumps({"name": "failing", "recipe": str(recipe)}), encoding="utf-8")
    cfg = CompressConfig(
        model_name="tiny", checkpoint_path=str(base), output_path=str(work / out_name),
        technique="rtn", technique_config_path=str(rtn_cfg), device="cpu",
        target_pct=40.0, fallback_config_path=str(rtn_cfg))
    if kw.get("technique") == "failing":
        kw.setdefault("technique_config_path", str(fail_cfg))
    return replace(cfg, **kw)


def test_end_to_end(work: Path, base: Path) -> None:
    print("tiny Qwen3.5 through the full flow:")
    cfg = make_config(work, base, "out")
    on_disk = TinyPipeline(cfg).flow()
    out = Path(cfg.output_path)
    meta = json.loads((out / "compression_config.json").read_text(encoding="utf-8"))

    check(meta["format"] == "cs6013-q-v3", "format v3")
    check(meta["model_class"] == "Qwen3_5ForConditionalGeneration", "multimodal class recorded")
    check(meta["aliases"] == {"lm_head.weight": "model.language_model.embed_tokens.weight"},
          "tied lm_head stored once, recorded as alias")
    check(not meta["fallback_used"] and meta["technique"]["name"] == "rtn", "rtn, no fallback")

    shipped = {p.name for p in out.iterdir()}
    want = {"config.json", "model.safetensors", "compression_config.json", "tokenizer.json",
            "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
            "preprocessor_config.json", "video_preprocessor_config.json"}
    check(want <= shipped, f"base assets copied verbatim, processor configs included {sorted(want - shipped)}")
    check(not shipped & {"README.md", "LICENSE"}, "no model card or license in the artifact")
    check((out / "preprocessor_config.json").read_bytes() == (base / "preprocessor_config.json").read_bytes(),
          "asset bytes identical to the base model's")

    with safe_open(str(out / "model.safetensors"), "pt") as h:
        dtypes = {k: h.get_slice(k).get_dtype() for k in h.keys()}
    f32 = sorted(k for k, v in dtypes.items() if v == "F32")
    check(f32 and all(k.endswith("linear_attn.A_log::w") for k in f32),
          f"only A_log stored fp32 ({len(f32)} tensors)")
    norms = [v for k, v in dtypes.items() if k.endswith("linear_attn.norm.weight::w")]
    check(norms and all(v == "BF16" for v in norms), "linear_attn.norm fp32 in base, stored bf16")
    vis = [v for k, v in dtypes.items() if "visual." in k]
    check(vis and all(v == "BF16" for v in vis), f"vision stored bf16 ({len(vis)} tensors)")
    ints = [n for n, e in meta["entries"].items() if e["codec"] == "affine_int"]
    check(len(ints) > 0, f"{len(ints)} tensors quantised through affine_int")

    theirs = load_grader("measure_checkpoint_bits").measure_bits(out)
    check(theirs["text_bytes"] == on_disk["text_bytes"],
          f"graders' script agrees on text bytes: {on_disk['text_bytes']:,}")

    zero = load_grader("ensure_visual_zero")
    n_files, n_zeroed = zero.ensure_visual_zero(out, out)
    with safe_open(str(out / "model.safetensors"), "pt") as h:
        still = [k for k in h.keys() if "visual" in k and h.get_tensor(k).abs().sum() != 0]
        intact = all(h.get_slice(k).get_dtype() == v for k, v in dtypes.items())
    check(n_zeroed == len(vis) and not still and intact,
          f"graders' zeroing hits exactly the {len(vis)} vision tensors, dtypes intact")


def test_fallback(work: Path, base: Path) -> None:
    print("\nfailure policy:")
    TECHNIQUES["failing"] = FailingTechnique
    try:
        cfg = make_config(work, base, "out_fail", technique="failing")
        try:
            TinyPipeline(cfg).flow()
            check(False, "technique failure without allow_fallback should raise")
        except RuntimeError as exc:
            check("simulated technique failure" in str(exc), "failure raises when fallback is off")
        check(not (work / "out_fail" / "model.safetensors").exists(), "nothing was saved")

        cfg = make_config(work, base, "out_fb", technique="failing", allow_fallback=True)
        TinyPipeline(cfg).flow()
        meta = json.loads((work / "out_fb" / "compression_config.json").read_text(encoding="utf-8"))
        produced = {e["produced_by"] for n, e in meta["entries"].items() if "visual" not in n}
        check(meta["fallback_used"] and meta["technique"]["name"] == "rtn" and produced == {"rtn"},
              "fallback recorded in metadata and on every entry")
        # Validation compares against the base files, so a fallback that had run
        # on the zeroed (mutated) model would have failed the error ceilings.
        check(meta["validation"]["compared_to_reference"] > 0,
              "fallback ran on a fresh load and passed validation")
    finally:
        TECHNIQUES.pop("failing", None)


def test_size_abort(work: Path, base: Path) -> None:
    print("\nsize check aborts before saving:")
    cfg = make_config(work, base, "out_big", target_pct=0.0001, size_margin_pct=0.0)
    try:
        TinyPipeline(cfg).flow()
        check(False, "should have aborted")
    except RuntimeError as exc:
        check("Aborting before save" in str(exc), "over-target raises")
    check(not (work / "out_big").exists(), "output directory never created")


if __name__ == "__main__":
    print(f"(pipeline module: {pipeline_mod.__file__})")
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        base = build_tiny_checkpoint(work / "base")
        test_end_to_end(work, base)
        test_fallback(work, base)
        test_size_abort(work, base)
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
