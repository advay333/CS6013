"""affine_int_rows: the vocabulary-pruning codec, end to end.

The codec, its mirror in decompression/, the recipe plumbing (keep_rows paths
resolved relative to the recipe), validation (kept rows against the base, the
dropped rows exactly the fill, faults caught), and the whole tiny pipeline
through the graders' size measurement and a real decompress.py subprocess.

    python tests/test_affine_int_rows.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

_SUB = Path(__file__).resolve().parents[1] / "Week08" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from compression.codecs import ENCODERS, affine_int, affine_int_rows  # noqa: E402
from compression.pipeline_helpers.validation import ValidationError  # noqa: E402
from compression.techniques.common import recipe as recipe_mod  # noqa: E402
from compression.utils.contracts import EncodedEntry  # noqa: E402
from decompression.codecs import DECODERS  # noqa: E402

import test_validation as TV  # noqa: E402
from test_pipeline_tiny import TinyPipeline, load_grader, make_config  # noqa: E402
from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint  # noqa: E402

FAIL = 0
DEC = DECODERS["affine_int_rows"]


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def raises(fn) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


def test_codec() -> None:
    print("codec round trip:")
    g = torch.Generator().manual_seed(0)
    w = torch.randn(100, 64, generator=g) * 0.05
    ids = sorted(torch.randperm(100, generator=g)[:40].tolist())
    t, p = affine_int_rows.encode_rtn_rows(w, 3, 16, ids, "mean_dropped")
    out = DEC.decode(t, p)
    ref_t, ref_p = affine_int.encode_rtn(w[torch.tensor(ids)], 3, 16)
    kept_ref = DECODERS["affine_int"].decode(ref_t, ref_p)
    keep = torch.zeros(100, dtype=torch.bool)
    keep[ids] = True
    check(list(out.shape) == [100, 64] and p["shape"] == [100, 64], "decodes to the FULL shape")
    check(torch.equal(out[keep], kept_ref), "kept rows bit-identical to affine_int on those rows")
    want_fill = w[~keep].mean(0).to(torch.float16).float()
    check(torch.equal(out[~keep], want_fill.expand(60, -1)),
          "every dropped row is the fp16 mean of the dropped base rows")
    check(t["row_ids"].dtype == torch.int32 and t["fill"].dtype == torch.float16,
          "row_ids int32, fill fp16")
    tz, pz = affine_int_rows.encode_rtn_rows(w, 3, 16, ids, "zero")
    check(not DEC.decode(tz, pz)[~keep].any(), "zero fill decodes to zeros")
    check(ENCODERS["affine_int_rows"].FIELDS == DEC.FIELDS
          and ENCODERS["affine_int_rows"].REQUIRED_PARAMS == DEC.REQUIRED_PARAMS
          and ENCODERS["affine_int_rows"].ALLOWED_DTYPES == DEC.ALLOWED_DTYPES,
          "encoder and decoder registries mirror each other")

    print("\nrejections:")
    check(raises(lambda: affine_int_rows.checked_ids([5, 3], 100)), "unsorted ids")
    check(raises(lambda: affine_int_rows.checked_ids([3, 3, 7], 100)), "duplicate ids")
    check(raises(lambda: affine_int_rows.checked_ids([3, 100], 100)), "id out of range")
    check(raises(lambda: affine_int_rows.checked_ids([], 100)), "no kept rows")
    check(raises(lambda: affine_int_rows.checked_ids(range(100), 100)), "every row kept")
    check(raises(lambda: affine_int_rows.encode_rtn_rows(w, 3, 16, ids, "median")), "unknown fill")
    for label, mut in (
            ("decoder: reversed ids", lambda d: d.__setitem__("row_ids", d["row_ids"].flip(0))),
            ("decoder: wrong fill length", lambda d: d.__setitem__("fill", d["fill"][:10])),
            ("decoder: non-finite fill", lambda d: d.__setitem__("fill", d["fill"] * float("nan"))),
            ("decoder: int64 row ids", lambda d: d.__setitem__("row_ids", d["row_ids"].long()))):
        bad = dict(t)
        mut(bad)
        check(raises(lambda b=bad: DEC.decode(b, p)), label)


def test_recipe(work: Path) -> None:
    print("\nrecipe plumbing:")
    keep = work / "vocab" / "keep.json"
    keep.parent.mkdir()
    keep.write_text(json.dumps({"ids": [0, 1, 2]}), encoding="utf-8")
    r = {"keep_below": 256, "default": {"kind": "int", "bits": 3, "group_size": 16},
         "rules": [{"match": "*embed_tokens.weight",
                    "scheme": {"kind": "int", "bits": 3, "group_size": 16,
                               "keep_rows": "vocab/keep.json"}}]}
    path = work / "recipe.json"
    path.write_text(json.dumps(r), encoding="utf-8")
    loaded = recipe_mod.load_recipe(path)
    got = loaded["rules"][0]["scheme"]["keep_rows"]
    check(Path(got).is_absolute() and Path(got).read_text() == keep.read_text(),
          "keep_rows resolved relative to the recipe file")
    s = recipe_mod.assign("model.language_model.embed_tokens.weight", (512, 64), loaded)
    check(s.keep_rows == got and s.fill == "mean_dropped" and s.label() == "int3_g16_rows",
          f"embed gets the rows scheme, default fill ({s.label()})")
    d = recipe_mod.assign("model.language_model.layers.0.mlp.down_proj.weight", (64, 128), loaded)
    check(d.keep_rows is None and d.label() == "int3_g16", "other tensors unaffected")


def test_validation() -> None:
    print("\nvalidation:")
    kw = TV.scenario()
    base = kw["reference"].get(TV.EMBED).float()
    t, p = affine_int_rows.encode_rtn_rows(base, 8, 32, list(range(0, 128, 2)))
    TV.replace_entry(kw, TV.EMBED, EncodedEntry("affine_int_rows", t, p, "test"))
    try:
        rep = TV.run(kw)
        worst = {n: r for n, _, r in rep["worst_rel_error"]}
        check(worst[TV.EMBED] < 0.05, f"kept rows compared to the base: rel error "
              f"{worst[TV.EMBED]:.4f} (the dropped rows are not counted)")
    except ValidationError as exc:
        check(False, f"a correct pruned embedding should validate: {exc}")

    kw = TV.scenario()
    t2 = dict(t)
    t2["qweight"] = t["qweight"].flip(0)               # scrambled codes for the kept rows
    TV.replace_entry(kw, TV.EMBED, EncodedEntry("affine_int_rows", t2, p, "test"))
    try:
        TV.run(kw)
        check(False, "scrambled kept-row codes should fail validation")
    except ValidationError as exc:
        check("error ceiling" in str(exc), "scrambled kept-row codes: caught by the error ceiling")

    kw = TV.scenario()
    t3 = dict(t)
    t3["row_ids"] = (t["row_ids"] + 1).to(torch.int32)  # every kept row shifted by one
    TV.replace_entry(kw, TV.EMBED, EncodedEntry("affine_int_rows", t3, p, "test"))
    try:
        TV.run(kw)
        check(False, "misaligned row ids should fail validation")
    except ValidationError as exc:
        check("error ceiling" in str(exc), "misaligned row ids: caught by the error ceiling")


def test_pipeline(work: Path) -> None:
    print("\ntiny pipeline with a pruned embedding, graders' size script, decompress.py:")
    base = build_tiny_checkpoint(work / "base")
    keep_ids = sorted(set(range(0, 512, 3)) | {1, 500, 501, 502, 503})
    (work / "keep.json").write_text(json.dumps({"ids": keep_ids}), encoding="utf-8")
    rec = json.loads(json.dumps(TINY_RECIPE))
    for rule in rec["rules"]:
        if rule["match"] == "*embed_tokens.weight":
            rule["scheme"]["keep_rows"] = "keep.json"
    plain = make_config(work, base, "plain")
    meta_plain = TinyPipeline(plain).flow()
    recipe = work / "recipe_rows.json"
    recipe.write_text(json.dumps(rec), encoding="utf-8")
    cfg_json = work / "rtn_rows.json"
    cfg_json.write_text(json.dumps({"name": "rtn", "recipe": str(recipe)}), encoding="utf-8")
    cfg = replace(make_config(work, base, "pruned"), technique_config_path=str(cfg_json))
    on_disk = TinyPipeline(cfg).flow()
    out = Path(cfg.output_path)
    meta = json.loads((out / "compression_config.json").read_text(encoding="utf-8"))
    emb = meta["entries"]["model.language_model.embed_tokens.weight"]
    check(emb["codec"] == "affine_int_rows", f"embedding stored with {emb['codec']}")
    check(on_disk["text_bytes"] < meta_plain["text_bytes"],
          f"smaller than unpruned: {on_disk['text_bytes']:,} < {meta_plain['text_bytes']:,} bytes")
    theirs = load_grader("measure_checkpoint_bits").measure_bits(out)
    check(theirs["text_bytes"] == on_disk["text_bytes"], "graders' size script agrees")
    import importlib.util
    spec = importlib.util.spec_from_file_location("predict_budget", _SUB.parents[2] / "tools" /
                                                  "predict_budget.py")
    pb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb)
    mod = pb._import_from(_SUB)
    with safe_open(str(base / "model.safetensors"), "pt") as h:
        shapes = {k: tuple(h.get_slice(k).get_shape()) for k in h.keys()
                  if k != "lm_head.weight"}
    priced = pb.price(mod["load_recipe"](recipe), shapes, mod)["text_bytes"]
    check(priced == on_disk["text_bytes"], f"predict_budget prices the pruned recipe exactly: "
          f"{priced:,} == {on_disk['text_bytes']:,}")

    restored = work / "restored"
    proc = subprocess.run([sys.executable, str(_SUB / "decompress.py"), "--model_name",
                           "Qwen-3.5-4B", "--checkpoint_path", str(out), "--output_path",
                           str(restored)], capture_output=True, text=True)
    check(proc.returncode == 0, "decompress.py exits 0" + ("" if proc.returncode == 0
                                                          else f": {proc.stderr[-400:]}"))
    if proc.returncode:
        return
    tensors = {}
    for f in restored.glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            tensors.update({k: h.get_tensor(k) for k in h.keys()})
    e = tensors["model.language_model.embed_tokens.weight"]
    with safe_open(str(base / "model.safetensors"), "pt") as h:
        b = h.get_tensor("model.language_model.embed_tokens.weight").float()
    keep = torch.zeros(512, dtype=torch.bool)
    keep[keep_ids] = True
    fill = b[~keep].mean(0).to(torch.float16).to(torch.bfloat16)
    check(list(e.shape) == [512, 64] and e.dtype == torch.bfloat16, "restored full shape, bf16")
    check(torch.equal(e[~keep], fill.expand(int((~keep).sum()), -1)),
          "restored dropped rows are the fill")
    rel = (e[keep].float() - b[keep]).norm() / b[keep].norm()
    check(rel < 0.05, f"restored kept rows match the base (rel {rel:.4f} at int8)")
    check("lm_head.weight" not in tensors, "lm_head still tied (not materialised)")


if __name__ == "__main__":
    test_codec()
    with tempfile.TemporaryDirectory() as d:
        test_recipe(Path(d))
    test_validation()
    with tempfile.TemporaryDirectory() as d:
        test_pipeline(Path(d))
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
