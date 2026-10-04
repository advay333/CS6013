#!/usr/bin/env python3
"""Analytic size prediction: what a recipe will weigh, before any GPU run.

Never start a GPU run without knowing what the artifact will weigh. This
applies a recipe to the base model's tensor SHAPES and reports the exact ratio
the run will produce - in seconds, on CPU, with no weights read.

    python tools/predict_budget.py --recipe <path.json>
    python tools/predict_budget.py --recipe a.json --recipe b.json    # compare
    python tools/predict_budget.py --recipe <path.json> --source hub

Two things this gets right that a naive prediction does not (see CLAUDE_CONTEXT
section 3):

  * The denominator is the graders' FIXED 8.0585 GiB, not the model's own text
    size. Measuring against our own baseline underprices every recipe by ~2.8%
    relative, because their constant includes the 241 MiB `mtp.*` head.
  * `mtp.*` is excluded from the NUMERATOR: the multimodal class never loads it,
    so we never ship it. Vision tensors are shipped but excluded from the ratio.

Byte accounting mirrors `compression/codecs/` exactly - packed codes, fp16
group scales, packed zero points, and the dtype rule for kept tensors - so the
prediction matches what the pipeline actually stores. Verified against the
submitted Week05 40% artifact, which the graders measured at 0.368006.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import prod
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODE = _ROOT / "Week05" / "Compression_40" / "Submission01"
DEFAULT_MANIFEST = _ROOT / "tests" / "fixtures" / "qwen35_4b_tensors.json"
DEFAULT_RECIPE = (DEFAULT_CODE / "compression" / "techniques" / "gptq"
                  / "recipes" / "w4g64_mixed.json")
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

_GIB = 1024 ** 3

# Not loaded by Qwen3_5ForConditionalGeneration, so never shipped, so never
# counted in the numerator. It IS inside the graders' fixed denominator.
UNSHIPPED_PREFIXES = ("mtp.",)


def _import_from(code_dir: Path):
    """Load the recipe/codec/size modules from a submission folder, so the
    prediction always uses the same code the pipeline will run."""
    if not (code_dir / "compression").is_dir():
        raise SystemExit(f"--code {code_dir} has no compression/ package")
    sys.path.insert(0, str(code_dir))
    from compression.codecs.packing import packed_numel
    from compression.techniques.common.recipe import KEEP, assign, load_recipe
    from compression.utils.dtype_rule import raw_dtype_for
    from compression.utils.size_check import ORIGINAL_TEXT_GIB, is_visual_param
    return {"packed_numel": packed_numel, "KEEP": KEEP, "assign": assign, "load_recipe": load_recipe,
            "raw_dtype_for": raw_dtype_for, "is_visual_param": is_visual_param,
            "denominator_gib": ORIGINAL_TEXT_GIB}


# ----------------------------------------------------------------- shapes
def shapes_from_manifest(path: Path) -> dict[str, tuple]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))["tensors"]
    return {n: tuple(info["shape"]) for n, info in data.items()}


def shapes_from_hub(model: str) -> dict[str, tuple]:
    """Safetensors headers only - HTTP range requests, no weights downloaded."""
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(model)
    if hasattr(meta, "files_metadata_items"):
        return {n: tuple(i.shape) for n, i in meta.files_metadata_items()}
    shapes: dict[str, tuple] = {}
    for f in meta.files_metadata.values():
        for n, info in f.tensors.items():
            shapes[n] = tuple(info.shape)
    return shapes


# ----------------------------------------------------------------- pricing
RANS_STEPS = 4096        # compression/codecs/rans.py DEFAULT_STEPS (Submission02)


def code_bytes(n: int, bits: int, packed_numel, entropy: dict | None = None) -> int:
    """Bytes for n integer codes: bit-packed, or - when `entropy` gives a
    bits-per-code figure for this width - rANS-coded (Track 1): that many bits
    per code, plus one 32-bit final state per lane (ceil(n / 4096) lanes) and
    the int32 frequency table. The entropy figure is an ESTIMATE measured on
    earlier artifacts (tools/code_entropy.py); the pipeline's size check on
    the real artifact stays the gate."""
    if entropy and bits in entropy:
        return (-(-int(n * entropy[bits]) // 8) + 4 * -(-n // RANS_STEPS) + 4 * (1 << bits))
    return packed_numel(n, bits)


def quantized_bytes(shape, bits: int, group_size: int, packed_numel,
                    entropy: dict | None = None) -> int:
    """Exactly what `affine_int` stores: packed codes + fp16 scales + packed
    zeros, with the same effective group size and padding the codec applies.
    With `entropy`, the codes are priced rANS-coded (see code_bytes)."""
    cols = shape[-1]
    rows = prod(shape) // cols
    gs = min(group_size, cols)                 # affine_int.effective_group_size
    padded = cols + (-cols % gs)
    n_groups = padded // gs
    return (code_bytes(rows * padded, bits, packed_numel, entropy)  # qweight / rANS stream
            + rows * n_groups * 2                      # scales, fp16
            + packed_numel(rows * n_groups, bits))     # zeros, packed uint8


TERNARY = "ternary"
EMBED_SUFFIX = "embed_tokens.weight"
FFN_OUT = ("mlp.gate_proj.weight", "mlp.up_proj.weight")   # rows = intermediate
FFN_IN = ("mlp.down_proj.weight",)                         # cols = intermediate


def ternary_bytes(shape, group_size: int) -> int:
    """Week07 candidate format, priced before it exists: codes {-1, 0, +1} packed
    5 per byte (packing.pack_trits, exactly 1.6 b/w) + one fp16 scale per group,
    symmetric so no zero point."""
    cols = shape[-1]
    rows = prod(shape) // cols
    gs = min(group_size, cols)
    padded = cols + (-cols % gs)
    return -(-rows * padded // 5) + rows * (padded // gs) * 2


def transform_shapes(shapes: dict[str, tuple], vocab_keep: int | None,
                     ffn_keep: float | None) -> tuple[dict[str, tuple], int]:
    """Week07 structural candidates, applied to shapes before pricing.

    vocab_keep: embedding rows stored (the rest restored as a fill vector at
                decompression). Charged an int32 index per kept row - an upper
                bound on whatever index format the codec ends up using.
    ffn_keep:   fraction of the 9216 MLP intermediate channels kept, rounded to
                a multiple of 128 so down_proj's groups stay whole.
    Returns (new shapes, extra bytes not attached to any tensor's scheme)."""
    out = dict(shapes)
    extra = 0
    for name, shape in shapes.items():
        if vocab_keep is not None and name.endswith(EMBED_SUFFIX):
            out[name] = (vocab_keep,) + tuple(shape[1:])
            extra += 4 * vocab_keep
        elif ffn_keep is not None and name.endswith(FFN_OUT):
            out[name] = (max(128, round(shape[0] * ffn_keep / 128) * 128),) + tuple(shape[1:])
        elif ffn_keep is not None and name.endswith(FFN_IN):
            out[name] = tuple(shape[:-1]) + (max(128, round(shape[-1] * ffn_keep / 128) * 128),)
    return out, extra


def awq_eligible(name: str, shape) -> bool:
    """Tensors that CAN receive an AWQ pre-scale: quantised Linear weights
    inside decoder layers - the gptqv2 technique's targets. The embedding is
    encoded by the default path and never gets one."""
    return ".layers." in name and name.endswith(".weight") and len(shape) == 2


def price(recipe: dict, shapes: dict[str, tuple], mod, awq: bool = False,
          extra_bytes: int = 0, entropy: dict | None = None) -> dict:
    """Apply the recipe to every shape. Returns totals and a per-label split.

    With `awq`, every AWQ-eligible quantised tensor is also charged its float16
    pre-scale (2 bytes per input channel). That is an UPPER BOUND: the referee
    stores a pre-scale only for tensors where the scaled candidate wins, and
    plain affine_int for the rest.

    With `entropy` ({bits: bits per code}), integer codes of those widths are
    priced rANS-coded (Track 1, Submission02's codec) instead of bit-packed.
    """
    import torch

    assign, KEEP = mod["assign"], mod["KEEP"]
    is_visual = mod["is_visual_param"]
    raw_dtype_for = mod["raw_dtype_for"]
    packed_numel = mod["packed_numel"]

    text = vision = 0
    skipped: list[str] = []
    by_label: dict[str, dict] = {}
    rows: list[tuple[int, str, str]] = []

    for name, shape in shapes.items():
        if name.startswith(UNSHIPPED_PREFIXES):
            skipped.append(name)
            continue
        if is_visual(name):
            vision += prod(shape) * 2          # shipped raw bf16, not counted
            continue

        scheme = assign(name, shape, recipe)
        if scheme.kind == KEEP:
            esize = 4 if raw_dtype_for(name) == torch.float32 else 2
            nbytes = prod(shape) * esize
            label = "keep"
        elif getattr(scheme, "keep_rows", None):
            # affine_int_rows: the kept rows as affine_int, int32 row ids, one
            # fp16 fill vector - exactly what the codec stores.
            k = len(json.loads(Path(scheme.keep_rows).read_text(encoding="utf-8"))["ids"])
            nbytes = (quantized_bytes((k,) + tuple(shape[1:]), scheme.bits, scheme.group_size,
                                      packed_numel, entropy) + 4 * k + 2 * shape[-1])
            label = scheme.label()
        elif scheme.kind == TERNARY:
            nbytes = ternary_bytes(shape, scheme.group_size)
            label = f"tern_g{scheme.group_size}"
        else:
            nbytes = quantized_bytes(shape, scheme.bits, scheme.group_size, packed_numel,
                                     entropy)
            label = scheme.label()
            if awq and awq_eligible(name, shape):
                nbytes += shape[-1] * 2            # float16 pre_scale per input channel
                label += "+awq"

        text += nbytes
        d = by_label.setdefault(label, {"n": 0, "bytes": 0, "params": 0})
        d["n"] += 1
        d["bytes"] += nbytes
        d["params"] += prod(shape)
        rows.append((nbytes, name, label))

    if extra_bytes:
        text += extra_bytes
        by_label["index"] = {"n": 1, "bytes": extra_bytes, "params": 0}
    params = sum(d["params"] for d in by_label.values())
    return {
        "text_bytes": text, "vision_bytes": vision, "text_params": params,
        "size_frac": text / _GIB / mod["denominator_gib"],
        "bits_per_param": 8 * text / params if params else 0.0,
        "by_label": by_label, "rows": rows, "skipped": skipped,
    }


# ----------------------------------------------------------------- reporting
def report(recipe: dict, recipe_path: str, res: dict, mod, target: float | None,
           margin: float, top: int) -> bool:
    frac = res["size_frac"]
    print(f"\nrecipe : {recipe.get('name', Path(recipe_path).stem)}   ({recipe_path})")
    print(f"text   : {res['text_params']:,} params in {res['text_bytes'] / _GIB:.4f} GiB"
          f"   vision {res['vision_bytes'] / _GIB:.4f} GiB (shipped, not counted)")
    if res["skipped"]:
        print(f"skipped: {len(res['skipped'])} unshipped tensors "
              f"({', '.join(sorted(UNSHIPPED_PREFIXES))})")
    print(f"SIZE   : {100 * frac:.3f}% of the graders' {mod['denominator_gib']} GiB "
          f"baseline   |   {res['bits_per_param']:.3f} bits/param")

    print(f"\n  {'label':<12}{'tensors':>8}{'params':>16}{'MiB':>10}{'% size':>8}{'b/p':>7}")
    for label, d in sorted(res["by_label"].items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"  {label:<12}{d['n']:>8}{d['params']:>16,}"
              f"{d['bytes'] / 1024 ** 2:>10.1f}{100 * d['bytes'] / res['text_bytes']:>8.1f}"
              f"{(8 * d['bytes'] / d['params'] if d['params'] else 0):>7.2f}")

    if top:
        print(f"\n  largest {top} tensors:")
        for nbytes, name, label in sorted(res["rows"], reverse=True)[:top]:
            print(f"   {nbytes / 1024 ** 2:>9.1f} MiB  {label:<12} {name}")

    if target is None:
        return True
    limit = target - margin
    ok = 100 * frac <= limit
    verdict = "PREDICTED PASS" if ok else "PREDICTED FAIL"
    print(f"\n  {verdict}: {100 * frac:.3f}% vs target {target}% minus {margin} "
          f"margin = {limit:.3f}%   (headroom {limit - 100 * frac:+.3f} points)")
    return ok


def parse_entropy(spec: str | None) -> dict | None:
    """'3=2.61,4=3.65' -> {3: 2.61, 4: 3.65}."""
    if not spec:
        return None
    out = {}
    for part in spec.split(","):
        b, v = part.split("=")
        out[int(b)] = float(v)
        if not 0 < out[int(b)] <= int(b):
            raise SystemExit(f"--entropy {part}: bits/code must be in (0, {b}]")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Predict a recipe's artifact size against the graders' rule.")
    ap.add_argument("--recipe", action="append", default=None,
                    help="recipe JSON; repeat to compare several")
    ap.add_argument("--code", default=str(DEFAULT_CODE),
                    help="submission folder whose compression/ code to use")
    ap.add_argument("--source", choices=("manifest", "hub"), default="manifest",
                    help="where tensor shapes come from (default: the vendored "
                         "manifest, which needs no network)")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--model", default=DEFAULT_MODEL, help="used with --source hub")
    ap.add_argument("--target_pct", type=float, default=None,
                    help="default: the recipe's own target_pct")
    ap.add_argument("--margin_pct", type=float, default=0.25,
                    help="matches CompressConfig.size_margin_pct")
    ap.add_argument("--top", type=int, default=6, help="largest tensors to list; 0 for none")
    ap.add_argument("--vocab_keep", default=None,
                    help="embedding rows kept: an integer, or a data/vocab/keep_ids_*.json file")
    ap.add_argument("--ffn_keep", type=float, default=None,
                    help="fraction of MLP intermediate channels kept (structured pruning)")
    ap.add_argument("--awq", action="store_true",
                    help="also charge each decoder-layer quantised tensor its float16 AWQ "
                         "pre-scale (upper bound: only tensors where AWQ wins store one)")
    ap.add_argument("--entropy", default=None,
                    help="Track 1: price integer codes rANS-coded at these bits/code, e.g. "
                         "3=2.61,4=3.65 (estimates from tools/code_entropy.py)")
    a = ap.parse_args()
    entropy = parse_entropy(a.entropy)

    recipes = a.recipe or [str(DEFAULT_RECIPE)]
    mod = _import_from(Path(a.code).resolve())

    if a.source == "hub":
        shapes = shapes_from_hub(a.model)
        origin = f"hub headers: {a.model}"
    else:
        shapes = shapes_from_manifest(Path(a.manifest))
        origin = f"manifest: {Path(a.manifest).name}"

    vocab_keep = None
    if a.vocab_keep is not None:
        vocab_keep = (int(a.vocab_keep) if a.vocab_keep.isdigit() else
                      json.loads(Path(a.vocab_keep).read_text(encoding="utf-8"))["kept"])
    shapes, extra = transform_shapes(shapes, vocab_keep, a.ffn_keep)
    if vocab_keep is not None or a.ffn_keep is not None:
        origin += f"  [vocab_keep={vocab_keep}, ffn_keep={a.ffn_keep}]"
    print(f"code    : {a.code}")
    if entropy:
        print(f"entropy : codes priced rANS-coded at {entropy} bits/code (ESTIMATES)")
    print(f"shapes  : {len(shapes)} tensors from {origin}")
    print(f"note    : the published checkpoint ties lm_head away, so there is no "
          f"duplicate\n          name to dedup; every listed tensor is counted once.")

    results = []
    all_ok = True
    for path in recipes:
        recipe = mod["load_recipe"](path)      # resolves keep_rows paths like the pipeline
        res = price(recipe, shapes, mod, awq=a.awq, extra_bytes=extra, entropy=entropy)
        target = a.target_pct if a.target_pct is not None else recipe.get("target_pct")
        ok = report(recipe, path, res, mod, target, a.margin_pct, a.top)
        all_ok &= ok
        results.append((recipe.get("name", Path(path).stem), res["size_frac"],
                        res["bits_per_param"]))

    if len(results) > 1:
        print(f"\n{'=' * 64}\n  {'recipe':<40}{'size':>10}{'b/p':>10}")
        for name, frac, bp in results:
            print(f"  {name:<40}{100 * frac:>9.3f}%{bp:>10.3f}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
