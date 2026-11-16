"""Post-technique validation: the pipeline trusts nothing a technique returns.

Every other check proves the artifact is small, well-typed and complete. Only
decoding proves the bytes mean the right weights, so the decode checks use the
REAL decoders from `decompression/codecs` - the exact code the graders run.
(compression -> decompression imports are allowed; only the reverse is banned.)

All problems are collected and raised together, so one run shows everything
that is wrong rather than the first thing.
"""

from __future__ import annotations

import torch

from ..codecs import ENCODERS
from ..utils.dtype_rule import raw_dtype_for
from ..utils.size_check import is_visual_param
from . import vision as vision_helper


class ValidationError(RuntimeError):
    pass


def _label(entry) -> str:
    if entry.codec == "raw":
        return "raw"
    if entry.codec == "ternary":
        return "tern"
    if entry.codec == "rot_ecsq":
        return "ecsq"
    return f"int{entry.params.get('bits')}"


def validate(*, encoded, eligible, aliases: dict[str, str], vision_names,
             state_dict_after, vision_snapshot: dict[str, str],
             entries: dict, tensors: dict[str, torch.Tensor],
             reference, error_ceilings: dict) -> dict:
    """Run every check. `entries` is the assembled name -> EncodedEntry map,
    technique entries plus the pipeline's vision entries. Returns a report."""
    from decompression.codecs import DECODERS

    problems: list[str] = []
    eligible = set(eligible)
    vision_names = set(vision_names)

    # 1. coverage
    got = set(encoded.entries)
    if got - eligible:
        problems.append(f"coverage: entries for non-eligible names {sorted(got - eligible)[:5]}")
    if eligible - got:
        problems.append(f"coverage: eligible names with no entry {sorted(eligible - got)[:5]}")
    for alias, src in aliases.items():
        if src not in entries:
            problems.append(f"coverage: alias {alias} -> {src}, which has no entry")
    if set(entries) != got | vision_names:
        problems.append("coverage: assembled entries != technique entries + vision entries")

    # 2. vision
    changed = vision_helper.verify(state_dict_after, vision_snapshot)
    if changed:
        problems.append(f"vision: {len(changed)} tensors changed during the technique, "
                        f"e.g. {changed[:3]}")
    if got & vision_names:
        problems.append(f"vision: technique returned vision names {sorted(got & vision_names)[:3]}")
    for n in vision_names:
        e = entries.get(n)
        if e is None or e.codec != "raw" or e.tensors["w"].dtype != torch.bfloat16:
            problems.append(f"vision: {n} must be stored raw bf16")
    all_names = set(entries) | set(aliases)
    for key in list(tensors) + sorted(all_names):
        name = key.split("::", 1)[0]
        ours = vision_helper.is_vision(name)
        if ours != is_visual_param(key):
            problems.append(f"vision: classifiers disagree on {key} (ours={ours})")
        if not ours and "visual" in key.lower():
            problems.append(f"vision: language key {key} contains 'visual' and would be "
                            f"zeroed by the graders")

    # 3. dtypes, 4. codec registration
    for name, e in entries.items():
        enc, dec = ENCODERS.get(e.codec), DECODERS.get(e.codec)
        if enc is None or dec is None:
            problems.append(f"codec: {name} uses '{e.codec}', missing from "
                            f"{'ENCODERS' if enc is None else 'DECODERS'}")
            continue
        missing = [p for p in dec.REQUIRED_PARAMS if p not in e.params]
        if missing or set(e.tensors) != set(dec.FIELDS):
            problems.append(f"codec: {name} params missing {missing}, fields "
                            f"{sorted(e.tensors)} != {list(dec.FIELDS)}")
            continue
        for f, t in e.tensors.items():
            if t.dtype not in dec.ALLOWED_DTYPES[f]:
                problems.append(f"dtype: {name}::{f} is {t.dtype}")
            if tensors.get(f"{name}::{f}") is not t:
                problems.append(f"assembly: {name}::{f} is not the entry's tensor")
        if e.codec == "raw" and name not in vision_names:
            want = raw_dtype_for(name)
            if e.tensors["w"].dtype != want:
                problems.append(f"dtype rule: {name} stored {e.tensors['w'].dtype}, rule says {want}")

    # 5. decode, 6. reconstruction error
    errors: list[tuple[float, str, str]] = []
    for name, e in entries.items():
        dec = DECODERS.get(e.codec)
        if dec is None:
            continue
        try:
            w = dec.decode(e.tensors, e.params)
        except Exception as exc:  # noqa: BLE001 - collect, do not stop
            problems.append(f"decode: {name}: {type(exc).__name__}: {exc}")
            continue
        shape = list(e.params["shape"])
        if list(w.shape) != shape:
            problems.append(f"decode: {name} decoded to {list(w.shape)}, params say {shape}")
            continue
        if not torch.isfinite(w).all():
            problems.append(f"decode: {name} has {int((~torch.isfinite(w)).sum())} non-finite values")
            continue
        if name in vision_names:
            continue
        if reference is None or name not in reference:
            problems.append(f"reference: {name} not found in the base weight files")
            continue
        ref = reference.get(name).to(torch.float32)
        if list(ref.shape) != shape:
            problems.append(f"reference: {name} base shape {list(ref.shape)} != {shape}")
            continue
        w = w.to(torch.float32)
        if e.codec in ("affine_int_rows", "rans_affine_int_rows"):
            # Only the kept rows are meant to match the base; every other row
            # must be exactly the stored fill. Compare each on its own terms.
            keep = torch.zeros(shape[0], dtype=torch.bool)
            keep[e.tensors["row_ids"].to(torch.int64)] = True
            fill = e.tensors["fill"].to(torch.float32)
            if not torch.equal(w[~keep], fill.expand(int((~keep).sum()), -1)):
                problems.append(f"decode: {name} dropped rows do not all equal the stored fill")
            w, ref = w[keep], ref[keep]
        denom = ref.norm().item()
        diff = (w - ref).norm().item()
        rel = diff / denom if denom > 0 else diff
        label = _label(e)
        errors.append((rel, name, label))
        ceiling = error_ceilings.get(label)
        if ceiling is None:
            problems.append(f"error ceiling: no ceiling configured for '{label}' ({name})")
        elif rel > ceiling:
            problems.append(f"error ceiling: {name} {label} relative error {rel:.4f} > {ceiling}")

    errors.sort(reverse=True)
    # Per bit width: the worst tensor and the median. The error ceilings are set
    # from these numbers on a real 4B run, so print them even when validation
    # is about to fail.
    by_label: dict[str, list[float]] = {}
    for r, _, lab in errors:
        by_label.setdefault(lab, []).append(r)
    stats = {lab: {"n": len(v), "max": round(max(v), 6), "median": round(sorted(v)[len(v) // 2], 6),
                   "ceiling": error_ceilings.get(lab)}
             for lab, v in sorted(by_label.items())}
    report = {
        "entries": len(entries),
        "compared_to_reference": len(errors),
        "rel_error_by_label": stats,
        "worst_rel_error": [[n, lab, round(r, 6)] for r, n, lab in errors[:10]],
    }
    print("[validation] relative reconstruction error by storage label:")
    for lab, s in stats.items():
        print(f"    {lab:<5} n={s['n']:>4}  median {s['median']:.4f}  max {s['max']:.4f}  ceiling {s['ceiling']}")
    print("[validation] worst tensors:")
    for n, lab, r in report["worst_rel_error"]:
        print(f"    {r:.4f}  {lab:<5} {n}")

    if problems:
        raise ValidationError(f"{len(problems)} validation problem(s):\n  - "
                              + "\n  - ".join(problems[:50]))
    return report
