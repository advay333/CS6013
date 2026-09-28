"""Validation must catch every way a technique can hand back a broken artifact.

Each case starts from a correct set of entries, breaks exactly one thing, and
asserts validation fails with a message naming that thing.

    python tests/test_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The submission under test. Week05 and Week06/Submission01 are frozen and
# already submitted; the suite follows the tree being developed. Compression_40 is the target that still
# carries w4g64_mixed, which test_rtn_equivalence pins against.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))

import torch  # noqa: E402

from compression.codecs import affine_int, raw  # noqa: E402
from compression.pipeline_helpers import vision  # noqa: E402
from compression.pipeline_helpers.validation import ValidationError, validate  # noqa: E402
from compression.utils.config import DEFAULT_ERROR_CEILINGS  # noqa: E402
from compression.utils.contracts import EncodedEntry, EncodedModel  # noqa: E402

FAIL = 0

DOWN = "model.language_model.layers.0.mlp.down_proj.weight"
A_LOG = "model.language_model.layers.0.linear_attn.A_log"
NORM = "model.language_model.norm.weight"
EMBED = "model.language_model.embed_tokens.weight"
VIS = "model.visual.blocks.0.attn.qkv.weight"


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


class DictReference:
    def __init__(self, d):
        self.d = d

    def __contains__(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]


def scenario():
    g = torch.Generator().manual_seed(0)
    base = {
        DOWN: (torch.randn(64, 128, generator=g) * 0.05).to(torch.bfloat16),
        EMBED: (torch.randn(128, 64, generator=g) * 0.05).to(torch.bfloat16),
        A_LOG: torch.randn(8, generator=g),
        NORM: (torch.randn(64, generator=g) * 0.05).to(torch.bfloat16),
        VIS: (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
    }
    sd = {**base, "lm_head.weight": base[EMBED]}
    eligible = (DOWN, EMBED, A_LOG, NORM)
    aliases = {"lm_head.weight": EMBED}
    vision_names = [VIS]
    snap = vision.snapshot(sd, vision_names)

    entries = {}
    for n, bits in ((DOWN, 4), (EMBED, 8)):
        t, p = affine_int.encode_rtn(base[n].float(), bits, 32)
        entries[n] = EncodedEntry("affine_int", t, p, "test")
    t, p = raw.encode(base[A_LOG], torch.float32)
    entries[A_LOG] = EncodedEntry("raw", t, p, "test")
    t, p = raw.encode(base[NORM], torch.bfloat16)
    entries[NORM] = EncodedEntry("raw", t, p, "test")
    encoded = EncodedModel(dict(entries), "test", {})

    t, p = raw.encode(base[VIS], torch.bfloat16)
    entries[VIS] = EncodedEntry("raw", t, p, "pipeline")
    return dict(encoded=encoded, eligible=eligible, aliases=aliases, vision_names=vision_names,
                state_dict_after=sd, vision_snapshot=snap, entries=entries,
                reference=DictReference(base), error_ceilings=dict(DEFAULT_ERROR_CEILINGS))


def run(kw):
    kw = dict(kw)
    kw["tensors"] = {f"{n}::{f}": v for n, e in kw["entries"].items() for f, v in e.tensors.items()}
    return validate(**kw)


def expect_fail(label: str, mutate, needle: str) -> None:
    kw = scenario()
    mutate(kw)
    try:
        run(kw)
        check(False, f"{label}: validation passed but should have failed")
    except ValidationError as exc:
        check(needle in str(exc), f"{label}: caught ({needle})")
        if needle not in str(exc):
            print("        got:", str(exc)[:300])


def replace_entry(kw, name, entry, in_encoded=True):
    kw["entries"][name] = entry
    if in_encoded:
        kw["encoded"].entries[name] = entry


def test_good() -> None:
    print("a correct artifact validates:")
    try:
        report = run(scenario())
        check(report["compared_to_reference"] == 4, "4 language tensors compared to the reference")
    except ValidationError as exc:
        check(False, f"unexpected failure: {exc}")


def test_failures() -> None:
    print("\neach single fault is caught:")

    def drop(kw):
        del kw["entries"][DOWN]
        del kw["encoded"].entries[DOWN]
    expect_fail("technique omits an eligible tensor", drop, "eligible names with no entry")

    def extra(kw):
        e = kw["entries"][NORM]
        replace_entry(kw, "model.language_model.extra.weight", e)
    expect_fail("technique adds a non-eligible tensor", extra, "non-eligible")

    def touch_vision(kw):
        kw["state_dict_after"][VIS] = kw["state_dict_after"][VIS].clone()
        kw["state_dict_after"][VIS][0, 0] += 1
    expect_fail("vision tensor changed during the technique", touch_vision, "changed during the technique")

    def vision_fp16(kw):
        t, p = raw.encode(kw["reference"].get(VIS) if VIS in kw["reference"] else
                          kw["state_dict_after"][VIS], torch.float16)
        replace_entry(kw, VIS, EncodedEntry("raw", t, p, "pipeline"), in_encoded=False)
    expect_fail("vision stored fp16", vision_fp16, "must be stored raw bf16")

    def unknown_codec(kw):
        e = kw["entries"][DOWN]
        replace_entry(kw, DOWN, EncodedEntry("trits", e.tensors, e.params, "test"))
    expect_fail("codec missing from the decoders", unknown_codec, "uses 'trits'")

    def nan_scale(kw):
        e = kw["entries"][DOWN]
        s = e.tensors["scales"].clone()
        s[0, 0] = float("nan")
        replace_entry(kw, DOWN, EncodedEntry(e.codec, {**e.tensors, "scales": s}, e.params, "test"))
    expect_fail("non-finite values after decode", nan_scale, "non-finite")

    def scramble(kw):
        e = kw["entries"][DOWN]
        q = e.tensors["qweight"]
        q = q[torch.randperm(q.numel(), generator=torch.Generator().manual_seed(1))]
        replace_entry(kw, DOWN, EncodedEntry(e.codec, {**e.tensors, "qweight": q}, e.params, "test"))
    expect_fail("scrambled codes, right size and dtype", scramble, "error ceiling")

    def bad_meta(kw):
        e = kw["entries"][DOWN]
        replace_entry(kw, DOWN, EncodedEntry(e.codec, e.tensors, {**e.params, "pad": 5}, "test"))
    expect_fail("metadata inconsistent with tensors", bad_meta, "decode:")

    def alog_bf16(kw):
        t, p = raw.encode(kw["reference"].get(A_LOG), torch.bfloat16)
        replace_entry(kw, A_LOG, EncodedEntry("raw", t, p, "test"))
    expect_fail("A_log stored bf16", alog_bf16, "dtype rule")

    def scales_fp32(kw):
        e = kw["entries"][DOWN]
        replace_entry(kw, DOWN, EncodedEntry(e.codec, {**e.tensors, "scales": e.tensors["scales"].float()},
                                             e.params, "test"))
    expect_fail("scales stored fp32", scales_fp32, "dtype:")

    def dangling_alias(kw):
        kw["aliases"]["lm_head.weight"] = "model.language_model.missing.weight"
    expect_fail("alias to a tensor with no entry", dangling_alias, "alias")

    def visual_in_language(kw):
        name = "model.language_model.visual_gate.weight"
        e = kw["entries"][NORM]
        replace_entry(kw, name, e)
        kw["eligible"] = kw["eligible"] + (name,)
        kw["reference"].d[name] = kw["reference"].get(NORM)
    expect_fail("language key containing 'visual'", visual_in_language, "would be zeroed")

    def no_reference(kw):
        del kw["reference"].d[NORM]
    expect_fail("tensor missing from the base files", no_reference, "not found in the base weight files")


if __name__ == "__main__":
    test_good()
    test_failures()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
