"""Technique contract tests.

The pipeline trusts nothing a technique hands back. These tests prove the
contract rejects a malformed technique at the earliest possible moment: at
class definition for a missing attribute, and at the call boundary for a
wrong config, input or output type.

    python tests/test_contracts.py
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# The submission under test. Week05 and Week06/Submission01 are frozen and
# already submitted; the suite follows the tree being developed. Compression_40 is the target that still
# carries w4g64_mixed, which test_rtn_equivalence pins against.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from compression.codecs import raw  # noqa: E402
from compression.utils.contracts import (  # noqa: E402
    EncodedEntry, EncodedModel, Technique, TechniqueConfig, TechniqueInput,
)

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


@dataclass(frozen=True)
class DummyConfig(TechniqueConfig):
    dtype: str = "bfloat16"

    def validate(self) -> None:
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"bad dtype {self.dtype}")


@dataclass
class DummyInput(TechniqueInput):
    note: str = ""


class DummyTechnique(Technique):
    name = "dummy"
    config_cls = DummyConfig
    input_cls = DummyInput

    def build_input(self, model, eligible, config, device):
        return DummyInput(model=model, eligible=eligible, device=device, note=config.dtype)

    def apply(self, inp):
        sd = inp.model.state_dict()
        dtype = getattr(torch, inp.note)
        entries = {}
        for n in inp.eligible:
            t, p = raw.encode(sd[n], dtype)
            entries[n] = EncodedEntry(codec=raw.NAME, tensors=t, params=p,
                                      produced_by=self.name)
        return EncodedModel(entries=entries, technique=self.name, technique_config={})


def test_valid_technique() -> None:
    print("a complete technique runs end to end:")
    model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2))
    eligible = tuple(model.state_dict().keys())
    out = DummyTechnique().run(model, eligible, DummyConfig(name="dummy"), "cpu")
    check(isinstance(out, EncodedModel), "returns an EncodedModel")
    check(set(out.entries) == set(eligible), f"one entry per eligible name ({len(eligible)})")
    check(all(e.produced_by == "dummy" and e.codec == "raw" for e in out.entries.values()),
          "entries record codec and producing technique")


def test_class_definition_checks() -> None:
    print("\nmalformed techniques fail when the class is DEFINED:")

    def missing_name():
        class T(Technique):
            config_cls = DummyConfig
            input_cls = DummyInput
            def build_input(self, *a): ...
            def apply(self, inp): ...

    def bad_config():
        class T(Technique):
            name = "t"
            config_cls = dict
            input_cls = DummyInput
            def build_input(self, *a): ...
            def apply(self, inp): ...

    def bad_input():
        class T(Technique):
            name = "t"
            config_cls = DummyConfig
            input_cls = object
            def build_input(self, *a): ...
            def apply(self, inp): ...

    def abstract_base_opts_out():
        class Base(Technique):
            _abstract = True

    check(raises(missing_name, TypeError), "missing `name`")
    check(raises(bad_config, TypeError), "config_cls not a TechniqueConfig")
    check(raises(bad_input, TypeError), "input_cls not a TechniqueInput")
    check(not raises(abstract_base_opts_out, Exception), "intermediate base with _abstract = True")

    def missing_method():
        class T(Technique):
            name = "t"
            config_cls = DummyConfig
            input_cls = DummyInput
            def build_input(self, *a): ...
        T()
    check(raises(missing_method, TypeError), "missing apply() cannot be instantiated")


def test_call_boundary_checks() -> None:
    print("\nwrong types are rejected at the call boundary:")
    model = nn.Linear(4, 2)
    eligible = ("weight",)

    @dataclass(frozen=True)
    class OtherConfig(TechniqueConfig):
        def validate(self): ...

    check(raises(lambda: DummyTechnique().run(model, eligible, OtherConfig(name="x"), "cpu"),
                 TypeError), "config of the wrong class")

    class BadInput(DummyTechnique):
        def build_input(self, model, eligible, config, device):
            return TechniqueInput(model=model, eligible=eligible, device=device)
    check(raises(lambda: BadInput().run(model, eligible, DummyConfig(name="d"), "cpu"),
                 TypeError), "build_input returns the base input class")

    class BadOutput(DummyTechnique):
        def apply(self, inp):
            return {"weight": None}
    check(raises(lambda: BadOutput().run(model, eligible, DummyConfig(name="d"), "cpu"),
                 TypeError), "apply returns a dict instead of EncodedModel")

    class BadEntry(DummyTechnique):
        def apply(self, inp):
            return EncodedModel(entries={"weight": torch.zeros(1)}, technique="d",
                                technique_config={})
    check(raises(lambda: BadEntry().run(model, eligible, DummyConfig(name="d"), "cpu"),
                 TypeError), "entry that is not an EncodedEntry")


def test_config_loading() -> None:
    print("\nconfig loading fails loudly:")
    check(DummyConfig.from_dict({"name": "d", "dtype": "float32"}).dtype == "float32",
          "known keys load")
    check(raises(lambda: DummyConfig.from_dict({"name": "d", "dtpye": "float32"}), ValueError),
          "a misspelt key is an error, not a silent default")
    check(raises(lambda: DummyConfig(name="d", dtype="int8").validate(), ValueError),
          "validate() runs the technique's own checks")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.json"
        p.write_text('{"name": "d", "dtype": "bfloat16"}', encoding="utf-8")
        cfg = DummyConfig.from_json(p)
        check(cfg.to_dict() == {"name": "d", "dtype": "bfloat16"}, "from_json / to_dict round-trip")


if __name__ == "__main__":
    test_valid_technique()
    test_class_definition_checks()
    test_call_boundary_checks()
    test_config_loading()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
