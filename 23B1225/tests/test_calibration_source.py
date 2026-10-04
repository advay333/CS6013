"""hf:// calibration sources (gptqv2/calibration.py: resolve_calibration), offline.

The Week07 calibration set is too large for a submission folder, so the
technique config may name it as `hf://owner/repo@<commit>/path`, a file in a
public HF dataset at a pinned commit. Nothing here touches the network:
huggingface_hub.hf_hub_download is replaced by a stub that records its call
and returns a local file.

Covers: the exact download call; local paths untouched; malformed specs and
unpinned revisions (a branch name) rejected before any download; the config
loading an hf:// source (local file for validation, spec kept for the
metadata); and build_input forwarding the SPEC, not the cache path, into the
artifact's technique_config.

    python tests/test_calibration_source.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_SUB = Path(__file__).resolve().parents[1] / "Week07" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))

import huggingface_hub  # noqa: E402

from compression.techniques.gptqv2 import apply as gptqv2_apply  # noqa: E402
from compression.techniques.gptqv2.calibration import resolve_calibration  # noqa: E402
from compression.techniques.gptqv2.config import GPTQv2Config  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
SPEC = f"hf://advay333/23B1225-cs6013-traces@{SHA}/week07_calib/calib.jsonl"

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


class StubDownload:
    """Stands in for hf_hub_download: records calls, returns a local file."""

    def __init__(self, path: Path):
        self.path = path
        self.calls: list[tuple] = []

    def __call__(self, repo_id, filename, **kwargs):
        self.calls.append((repo_id, filename, kwargs))
        return str(self.path)


def test_resolve(stub: StubDownload) -> None:
    print("resolve_calibration:")
    got = resolve_calibration(SPEC)
    check(got == str(stub.path), "an hf:// spec resolves to the downloaded local file")
    check(stub.calls == [("advay333/23B1225-cs6013-traces", "week07_calib/calib.jsonl",
                          {"repo_type": "dataset", "revision": SHA})],
          f"one download: dataset repo, pinned revision, path inside the repo {stub.calls}")

    stub.calls.clear()
    check(resolve_calibration("calibration_data/x.jsonl") == "calibration_data/x.jsonl"
          and not stub.calls, "a local path is returned unchanged, nothing downloaded")

    bad = {
        "no revision": "hf://advay333/traces/week07_calib/calib.jsonl",
        "branch, not a commit": "hf://advay333/traces@main/calib.jsonl",
        "short commit": f"hf://advay333/traces@{SHA[:7]}/calib.jsonl",
        "no path": f"hf://advay333/traces@{SHA}",
        "empty path": f"hf://advay333/traces@{SHA}/",
        "no owner": f"hf://traces@{SHA}/calib.jsonl",
        "nested repo": f"hf://a/b/c@{SHA}/calib.jsonl",
    }
    for why, spec in bad.items():
        try:
            resolve_calibration(spec)
            check(False, f"rejects {why}: {spec}")
        except ValueError:
            check(not stub.calls, f"rejects {why}, before any download")


def test_config(stub: StubDownload, work: Path) -> None:
    print("GPTQv2Config with an hf:// calibration:")
    (work / "recipe.json").write_text(json.dumps({"default": {"kind": "int", "bits": 4}}),
                                      encoding="utf-8")
    p = work / "cfg.json"
    p.write_text(json.dumps({"name": "gptqv2", "recipe": "recipe.json", "calibration": SPEC}),
                 encoding="utf-8")
    cfg = GPTQv2Config.from_json(p)
    check(cfg.calibration == str(stub.path) and cfg.calibration_source == SPEC,
          "loaded: calibration is the local file, calibration_source the spec")
    try:
        cfg.validate()
        check(True, "validates (the downloaded file exists)")
    except ValueError as exc:
        check(False, f"validates: {exc}")

    (work / "local.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    p.write_text(json.dumps({"name": "gptqv2", "recipe": "recipe.json",
                             "calibration": "local.jsonl"}), encoding="utf-8")
    local = GPTQv2Config.from_json(p)
    check(Path(local.calibration) == (work / "local.jsonl").resolve()
          and local.calibration_source == local.calibration,
          "a relative local path still resolves next to the config, source = that path")


def test_build_input_records_spec(stub: StubDownload, work: Path) -> None:
    print("build_input forwards the spec into the artifact metadata:")
    p = work / "cfg.json"
    p.write_text(json.dumps({"name": "gptqv2", "recipe": "recipe.json", "calibration": SPEC,
                             "tokenizer": "unused"}), encoding="utf-8")
    cfg = GPTQv2Config.from_json(p)

    import transformers
    saved = (transformers.AutoTokenizer.from_pretrained, gptqv2_apply.build_batches,
             gptqv2_apply.load_traces)
    seen = {}

    def fake_load_traces(path):
        seen["read"] = path
        return ["x"]

    transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: object())
    gptqv2_apply.load_traces = fake_load_traces
    gptqv2_apply.build_batches = lambda *a, **k: []
    try:
        inp = gptqv2_apply.GPTQv2Technique().build_input(None, (), cfg, "cpu")
    finally:
        (transformers.AutoTokenizer.from_pretrained, gptqv2_apply.build_batches,
         gptqv2_apply.load_traces) = saved
    check(seen.get("read") == str(stub.path), "traces are read from the downloaded file")
    check(inp.calibration == SPEC,
          "GPTQv2Input.calibration (-> technique_config.calibration) is the hf:// spec, "
          "not a machine-specific cache path")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        work = Path(d)
        local = work / "downloaded.jsonl"
        local.write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
        stub = StubDownload(local)
        real = huggingface_hub.hf_hub_download
        huggingface_hub.hf_hub_download = stub
        try:
            test_resolve(stub)
            test_config(stub, work)
            test_build_input_records_spec(stub, work)
        finally:
            huggingface_hub.hf_hub_download = real
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
