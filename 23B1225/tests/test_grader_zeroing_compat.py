"""Decompression under the graders' exact conditions, on a tiny Qwen3.5.

Replays eval.sh steps 2 to 4 against our own artifact:
  * compress a tiny random Qwen3.5 through the real pipeline
  * run the graders' ensure_visual_zero.py on the compressed checkpoint, in place
  * run decompress.py as a subprocess with `--model_name Qwen-3.5-4B` and the
    Hugging Face hub forced offline, so any attempt to fetch fails the test
Then checks the restored checkpoint: loadable, weights equal the decoded
artifact, vision zeroed, tied lm_head, dtype rule exact, config dtype bfloat16,
tokenizer and chat template present.

    python tests/test_grader_zeroing_compat.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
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

from decompression.artifact import ArtifactReader  # noqa: E402
from decompression.codecs import DECODERS  # noqa: E402
from test_pipeline_tiny import TinyPipeline, make_config  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def run_decompress(ckpt: Path, out: Path, model_name: str = "Qwen-3.5-4B"):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, str(_SUB / "decompress.py"), "--model_name", model_name,
         "--checkpoint_path", str(ckpt), "--output_path", str(out)],
        cwd=str(_SUB), env=env, capture_output=True, text=True)


def header_dtypes(directory: Path) -> dict[str, str]:
    out = {}
    for f in sorted(directory.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            out.update({k: h.get_slice(k).get_dtype() for k in h.keys()})
    return out


def test_graders_flow(work: Path) -> None:
    base = build_tiny_checkpoint(work / "base")
    cfg = make_config(work, base, "compressed")
    TinyPipeline(cfg).flow()
    ckpt = Path(cfg.output_path)
    # What `hf download` leaves behind besides our files.
    (ckpt / ".download_complete").write_text("", encoding="utf-8")
    (ckpt / ".gitattributes").write_text("*.safetensors filter=lfs", encoding="utf-8")

    print("\ngraders' zeroing, then decompress with an invalid model name, offline:")
    spec = importlib.util.spec_from_file_location("ensure_visual_zero",
                                                  FIX / "grader" / "ensure_visual_zero.py")
    zero = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zero)
    _, n_zeroed = zero.ensure_visual_zero(ckpt, ckpt)
    check(n_zeroed > 0, f"graders zeroed {n_zeroed} vision tensors in place")

    out = work / "restored"
    proc = run_decompress(ckpt, out)
    check(proc.returncode == 0, "decompress.py exits 0")
    if proc.returncode != 0:
        print(proc.stdout[-3000:], proc.stderr[-3000:])
        return

    print("\nrestored checkpoint:")
    dtypes = header_dtypes(out)
    f32 = sorted(k for k, v in dtypes.items() if v == "F32")
    check(f32 and all(k.endswith("linear_attn.A_log") for k in f32),
          f"exactly the A_log tensors are fp32 ({len(f32)})")
    others = {v for k, v in dtypes.items() if not k.endswith("linear_attn.A_log")}
    check(others == {"BF16"}, f"every other tensor is bf16 ({others})")
    cfg_json = json.loads((out / "config.json").read_text(encoding="utf-8"))
    check(cfg_json.get("dtype") == "bfloat16" and cfg_json["text_config"].get("dtype") == "bfloat16",
          "config dtype pinned to bfloat16")
    check((out / "tokenizer_config.json").exists()
          and "chat_template" in json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8")),
          "tokenizer config and chat template copied")
    check(all((out / n).exists() for n in ("preprocessor_config.json", "video_preprocessor_config.json",
                                          "chat_template.jinja", "vocab.json", "merges.txt")),
          "processor configs, chat template, vocab and merges reach the restored checkpoint")
    check(not (out / "compression_config.json").exists() and not (out / ".gitattributes").exists(),
          "artifact metadata and dotfiles not copied")

    import transformers
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(out))
    sd = model.state_dict()
    reader = ArtifactReader(ckpt)
    mismatched = []
    for name, e in reader.metadata["entries"].items():
        dec = DECODERS[e["codec"]]
        expect = dec.decode(reader.tensors_for(name, dec.FIELDS), e["params"])
        want_dtype = torch.float32 if name.endswith("linear_attn.A_log") else torch.bfloat16
        got = sd[name]
        if not torch.equal(got.to(want_dtype), expect.to(want_dtype)):
            mismatched.append(name)
    check(not mismatched, f"all {len(reader.metadata['entries'])} weights equal the decoded "
                          f"artifact in their rule dtype {mismatched[:3]}")
    vis = [n for n in sd if "visual." in n]
    check(vis and all(sd[n].abs().sum() == 0 for n in vis), f"{len(vis)} vision tensors are zero")
    check(torch.equal(sd["lm_head.weight"], sd["model.language_model.embed_tokens.weight"]),
          "lm_head tied to embeddings")

    with torch.no_grad():
        logits = model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits
    check(torch.isfinite(logits).all().item(), "restored model runs a forward pass, finite logits")


def test_refusals(work: Path) -> None:
    print("\nrestorer refuses what it cannot restore faithfully:")
    ckpt = work / "compressed"

    no_cfg = work / "no_cfg"
    no_cfg.mkdir()
    for f in ckpt.iterdir():
        if f.is_file() and f.name != "config.json":
            (no_cfg / f.name).write_bytes(f.read_bytes())
    proc = run_decompress(no_cfg, work / "r1", model_name="Qwen/Qwen3.5-4B")
    check(proc.returncode != 0 and "no config.json" in proc.stderr,
          "missing config.json fails even with a valid hub id; nothing is fetched")

    old = work / "old_format"
    old.mkdir()
    for f in ckpt.iterdir():
        if f.is_file():
            (old / f.name).write_bytes(f.read_bytes())
    meta = json.loads((old / "compression_config.json").read_text(encoding="utf-8"))
    meta["format"] = "cs6013-q-v2"
    (old / "compression_config.json").write_text(json.dumps(meta), encoding="utf-8")
    proc = run_decompress(old, work / "r2")
    check(proc.returncode != 0 and "unexpected artifact format" in proc.stderr,
          "an older artifact format is rejected")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        work = Path(d)
        test_graders_flow(work)
        test_refusals(work)
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
