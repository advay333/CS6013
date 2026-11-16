"""The hesitation penalty shipped through compress -> decompress (Final/Compression_20).

    python tests/test_head_penalty_pipeline.py

On a tiny Qwen3.5 through the real pipeline (RTN technique; the fit and the
restorer do not care which technique ran):
  * the artifact carries `__head_penalty__::u` (fp32, counted as TEXT bytes) and a
    "head_penalty" metadata block; u is fitted on the DECODED model;
  * the Restorer writes an untied head: config tie_word_embeddings false at both
    levels, lm_head.weight on disk in bf16, differing from the embedding at
    exactly the penalised rows, input embedding unchanged;
  * transformers loads it, and the logit shift vs the same artifact restored
    WITHOUT the block is b * (h . u) at the penalised ids and exactly 0 elsewhere;
  * an artifact without the block restores exactly as before (tied, no lm_head);
  * a fit whose h . u is not ~constant is refused (max_std);
  * the graders' vision zeroing leaves u and the penalised head intact;
  * the SHIPPED path: GPTQv2 + rot_ecsq recipe, then the fit's whole-model forward
    right after the sequential pass, on CPU and (if present) CUDA.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SUB = ROOT / "Final" / "Compression_20" / "Submission01"
for p in (str(_SUB), str(Path(__file__).resolve().parent)):
    sys.path.insert(0, p)

import importlib.util  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors import safe_open  # noqa: E402

from compression.pipeline_helpers import head_penalty as HP  # noqa: E402
from compression.utils import size_check  # noqa: E402
from decompression.restore import Restorer  # noqa: E402
from compression.techniques import TECHNIQUES  # noqa: E402
from test_grader_zeroing_compat import FIX  # noqa: E402
from test_gptqv2_technique import TinyGPTQv2  # noqa: E402
from test_pipeline_tiny import TinyPipeline, make_config  # noqa: E402
from test_rot_ecsq import tiny_cfg  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

FAIL = 0
TOKENS = {"17": -3.0, "99": -3.0, "250": -2.0}


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  ok   " if cond else "  FAIL ") + msg)
    FAIL += 0 if cond else 1


class PenaltyPipeline(TinyPipeline):
    """The tiny checkpoint ships a stand-in tokenizer: feed random token ids."""

    def _head_penalty_sequences(self, cfg, loaded):
        g = torch.Generator().manual_seed(cfg.seed)
        return [(torch.randint(2, 500, (200,), generator=g).tolist(), 20) for _ in range(cfg.n_seqs)]


def hp_config(work: Path, max_std: float = 50.0) -> Path:
    p = work / f"hp_{max_std}.json"
    p.write_text(json.dumps({"tokens": TOKENS, "calibration": "unused-in-test", "n_seqs": 6,
                             "seq_len": 128, "max_std": max_std}), encoding="utf-8")
    return p


def keys_of(d: Path) -> dict:
    out = {}
    for f in d.glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            out.update({k: h.get_tensor(k) for k in h.keys()})
    return out


def main(work: Path) -> None:
    base = build_tiny_checkpoint(work / "base")
    print("compress with the head penalty:")
    cfg = replace(make_config(work, base, "out_hp"), head_penalty_path=str(hp_config(work)))
    PenaltyPipeline(cfg).flow()
    art = work / "out_hp"
    meta = json.loads((art / "compression_config.json").read_text(encoding="utf-8"))
    hp = meta.get("head_penalty")
    check(hp is not None and hp["tokens"] == [17, 99, 250] and hp["bias"] == [-3.0, -3.0, -2.0],
          f"metadata block: tokens {hp and hp['tokens']} bias {hp and hp['bias']}")
    check(hp["fit"]["decoded_entries_written"] > 0 and hp["fit"]["positions"] > 0,
          f"u fitted on the decoded model: {hp['fit']['decoded_entries_written']} entries written, "
          f"{hp['fit']['positions']} positions, h.u {hp['fit']['all_positions']}")
    with safe_open(str(art / "model.safetensors"), "pt") as h:
        u = h.get_tensor(HP.KEY)
    check(u.dtype == torch.float32 and u.shape == (64,), f"u stored fp32 {tuple(u.shape)}")
    check(not size_check.is_visual_param(HP.KEY), "u counted as text bytes (not vision)")
    check(meta["size"]["text_bytes"] == size_check.measure_dir(art)["text_bytes"],
          "metadata size includes u (= measured from disk)")

    print("\nrestore with and without the block:")
    Restorer("tiny", str(art), str(work / "restored_hp")).flow()
    plain = work / "out_plain"
    shutil.copytree(art, plain)
    m = json.loads((plain / "compression_config.json").read_text(encoding="utf-8"))
    m.pop("head_penalty")
    (plain / "compression_config.json").write_text(json.dumps(m), encoding="utf-8")
    Restorer("tiny", str(plain), str(work / "restored_plain")).flow()

    c_hp = json.loads((work / "restored_hp" / "config.json").read_text(encoding="utf-8"))
    c_pl = json.loads((work / "restored_plain" / "config.json").read_text(encoding="utf-8"))
    check(c_hp.get("tie_word_embeddings") is False and
          c_hp["text_config"].get("tie_word_embeddings", False) is False,
          "penalised config: tie_word_embeddings false at both levels")
    check(c_pl.get("tie_word_embeddings", c_pl["text_config"].get("tie_word_embeddings")) is not False,
          "no block: config stays tied")
    k_hp, k_pl = keys_of(work / "restored_hp"), keys_of(work / "restored_plain")
    head = k_hp.get("lm_head.weight")
    ekey = next(k for k in k_hp if k.endswith("embed_tokens.weight") and "visual" not in k)
    check(head is not None and head.dtype == torch.bfloat16, "lm_head.weight saved, bf16")
    check("lm_head.weight" not in k_pl, "no block: no separate lm_head saved (as before)")
    rows = set((head != k_hp[ekey]).any(1).nonzero().flatten().tolist())
    check(rows == {17, 99, 250}, f"head differs from embedding at rows {sorted(rows)}")
    others = [k for k in k_pl if not torch.equal(k_pl[k], k_hp[k])]
    check(others == [], f"every other tensor identical with and without the block ({others[:3]})")
    exp = (k_pl[ekey].float()[[17, 99, 250]] + torch.tensor([-3.0, -3.0, -2.0])[:, None] * u[None])
    check(torch.allclose(head.float()[[17, 99, 250]], exp.to(torch.bfloat16).float()),
          "penalised rows = embedding + b*u (bf16)")

    print("\ntransformers load, logit shift:")
    cls = transformers.Qwen3_5ForConditionalGeneration
    m_hp = cls.from_pretrained(str(work / "restored_hp"), dtype=torch.float32).eval()
    m_pl = cls.from_pretrained(str(work / "restored_plain"), dtype=torch.float32).eval()
    ids = torch.tensor([[3, 17, 99, 250, 7, 42, 400, 11, 5, 300]])
    with torch.no_grad():
        l_hp, l_pl = m_hp(ids).logits[0], m_pl(ids).logits[0]
        h = HP.text_model(m_pl)(input_ids=ids, use_cache=False).last_hidden_state[0]
    d = l_hp - l_pl
    mask = torch.ones(d.shape[1], dtype=torch.bool)
    mask[[17, 99, 250]] = False
    check(float(d[:, mask].abs().max()) == 0.0, "logits unchanged at every other token")
    hu = h @ u
    want = torch.stack([-3.0 * hu, -3.0 * hu, -2.0 * hu], 1)
    err = float((d[:, [17, 99, 250]] - want).abs().max())
    check(err < 0.05 * float(want.abs().max()) + 1e-3,
          f"shift at penalised ids = b*(h.u) (max err {err:.4f}, |b h.u| up to {float(want.abs().max()):.3f})")
    check(torch.equal(m_hp.get_input_embeddings().weight, m_pl.get_input_embeddings().weight),
          "input embedding untouched")

    print("\ngraders' vision zeroing on the penalised artifact, then restore:")
    zart = work / "out_zeroed"
    shutil.copytree(art, zart)
    spec = importlib.util.spec_from_file_location("ensure_visual_zero", FIX / "grader" / "ensure_visual_zero.py")
    zero = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zero)
    _, n_zeroed = zero.ensure_visual_zero(zart, zart)
    with safe_open(str(zart / "model.safetensors"), "pt") as h:
        uz = h.get_tensor(HP.KEY)
    check(n_zeroed > 0 and torch.equal(uz, u), f"zeroed {n_zeroed} vision tensors; u untouched")
    Restorer("tiny", str(zart), str(work / "restored_zeroed")).flow()
    kz = keys_of(work / "restored_zeroed")
    check(torch.equal(kz["lm_head.weight"], head), "penalised head identical after zeroing")

    print("\nrefusal when h.u is not ~constant:")
    cfg2 = replace(make_config(work, base, "out_bad"), head_penalty_path=str(hp_config(work, 1e-6)))
    try:
        PenaltyPipeline(cfg2).flow()
        check(False, "a fit with std > max_std must be refused")
    except RuntimeError as exc:
        check("not ~1" in str(exc) and not (work / "out_bad" / "model.safetensors").exists(),
              "refused before anything was written")


def shipped_path(work: Path, device: str) -> None:
    """GPTQv2 with an ecsq recipe, then the penalty fit on the live model, as compress.py runs."""
    print(f"\nshipped path: GPTQv2 + rot_ecsq + head penalty ({device}):")
    base = work / "base"
    saved = TECHNIQUES.get("gptqv2")
    TECHNIQUES["gptqv2"] = TinyGPTQv2
    out = f"out_ship_{device}"
    try:
        cfg = replace(make_config(work, base, out), technique="gptqv2", device=device,
                      technique_config_path=str(tiny_cfg(work, f"_ship_{device}")), entropy_code=True,
                      head_penalty_path=str(hp_config(work)))
        PenaltyPipeline(cfg).flow()
    finally:
        TECHNIQUES["gptqv2"] = saved
    meta = json.loads((work / out / "compression_config.json").read_text(encoding="utf-8"))
    codecs = {e["codec"] for e in meta["entries"].values()}
    check("rot_ecsq" in codecs and meta.get("head_penalty") is not None,
          f"rot_ecsq artifact with a head penalty ({meta['head_penalty']['fit']['positions']} positions)")
    Restorer("tiny", str(work / out), str(work / f"restored_ship_{device}")).flow()
    c = json.loads((work / f"restored_ship_{device}" / "config.json").read_text(encoding="utf-8"))
    check(c.get("tie_word_embeddings") is False, "restored untied (restorer verified the rows)")


if __name__ == "__main__":
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
        shipped_path(Path(d), "cpu")
        if torch.cuda.is_available():
            shipped_path(Path(d), "cuda")
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
