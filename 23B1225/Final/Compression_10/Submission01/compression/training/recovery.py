#!/usr/bin/env python3
"""Put a `train.py --mode recover` result back into a compressed artifact (10% recovery).

Submission copy of the repo's tools/apply_recovery.py, unchanged apart from the paths in this
usage text (`--code` is this submission folder).

    # zero-byte recovery -> a new compressed artifact (same bytes, same format)
    python compression/training/recovery.py artifact --artifact <compressed> --trained <run>/final --out <compressed2>
    # the trained model as a dense checkpoint (proxy / measuring a LoRA that is not shippable yet)
    python compression/training/recovery.py dense --restored <decompressed> --trained <run>/final --out <dense>
    # refit the hesitation penalty's u on the RECOVERED model and add it to the artifact
    python compression/training/recovery.py penalty --artifact <compressed2> --restored <decompressed2> \\
        --config <head_penalty.json> --code . --out <compressed3>

What `--mode recover` trains, and where each part goes:
  * `<module>.row_scale` g [out]: for a rot_ecsq weight W = diag(step) C Q (codes C, rotation Q on
    the input axis) g * W = diag(step * g) C Q, so the artifact's fp16 `steps` field becomes
    fp16(steps * g). Same shape and dtype: zero extra bytes.
  * norm weights (`*norm.weight`, stored raw): replaced, in their stored dtype.
  * `<module>.lora_A|B` (optional): `dense` merges them (W' = g W + (alpha/r) B A); `artifact`
    refuses them unless --drop_lora (no stored format for an adapter yet).
Every trained key must land somewhere; the artifact keeps its byte count exactly. An artifact with
a head penalty is refused by `artifact` (u was fitted on the un-recovered model): build without
the penalty, recover, then `penalty` fits u on the recovered model with the submission's own code
(compression/pipeline_helpers/head_penalty.build), exactly as compress.py would have.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

WEIGHTS, META = "model.safetensors", "compression_config.json"
HP_KEY = "__head_penalty__::u"


def load_trained(trained: Path) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors.torch import load_file

    t = load_file(str(trained / "trainable.safetensors"))
    cfgp = trained / "train_config.json"
    cfg = json.loads(cfgp.read_text(encoding="utf-8")) if cfgp.exists() else {}
    if cfg and cfg.get("mode") != "recover":
        raise SystemExit(f"{trained}: train mode {cfg.get('mode')!r}, not 'recover'")
    return t, cfg


def split_trained(t: dict) -> tuple[dict, dict, dict]:
    """-> (row scales {weight name: g}, norms {name: w}, lora {module: (A, B)})."""
    rs, norms, lora = {}, {}, {}
    for k, v in t.items():
        if k.endswith(".row_scale"):
            rs[k[: -len(".row_scale")] + ".weight"] = v
        elif k.endswith(".lora_A") or k.endswith(".lora_B"):
            m = k.rsplit(".", 1)[0]
            lora.setdefault(m, {})[k.rsplit(".", 1)[1]] = v
        else:                                     # norms and the raw DeltaNet tensors (--recover_extra)
            norms[k] = v
    return rs, norms, {m: (d["lora_A"], d["lora_B"]) for m, d in lora.items()}


def _stats(x: torch.Tensor) -> dict:
    x = x.float()
    return {"min": round(float(x.min()), 5), "max": round(float(x.max()), 5),
            "mean": round(float(x.mean()), 5), "std": round(float(x.std()), 5)}


def read_artifact(d: Path) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors import safe_open

    meta = json.loads((d / META).read_text(encoding="utf-8"))
    with safe_open(str(d / WEIGHTS), framework="pt", device="cpu") as h:
        tensors = {k: h.get_tensor(k) for k in h.keys()}
    return tensors, meta


def write_artifact(src: Path, out: Path, tensors: dict, meta: dict) -> None:
    from safetensors.torch import save_file

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in src.iterdir():                       # config, tokenizer and processor files, verbatim
        if f.is_file() and f.name not in (WEIGHTS, META):
            shutil.copy2(f, out / f.name)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / WEIGHTS))
    (out / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def nbytes(tensors: dict) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


@torch.no_grad()
def apply_artifact(artifact: Path, trained: Path, out: Path, drop_lora: bool = False) -> dict:
    t, cfg = load_trained(trained)
    rs, norms, lora = split_trained(t)
    if lora and not drop_lora:
        raise SystemExit(f"{len(lora)} LoRA modules trained: no stored format for them (use `dense` "
                         "to measure, or --drop_lora)")
    tensors, meta = read_artifact(artifact)
    if "head_penalty" in meta or HP_KEY in tensors:
        raise SystemExit("artifact has a head penalty fitted on the un-recovered model; build with "
                         "--no_head_penalty, recover, then run `penalty`")
    before = nbytes(tensors)
    ents = meta["entries"]
    for name, g in rs.items():
        e = ents.get(name)
        codec = None if e is None else e["codec"]
        # the per-row factor of each codec: rot_ecsq `steps` [rows]; affine int `scales` [rows, groups]
        # (w = (code - zero) * scale, so scaling a row scales its group scales; zero points unchanged)
        field = "steps" if codec == "rot_ecsq" else \
            "scales" if codec in ("affine_int", "rans_affine_int", "affine_int_awq", "rans_affine_int_awq") else None
        if field is None or f"{name}::{field}" not in tensors:
            raise SystemExit(f"{name}: row scale trained, but the artifact entry is {codec} "
                             "(needs rot_ecsq or an affine int codec)")
        k = f"{name}::{field}"
        old = tensors[k]
        if old.shape[0] != g.shape[0]:
            raise SystemExit(f"{name}: {tuple(g.shape)} row scales for {tuple(old.shape)} {field}")
        gg = g.float() if old.dim() == 1 else g.float()[:, None]
        new = (old.float() * gg).to(torch.float16)
        if not torch.isfinite(new).all():
            raise SystemExit(f"{name}: steps * g overflows fp16")
        tensors[k] = new
    for name, w in norms.items():
        e = ents.get(name)
        if e is None or e["codec"] != "raw":
            raise SystemExit(f"{name}: raw tensor trained, but the artifact entry is "
                             f"{None if e is None else e['codec']} (needs raw)")
        k = f"{name}::w"
        if tensors[k].shape != w.shape:
            raise SystemExit(f"{name}: shape {tuple(w.shape)} vs stored {tuple(tensors[k].shape)}")
        tensors[k] = w.to(tensors[k].dtype)
    after = nbytes(tensors)
    if after != before:
        raise SystemExit(f"byte count changed {before} -> {after}")
    n_ecsq = sum(1 for n, e in ents.items() if e["codec"] == "rot_ecsq" and ".layers." in n)
    gs = torch.cat([g.flatten() for g in rs.values()]) if rs else torch.ones(1)
    rec = {"trained": str(trained), "train_config": cfg, "row_scaled": len(rs), "rot_ecsq_entries": n_ecsq,
           "norms": len(norms), "lora_dropped": len(lora), "row_scale": _stats(gs), "bytes": after}
    meta["recovery"] = rec
    write_artifact(artifact, out, tensors, meta)
    print(f"[recovery] {len(rs)}/{n_ecsq} rot_ecsq steps rescaled, {len(norms)} norms replaced, "
          f"row scale {rec['row_scale']}; bytes unchanged ({after:,}) -> {out}")
    return rec


@torch.no_grad()
def apply_dense(restored: Path, trained: Path, out: Path) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    t, cfg = load_trained(trained)
    rs, norms, lora = split_trained(t)
    r = int(cfg.get("recover_lora_rank") or 0)
    scale = (float(cfg.get("lora_alpha") or 2.0 * r) / r) if r else 0.0
    if lora and not r:
        raise SystemExit("LoRA tensors present but train_config has no recover_lora_rank")
    idx = restored / "model.safetensors.index.json"
    files = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else [WEIGHTS]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in restored.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, out / f.name)
    todo = set(rs) | set(norms) | {m + ".weight" for m in lora}
    for fn in files:
        with safe_open(str(restored / fn), framework="pt", device="cpu") as h:
            sd = {k: h.get_tensor(k) for k in h.keys()}
            fmeta = h.metadata()
        for k in list(sd):
            if k in rs or k[: -len(".weight")] in lora:
                w = sd[k].float()
                if k in rs:
                    w = rs[k].float()[:, None] * w
                if k[: -len(".weight")] in lora:
                    A, B = lora[k[: -len(".weight")]]
                    w = w + scale * (B.float() @ A.float())
                sd[k] = w.to(sd[k].dtype)
                todo.discard(k)
            elif k in norms:
                sd[k] = norms[k].to(sd[k].dtype)
                todo.discard(k)
        save_file(sd, str(out / fn), metadata=fmeta)
    if todo:
        raise SystemExit(f"{len(todo)} trained tensors not found in {restored}: {sorted(todo)[:4]}")
    print(f"[recovery] dense: {len(rs)} row-scaled, {len(lora)} LoRA merged (scale {scale}), "
          f"{len(norms)} norms -> {out}")
    return {"row_scaled": len(rs), "lora": len(lora), "norms": len(norms)}


@torch.no_grad()
def apply_penalty(artifact: Path, restored: Path, config: Path, code: Path, out: Path,
                  calibration: str | None = None, device: str = "cuda", seqs=None,
                  bias: float | None = None) -> dict:
    """Fit u on the recovered model (decompressed `artifact`) with the submission's own code.
    `seqs` ([(ids, completion start)]) replaces the tokenised calibration (tests)."""
    sys.path.insert(0, str(code.resolve()))
    from compression.pipeline_helpers import head_penalty as HP
    from compression.techniques.gptqv2.calibration import load_traces, resolve_calibration
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tensors, meta = read_artifact(artifact)
    if "head_penalty" in meta or HP_KEY in tensors:
        raise SystemExit("artifact already has a head penalty")
    raw = json.loads(config.read_text(encoding="utf-8"))
    if calibration:
        raw["calibration"] = calibration
    if bias is not None:                          # every penalised token at this bias
        raw["tokens"] = {t: float(bias) for t in raw["tokens"]}
    cfgp = out.parent / f"_{out.name}_head_penalty.json"
    cfgp.parent.mkdir(parents=True, exist_ok=True)
    cfgp.write_text(json.dumps(raw, indent=1), encoding="utf-8")
    cfg = HP.HeadPenaltyConfig.from_json(cfgp)
    cfg.validate()
    if seqs is None:
        tok = AutoTokenizer.from_pretrained(str(restored))
        seqs = HP.sequences(tok, load_traces(resolve_calibration(cfg.calibration)), cfg.n_seqs,
                            cfg.seq_len, cfg.seed)
    mc = AutoConfig.from_pretrained(str(restored))
    cls = AutoModelForImageTextToText if hasattr(mc, "text_config") else AutoModelForCausalLM
    model = cls.from_pretrained(str(restored), dtype=torch.bfloat16)
    hp_t, hp_meta = HP.build(model, {}, cfg, seqs, device)
    hp_meta["fitted_on"] = "recovered model (tools/apply_recovery.py penalty)"
    tensors.update(hp_t)
    meta["head_penalty"] = hp_meta
    add = nbytes(hp_t)
    meta["size"] = {**meta["size"], "text_bytes": meta["size"]["text_bytes"] + add}
    den = meta["size"].get("denominator_gib", 8.0585) * 2 ** 30
    meta["size"]["text_gib"] = meta["size"]["text_bytes"] / 2 ** 30
    meta["size"]["size_frac"] = meta["size"]["text_bytes"] / den
    write_artifact(artifact, out, tensors, meta)
    print(f"[recovery] head penalty fitted on the recovered model (+{add} bytes): "
          f"h.u {hp_meta['fit']['all_positions']} -> {out}")
    return hp_meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("artifact")
    p.add_argument("--artifact", required=True)
    p.add_argument("--trained", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--drop_lora", action="store_true")
    d = sub.add_parser("dense")
    d.add_argument("--restored", required=True)
    d.add_argument("--trained", required=True)
    d.add_argument("--out", required=True)
    q = sub.add_parser("penalty")
    q.add_argument("--artifact", required=True)
    q.add_argument("--restored", required=True)
    q.add_argument("--config", required=True)
    q.add_argument("--code", required=True, help="the submission folder whose compression/ code fits u")
    q.add_argument("--calibration", default=None, help="override the config's calibration spec")
    q.add_argument("--out", required=True)
    q.add_argument("--device", default="cuda")
    q.add_argument("--bias", type=float, default=None, help="override every token's bias")
    a = ap.parse_args()
    if a.cmd == "artifact":
        apply_artifact(Path(a.artifact), Path(a.trained), Path(a.out), a.drop_lora)
    elif a.cmd == "dense":
        apply_dense(Path(a.restored), Path(a.trained), Path(a.out))
    else:
        apply_penalty(Path(a.artifact), Path(a.restored), Path(a.config), Path(a.code), Path(a.out),
                      a.calibration, a.device, bias=a.bias)


if __name__ == "__main__":
    main()
