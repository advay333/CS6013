#!/usr/bin/env python3
"""Publish what compress.py's training stages fetch, and pin both submissions to it.

    # 1. stage locally and print what would be uploaded (no network writes)
    python tools/publish_compress_inputs.py stage
    # 2. upload the staged folder to the public dataset (needs HF_TOKEN with write access)
    python tools/publish_compress_inputs.py upload
    # 3. write the commit id and the SFT checksum into both Final recipes
    python tools/publish_compress_inputs.py pin --commit <40-hex id printed by upload>

Staged under artifacts/final_compress/ (not committed), uploaded to
advay333/23B1225-cs6013-traces:final_compress/:
  a2_sft.jsonl          the A2 SFT set (results/fin_a2_data_f153_c24k_sft.pt) as JSONL: 1,460
                        tokenised traces, the exact sequences A2 was trained on and the 10%
                        recovery drew from (compression/training/inputs.py reads it)
  p1_proxy_qids.json    the 32 problems the P1 proxy scores (results/fin_p1_proxy_seqs.pt); the
                        10% recovery leaves them out
  a2_adapter/           A2's LoRA (trainable.safetensors + train_config.json), from the private
                        train repo's a2f153_c24k_r32_lr2e-04_cw256x2_s0/final
  manifest.json         sha256 and provenance of each file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBS = [ROOT / "Final" / f"Compression_{t}" / "Submission01" for t in (10, 20)]
sys.path.insert(0, str(SUBS[0]))
from compression.training import inputs as I  # noqa: E402

STAGE = ROOT / "artifacts" / "final_compress"
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRAIN_REPO = "advay333/23B1225-cs6013-train"
A2_RUN = "a2f153_c24k_r32_lr2e-04_cw256x2_s0"
SFT_PT = ROOT / "results" / "fin_a2_data_f153_c24k_sft.pt"
P1_PT = ROOT / "results" / "fin_p1_proxy_seqs.pt"
PREFIX = "final_compress"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage() -> None:
    import torch

    shutil.rmtree(STAGE, ignore_errors=True)
    STAGE.mkdir(parents=True)
    sft = torch.load(SFT_PT, weights_only=False)
    I.write_sft(sft, STAGE / "a2_sft.jsonl")
    back = I.load_sft(STAGE / "a2_sft.jsonl")
    assert back["special"] == sft["special"] and len(back["seqs"]) == len(sft["seqs"])
    for a, b in zip(sft["seqs"], back["seqs"]):
        assert (a["key"], a["qid"], list(a["ids"]), int(a["start"])) == (b["key"], b["qid"], b["ids"], b["start"])
    p1 = torch.load(P1_PT, weights_only=False)
    qids = sorted({s["qid"] for s in p1["seqs"]})
    (STAGE / "p1_proxy_qids.json").write_text(json.dumps(
        {"qids": qids, "source": "results/fin_p1_proxy_seqs.pt (the P1 proxy, 32 traces)"}, indent=1) + "\n",
        encoding="utf-8", newline="\n")

    from huggingface_hub import snapshot_download

    dl = Path(snapshot_download(TRAIN_REPO, allow_patterns=[f"{A2_RUN}/final/*"],
                                local_dir=str(ROOT / "artifacts" / "_a2_adapter_dl"),
                                token=os.environ.get("HF_TOKEN")))
    src = dl / A2_RUN / "final"
    (STAGE / "a2_adapter").mkdir()
    for f in ("trainable.safetensors", "train_config.json"):
        shutil.copy2(src / f, STAGE / "a2_adapter" / f)
    cfg = json.loads((STAGE / "a2_adapter" / "train_config.json").read_text())
    assert cfg["mode"] == "lora" and cfg["lora_rank"] == 32, cfg

    files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    man = {"repo": TRACES_REPO, "prefix": PREFIX,
           "files": {str(p.relative_to(STAGE)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": sha(p)}
                     for p in files},
           "sft": {"traces": len(sft["seqs"]), "completion_tokens": sft.get("completion_tokens"),
                   "built_by": "training/build_sft.py (notebooks/final_pa2_fold_molab.py, stage a2_data_f153_c24k)"},
           "a2_adapter": {"from": f"{TRAIN_REPO}/{A2_RUN}/final", "train_config": cfg},
           "proxy_qids": len(qids)}
    (STAGE / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    for k, v in man["files"].items():
        print(f"  {k:40s} {v['bytes'] / 2 ** 20:9.1f} MiB  sha256 {v['sha256'][:16]}")
    print(f"staged -> {STAGE}; next: upload")


def upload() -> None:
    from huggingface_hub import HfApi

    if not (STAGE / "manifest.json").exists():
        raise SystemExit("nothing staged; run `stage` first")
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    info = api.upload_folder(repo_id=TRACES_REPO, repo_type="dataset", folder_path=str(STAGE),
                             path_in_repo=PREFIX, commit_message="compress.py training inputs (A2 SFT set, "
                             "A2 adapter, P1 proxy ids)")
    oid = getattr(info, "oid", None) or api.list_repo_commits(TRACES_REPO, repo_type="dataset")[0].commit_id
    for f in json.loads((STAGE / "manifest.json").read_text())["files"]:
        assert api.file_exists(TRACES_REPO, f"{PREFIX}/{f}", repo_type="dataset", revision=oid), f
    print(f"uploaded at commit {oid}\nnext: python tools/publish_compress_inputs.py pin --commit {oid}")


def pin(commit: str) -> None:
    import re

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit("--commit must be a full 40-character commit id")
    man = json.loads((STAGE / "manifest.json").read_text())
    sft_sha = man["files"]["a2_sft.jsonl"]["sha256"]
    for sub in SUBS:
        p = sub / "compression" / "recipe.json"
        s = p.read_text(encoding="utf-8")
        s = s.replace(f"{TRACES_REPO}@PIN/", f"{TRACES_REPO}@{commit}/").replace('"sft_sha256": "PIN"',
                                                                                  f'"sft_sha256": "{sft_sha}"')
        assert "PIN" not in s, p
        p.write_text(s, encoding="utf-8", newline="\n")
        r = json.loads(s)
        for k, spec in r["inputs"].items():
            if spec.startswith("hf://"):
                I.parse_spec(spec)
        print(f"pinned {p.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage")
    sub.add_parser("upload")
    p = sub.add_parser("pin")
    p.add_argument("--commit", required=True)
    a = ap.parse_args()
    {"stage": stage, "upload": upload}.get(a.cmd, lambda: pin(a.commit))()


if __name__ == "__main__":
    main()
