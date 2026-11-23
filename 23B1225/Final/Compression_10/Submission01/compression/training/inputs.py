"""Inputs the training stages fetch: pinned files in our public HF dataset, and the SFT set.

A spec is `hf://<owner>/<repo>@<40-hex commit>/<path>` (a folder when it ends in `/`) or a
local path. The revision must be a full commit id, as for the GPTQ calibration
(compression/techniques/gptqv2/calibration.py), so the defaults always fetch the same bytes.

SFT set (JSONL, no pickle): line 1 is a header {"format", "special", "n"}; every other line is
one tokenised trace {"key", "qid", "ids", "start"} in the order training saw them. That is
training/build_sft.py's output, the set A2 was trained on, and the pool the 10% recovery
draws from.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

HF_PREFIX = "hf://"
SFT_FORMAT = "cs6013-sft-v1"


def parse_spec(spec: str) -> tuple[str, str, str]:
    """-> (repo, revision, path) of an hf:// spec; ValueError if it is not pinned."""
    rest = spec[len(HF_PREFIX):]
    repo, _, tail = rest.partition("@")
    revision, _, path = tail.partition("/")
    if repo.count("/") != 1 or not path:
        raise ValueError(f"{spec!r}: expected hf://owner/repo@<commit>/<path>")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{spec!r}: the revision must be a full 40-character commit id, got "
                         f"{revision!r} (inputs not published and pinned yet?)")
    return repo, revision, path


def fetch(spec: str) -> Path:
    """A local path for `spec` (downloaded once into the HF cache)."""
    if not spec.startswith(HF_PREFIX):
        p = Path(spec)
        if not p.exists():
            raise FileNotFoundError(spec)
        return p
    repo, revision, path = parse_spec(spec)
    if path.endswith("/"):
        from huggingface_hub import snapshot_download

        root = snapshot_download(repo, repo_type="dataset", revision=revision,
                                 allow_patterns=[f"{path}*"])
        out = Path(root) / path
        if not out.is_dir() or not any(out.iterdir()):
            raise FileNotFoundError(f"{spec}: empty or missing folder")
        return out
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_sft(path: Path, expect_sha256: str | None = None) -> dict:
    """The SFT set as train.py's --seqs format: {"seqs": [...], "special": {...}}."""
    if expect_sha256 and sha256(path) != expect_sha256:
        raise SystemExit(f"{path}: sha256 {sha256(path)} != expected {expect_sha256}")
    with open(path, encoding="utf-8") as f:
        head = json.loads(f.readline())
        if head.get("format") != SFT_FORMAT:
            raise SystemExit(f"{path}: format {head.get('format')!r}, expected {SFT_FORMAT}")
        seqs = [json.loads(line) for line in f if line.strip()]
    if len(seqs) != head["n"]:
        raise SystemExit(f"{path}: {len(seqs)} traces, header says {head['n']}")
    return {"seqs": seqs, "special": head["special"]}


def write_sft(prep: dict, path: Path) -> None:
    """Inverse of load_sft (tools/publish_compress_inputs.py writes the published file with it)."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"format": SFT_FORMAT, "special": prep["special"], "n": len(prep["seqs"])})
                + "\n")
        for s in prep["seqs"]:
            f.write(json.dumps({"key": s["key"], "qid": s["qid"], "ids": list(s["ids"]),
                                "start": int(s["start"])}) + "\n")


def recovery_subset(prep: dict, exclude_qids: set[str], max_len: int, tokens: int, seed: int) -> dict:
    """The 10% recovery data, exactly as notebooks/final_q3_deeper10_molab.py drew it: the SFT
    traces of problems the P1 proxy does not score, at most `max_len` tokens each, shuffled with
    random.Random(seed), taken in order until `tokens` tokens are reached."""
    pool = [s for s in prep["seqs"] if s["qid"] not in exclude_qids and len(s["ids"]) <= max_len]
    random.Random(seed).shuffle(pool)
    pick, n = [], 0
    for s in pool:
        if n >= tokens:
            break
        pick.append(s)
        n += len(s["ids"])
    return {"seqs": pick, "special": prep["special"], "tokens": n, "available": len(pool)}
