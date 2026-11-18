#!/usr/bin/env python3
"""E2 mechanism: a logit bias that lives in the WEIGHTS (the graders send their own request).

    python tools/head_bias.py direction --model <dir> --seqs <proxy seqs.pt> \\
        --tokens 13784,13428,3655,248069 --out results/fin_e2_direction   # .pt + .json
    python tools/head_bias.py build --src <model dir> --out <dir> \\
        --bias '{"248069": 3.0}' --u results/fin_e2_direction.pt --mode untied

FINAL_PLAN.md E2 / M-A3. The graders' client sends temperature, top_p, top_k,
min_p, penalties and seed explicitly, so generation_config.json cannot carry a
logit bias; Qwen3.5's head has no bias vector. What CAN change is the head's
row for a token v: logit_v = h . w_v (h = final-norm hidden state). Adding
b * u to that row shifts logit_v by b * (h . u). With u the least-squares
solution of H u = 1 over real hidden states, h . u ~ 1 at every position, i.e.
approximately a constant bias b. `direction` fits u and reports how constant
h . u really is - over all positions and over the positions where v is a
sampler candidate (in base's top 20), which are the only ones where a bias
changes anything.

The head is TIED to the input embedding. Two ways to edit:
  untied  config tie_word_embeddings=false and a separate lm_head.weight = the
          embedding with the edited rows. Input side untouched. In a submission
          decompress.py would write it (a few rows of side data); whether the
          graders' vLLM 0.22 loads an untied Qwen3.5 is what the E2 notebook tests.
  tied    edit the shared rows: the token's INPUT embedding moves by b * u too.
          `direction` reports |b u| / |w_v| so that side effect can be judged.
Shipping either needs a TA answer first (MIDTERM.md section 7 Q4).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
EMBED_SUFFIX = "embed_tokens.weight"


# ------------------------------------------------------------------ direction
@torch.no_grad()
def hidden_states(model, prep: dict, n_seqs: int, seq_len: int, device: str,
                  max_rows: int = 200_000, seed: int = 0) -> torch.Tensor:
    """Final-norm hidden states at completion positions (what the head sees)."""
    import proxy_kl as P

    hs = []
    for s in prep["seqs"][:n_seqs]:
        ids, start = s["ids"], s["start"]
        cut = max(0, len(ids) - seq_len)
        h = P.hidden(model, ids[cut:], device)
        hs.append(h[max(0, start - cut - 1):-1].float())
    H = torch.cat(hs)
    if H.shape[0] > max_rows:
        g = torch.Generator(device="cpu").manual_seed(seed)
        H = H[torch.randperm(H.shape[0], generator=g)[:max_rows].to(H.device)]
    return H


def fit_direction(H: torch.Tensor, ridge: float = 1e-4) -> torch.Tensor:
    """u minimising ||H u - 1||^2 + ridge ||u||^2 (normal equations, fp64)."""
    A = H.double().T @ H.double()
    A += ridge * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(A, H.double().T @ torch.ones(H.shape[0], dtype=A.dtype, device=A.device)).float()


def stats(x: torch.Tensor) -> dict:
    x = x.float().flatten()
    if x.numel() == 0:
        return {"n": 0}
    q = torch.quantile(x[:1_000_000].cpu(), torch.tensor([0.05, 0.5, 0.95]))
    return {"n": int(x.numel()), "mean": float(x.mean()), "std": float(x.std()),
            "p05": float(q[0]), "p50": float(q[1]), "p95": float(q[2])}


@torch.no_grad()
def direction_report(H: torch.Tensor, W: torch.Tensor, u: torch.Tensor, tokens: list[int],
                     top_k: int = 20) -> dict:
    s = H @ u                                                     # shift per unit bias
    rep = {"all_positions": stats(s), "tokens": {}}
    for v in tokens:
        lv = H @ W[v].float()
        # Positions where v is a sampler candidate: inside base's top-k logits.
        kth = torch.cat([(H[i:i + 4096] @ W.float().T).topk(top_k, -1).values[:, -1]
                         for i in range(0, H.shape[0], 4096)])
        cand = lv >= kth
        rep["tokens"][str(v)] = {"candidate_share": float(cand.float().mean()),
                                 "shift_where_candidate": stats(s[cand]),
                                 "logit": stats(lv),
                                 "row_change_per_unit_bias": float(u.norm() / W[v].float().norm())}
    return rep


# ------------------------------------------------------------------ build
def _index(src: Path) -> dict:
    idx = src / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))
    from safetensors import safe_open

    with safe_open(str(src / "model.safetensors"), "pt") as f:
        return {"metadata": {}, "weight_map": {k: "model.safetensors" for k in f.keys()}}


def build(src: Path, out: Path, bias: dict[int, float], u: torch.Tensor | None, mode: str) -> dict:
    """Copy `src` to `out` with the head rows of `bias` moved by b * u."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    if bias and u is None:
        raise ValueError("a bias needs the direction u")
    out.mkdir(parents=True, exist_ok=True)
    index = _index(src)
    wm = index["weight_map"]
    ekey = next(k for k in wm if k.endswith(EMBED_SUFFIX) and "visual" not in k and "mtp" not in k)
    single = not (src / "model.safetensors.index.json").exists()
    for f in src.iterdir():
        if f.is_file() and f.name != "model.safetensors.index.json":
            # A lone model.safetensors would be loaded INSTEAD of the index; rename it.
            name = "model-base.safetensors" if single and f.name == "model.safetensors" else f.name
            shutil.copy2(f, out / name)
    if single:
        wm = {k: "model-base.safetensors" for k in wm}
    with safe_open(str(out / wm[ekey]), "pt") as f:
        E = f.get_tensor(ekey)
    head = E.clone().float()
    for v, b in bias.items():
        head[int(v)] += float(b) * u.float().cpu()
    head = head.to(E.dtype)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if mode == "untied":
        if "lm_head.weight" in wm:          # a second copy would make the loaded head ambiguous
            raise ValueError("source already stores lm_head.weight; untie it by hand")
        save_file({"lm_head.weight": head.contiguous()}, str(out / "lm_head.safetensors"),
                  metadata={"format": "pt"})
        wm = {**wm, "lm_head.weight": "lm_head.safetensors"}
        cfg["tie_word_embeddings"] = False
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"]["tie_word_embeddings"] = False
    elif mode == "tied":
        shard = wm[ekey]
        with safe_open(str(out / shard), "pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
            meta = f.metadata()
        tensors[ekey] = head
        save_file(tensors, str(out / shard), metadata=meta or {"format": "pt"})
    else:
        raise ValueError(mode)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": index.get("metadata", {}), "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8")
    return {"mode": mode, "embed_key": ekey, "edited_rows": {str(k): v for k, v in bias.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("direction")
    d.add_argument("--model", required=True)
    d.add_argument("--seqs", required=True)
    d.add_argument("--tokens", required=True, help="comma list of token ids to report on")
    d.add_argument("--n_seqs", type=int, default=24)
    d.add_argument("--seq_len", type=int, default=8192)
    d.add_argument("--out", required=True, help="writes <out>.pt (u) and <out>.json")
    d.add_argument("--device", default="cuda")
    d.add_argument("--u", default=None,
                   help="report on THIS u (a .pt, or a compressed artifact dir holding "
                        "__head_penalty__::u) instead of fitting one")
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--bias", default="{}", type=json.loads)
    b.add_argument("--u", default=None)
    b.add_argument("--mode", choices=("untied", "tied"), default="untied")
    a = ap.parse_args()

    if a.cmd == "direction":
        import proxy_kl as P

        torch.set_grad_enabled(False)
        prep = torch.load(a.seqs, weights_only=False)
        if isinstance(prep.get("seqs"), dict):
            prep = prep["seqs"]
        model = P.load_model(a.model, a.device)
        H = hidden_states(model, prep, a.n_seqs, a.seq_len, a.device)
        if a.u:
            up = Path(a.u)
            if up.is_dir():
                from safetensors import safe_open
                with safe_open(str(up / "model.safetensors"), "pt") as f:
                    u = f.get_tensor("__head_penalty__::u").float()
            else:
                u = torch.load(up, weights_only=False).float()
            u = u.to(H.device)
        else:
            u = fit_direction(H)
        # candidacy against the UNEDITED rows (= lm_head when tied)
        rep = direction_report(H, model.get_input_embeddings().weight, u, [int(t) for t in a.tokens.split(",")])
        rep["positions"] = int(H.shape[0])
        rep["u_source"] = a.u or "fitted here"
        # append, never with_suffix: run names hold dots (lr0.0002) that with_suffix would cut at
        base = a.out[:-3] if a.out.endswith(".pt") else a.out[:-5] if a.out.endswith(".json") else a.out
        torch.save(u.cpu(), base + ".pt")
        Path(base + ".json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=1))
    else:
        u = torch.load(a.u, weights_only=False) if a.u else None
        print(json.dumps(build(Path(a.src), Path(a.out), {int(k): v for k, v in a.bias.items()}, u, a.mode)))


if __name__ == "__main__":
    main()
