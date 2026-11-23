#!/usr/bin/env python3
"""Fine-tune Qwen3.5-4B on one MoLab GPU: LoRA or full, SFT / top-K KL / both.

    # SFT with LoRA on selected traces (training/build_sft.py output)
    python training/train.py --model <base dir> --seqs results/sft.pt \\
        --mode lora --lora_rank 32 --loss sft --out_dir artifacts/train/<run> \\
        --run <run> --resume

    # KL to a cached teacher (evaluation/proxy_kl.py `base` cache; its own seqs)
    python training/train.py --model <student dir> --teacher artifacts/teacher.pt \\
        --loss kl ...

    # E4 benchmark: synthetic sequences of exactly L tokens, no data needed
    python training/train.py --model <base dir> --mode lora --bench_len 16384 \\
        --bench_steps 6 --bench_out results/fin_e4_bench.json --bench_name lora_r32_16k

FINAL_PLAN.md P0.7 (harness) and E4 (feasibility). Design:
  * Data is the proxy's `prepare` format: {key, qid, ids, start}; the loss covers
    completion tokens only (positions start-1 .. T-2 predicting ids[start:]),
    exactly the positions the proxy's teacher cache stores, so KL training
    reuses that cache unchanged (top-K log-probs + one tail bucket; the loss is
    the proxy's KL(teacher || student) formula).
  * The tied 248K-row head is never materialised for a whole sequence: logits
    and the loss are computed in chunks of --chunk positions under activation
    checkpointing, so memory stays flat in sequence length (16-32K).
  * --mode lora: our own LoRA (no peft dependency) on the chosen linear families
    of the text stack; B = 0 at init, so step 0 is the base model exactly.
    --mode full: every parameter of the text decoder layers (embedding/head and
    the vision tower stay frozen), fp32 master weights under bf16 autocast by
    default (pure-bf16 AdamW loses updates below ~0.4% of a weight).
    --qat_bits B (full mode): straight-through fake quantisation of the chosen
    families with our affine int codec's exact rule (compression/codecs/
    affine_int.py group_params), so training sees the rounding it will get.
  * Steps are formed by filling --tokens_per_step tokens (gradient accumulation
    over whole sequences, batch 1 each); the loss is the token-weighted mean over
    the step. --close_window N --close_weight w up-weights the N completion
    tokens before and including `</think>` (M-A5).
  * Resumable: a checkpoint (trainable tensors, optimizer, step) every
    --save_every steps, atomically; pushed to a private HF repo with --hub_repo;
    --resume continues from the local or the hub copy. Data order is a pure
    function of (--seed, epoch), so a resumed run sees exactly the steps it
    would have. --stop_after / --time_limit_min end a session early with a
    checkpoint, without changing the LR schedule.
  * Output: <out_dir>/final/{trainable.safetensors, train_config.json} -> merge
    into a full checkpoint with training/merge.py; <out_dir>/log.jsonl per step.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Submission copy of the repo's training/train.py: the only change is this import, which
# took the same two functions from evaluation/proxy_kl.py (now teacher.py, next to this file).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher import load_model, text_model  # noqa: E402  (same loader as the teacher pass)

# Linear families of the text stack, by module-name suffix. in_proj_a / in_proj_b
# (tiny, kept at full precision by every recipe) are left out.
FAMILIES = {
    "mlp": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
    "attn": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    "gdn": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
}
# Arguments that must match when resuming (anything else may change).
RESUME_KEYS = ("mode", "loss", "families", "lora_rank", "lora_alpha", "qat_bits", "qat_group",
               "full_master", "lr", "min_lr_ratio", "warmup", "tokens_per_step", "epochs",
               "max_steps", "seed", "max_len", "long", "sft_weight", "kl_weight",
               "close_window", "close_weight", "recover_lora_rank", "recover_norms", "recover_extra")
SCALE_FLOOR = 1e-8


# ------------------------------------------------------------------ modules
class LoRALinear(nn.Module):
    """y = base(x) + scale * (x A^T) B^T; A, B in fp32 (optimizer precision),
    cast to the activation dtype at use."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        d = (x.to(y.dtype) @ self.lora_A.to(y.dtype).T) @ self.lora_B.to(y.dtype).T
        return y + d * self.scale


def fake_quant(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Our affine int RTN rule (affine_int.group_params + encode_rtn), dequantised:
    per-group range clamped to include 0, fp16 scale, integer zero point."""
    out, inn = w.shape
    if inn % group:
        raise ValueError(f"in_features {inn} not divisible by qat group {group}")
    qmax = (1 << bits) - 1
    g = w.detach().float().reshape(out, inn // group, group)
    lo = g.amin(-1, keepdim=True).clamp(max=0.0)
    hi = g.amax(-1, keepdim=True).clamp(min=0.0)
    scale = ((hi - lo) / qmax).clamp(min=SCALE_FLOOR).to(torch.float16).float()
    zero = torch.round(-lo / scale).clamp(0, qmax)
    q = (torch.round(g / scale + zero).clamp(0, qmax) - zero) * scale
    return q.reshape(out, inn)


class QATLinear(nn.Module):
    """Forward with the fake-quantised weight, backward straight through to the
    latent weight (STE)."""

    def __init__(self, base: nn.Linear, bits: int, group: int):
        super().__init__()
        self.base, self.bits, self.group = base, bits, group

    def forward(self, x):
        w = self.base.weight
        wq = w + (fake_quant(w, self.bits, self.group).to(w.dtype) - w).detach()
        return F.linear(x, wq.to(x.dtype), self.base.bias)   # autocast recasts to bf16


class RowScaleLinear(nn.Module):
    """--mode recover: y = g * base(x) [+ scale * (x A^T) B^T], g [out] fp32, init 1.

    For a rot_ecsq weight W = diag(step) C Q (codes C, rotation Q acting on the INPUT
    axis), g on the output rows is exactly a new per-row step: step' = step * g. So the
    trained g goes back into the artifact's fp16 `steps` field at zero extra bytes
    (tools/apply_recovery.py). The optional LoRA is measured, not shipped, for now."""

    def __init__(self, base: nn.Linear, lora_rank: int = 0, lora_alpha: float = 0.0):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.row_scale = nn.Parameter(torch.ones(base.out_features, device=dev, dtype=torch.float32))
        self.r = lora_rank
        if lora_rank:
            self.scale = lora_alpha / lora_rank
            self.lora_A = nn.Parameter(torch.empty(lora_rank, base.in_features, device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, lora_rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        y = y * self.row_scale.to(y.dtype)
        if self.r:
            y = y + ((x.to(y.dtype) @ self.lora_A.to(y.dtype).T) @ self.lora_B.to(y.dtype).T) * self.scale
        return y


def norm_params(model) -> list[tuple[str, nn.Parameter]]:
    """The text stack's norm weights (every `*norm.weight` in the decoder layers + the final
    norm): stored raw in every artifact, so retraining them costs no bytes."""
    tm = text_model(model)
    prefix = next(n for n, m in model.named_modules() if m is tm) + "."
    return [(n, p) for n, p in model.named_parameters()
            if n.startswith(prefix) and n.endswith("norm.weight")
            and (n.startswith(prefix + "layers.") or n == prefix + "norm.weight")]


# Small DeltaNet tensors every recipe keeps unquantised (stored raw): free to retrain.
EXTRA_SUFFIXES = (".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight",
                  ".linear_attn.conv1d.weight", ".linear_attn.dt_bias", ".linear_attn.A_log")


def extra_params(model) -> list[tuple[str, nn.Parameter]]:
    tm = text_model(model)
    prefix = next(n for n, m in model.named_modules() if m is tm) + "."
    return [(n, p) for n, p in model.named_parameters()
            if n.startswith(prefix + "layers.") and n.endswith(EXTRA_SUFFIXES)]


def named_targets(model, families) -> list[tuple[str, nn.Linear]]:
    suffixes = tuple(s for f in families for s in FAMILIES[f])
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and ".layers." in n and n.endswith(suffixes)
            and "visual" not in n and not n.startswith("mtp")]


def replace_module(model, name: str, new: nn.Module) -> None:
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, new)


def setup_trainable(model, a) -> dict[str, nn.Parameter]:
    """Freeze everything, then create / unfreeze what this run trains. Returns
    {save name: parameter}; save names are checkpoint keys (full) or
    `<module>.lora_A|B` (LoRA), fixed before any module is wrapped."""
    model.requires_grad_(False)
    out = {}
    if a.mode == "lora":
        for name, mod in named_targets(model, a.families):
            lo = LoRALinear(mod, a.lora_rank, a.lora_alpha)
            replace_module(model, name, lo)
            out[f"{name}.lora_A"], out[f"{name}.lora_B"] = lo.lora_A, lo.lora_B
        return dict(sorted(out.items()))
    if a.mode == "recover":
        for name, mod in named_targets(model, a.families):
            rs = RowScaleLinear(mod, a.recover_lora_rank, a.lora_alpha)
            replace_module(model, name, rs)
            out[f"{name}.row_scale"] = rs.row_scale
            if a.recover_lora_rank:
                out[f"{name}.lora_A"], out[f"{name}.lora_B"] = rs.lora_A, rs.lora_B
        if a.recover_norms or a.recover_extra:
            raw = (norm_params(model) if a.recover_norms else [])
            raw += extra_params(model) if a.recover_extra else []
            for n, p in raw:
                p.data = p.data.float()
                p.requires_grad_(True)
                out[n] = p
        return dict(sorted(out.items()))
    tm = text_model(model)
    prefix = next(n for n, m in model.named_modules() if m is tm) + "."
    for n, p in model.named_parameters():
        if n.startswith(prefix + "layers.") or n == prefix + "norm.weight":
            if a.full_master == "fp32":
                p.data = p.data.float()
            p.requires_grad_(True)
            out[n] = p
    if a.qat_bits:
        for name, mod in named_targets(model, a.families):
            replace_module(model, name, QATLinear(mod, a.qat_bits, a.qat_group))
    return dict(sorted(out.items()))


def kernel_report() -> dict:
    """Which Gated DeltaNet / conv kernels transformers will pick (it imports the
    `fla` and `causal_conv1d` packages if present, else a slow torch path)."""
    return {"fla": importlib.util.find_spec("fla") is not None,
            "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda, "transformers": __import__("transformers").__version__}


# ------------------------------------------------------------------ loss
def chunks(n: int, size: int):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


def _chunk_loss(hc, W, tgt, wt, tid, tlp, ttail, sft_w: float, kl_w: float):
    """Weighted sums over one chunk of positions: (objective, ce, kl)."""
    logits = (hc @ W.to(hc.dtype).T).float()
    lse = torch.logsumexp(logits, -1)
    ce = lse - logits.gather(1, tgt[:, None])[:, 0]
    obj = sft_w * ce if sft_w else torch.zeros_like(ce)
    kl = torch.zeros_like(ce)
    if tid is not None:
        lq_top = logits.gather(1, tid) - lse[:, None]
        q_tail = (1 - lq_top.exp().sum(-1)).clamp(min=1e-12)
        kl = (tlp.exp() * (tlp - lq_top)).sum(-1) + ttail.exp() * (ttail - q_tail.log())
        obj = obj + kl_w * kl
    return (wt * obj).sum(), (wt * ce).sum().detach(), (wt * kl).sum().detach()


def position_weights(ex: dict, n: int, a, think_end: int | None) -> torch.Tensor:
    w = torch.ones(n)
    if a.close_window and a.close_weight != 1.0 and think_end is not None:
        comp = ex["ids"][ex["start"]:ex["start"] + n]
        if think_end in comp:
            i = comp.index(think_end)
            w[max(0, i - a.close_window + 1): i + 1] = a.close_weight
    return w


def seq_loss(model, W, ex, teacher, a, device, amp, think_end, grad=True):
    """(objective sum, ce sum, kl sum, weight sum) for one sequence."""
    ids, start = ex["ids"], ex["start"]
    x = torch.tensor([ids], device=device)
    n = len(ids) - start
    with amp():
        h = text_model(model)(input_ids=x, use_cache=False).last_hidden_state[0]
    tgt = x[0, start:]
    wt = position_weights(ex, n, a, think_end).to(device)
    tot = torch.zeros((), device=device)
    ce_s = kl_s = 0.0
    for c in chunks(n, a.chunk):
        hc = h[start - 1 + c.start: start - 1 + c.stop]
        targs = (None, None, None)
        if teacher is not None:
            targs = (teacher["top_ids"][c].to(device).long(), teacher["top_lp"][c].to(device).float(),
                     teacher["tail_lp"][c].to(device).float())
        with amp():
            if grad:
                o, ce, kl = checkpoint(_chunk_loss, hc, W, tgt[c], wt[c], *targs,
                                       a.sft_weight, a.kl_weight, use_reentrant=False)
            else:
                o, ce, kl = _chunk_loss(hc, W, tgt[c], wt[c], *targs, a.sft_weight, a.kl_weight)
        tot = tot + o
        ce_s += float(ce)
        kl_s += float(kl)
    return tot, ce_s, kl_s, float(wt.sum())


# ------------------------------------------------------------------ data
def load_data(a):
    """-> (examples, teacher traces or None, special ids)."""
    teacher, special = None, None
    if a.teacher:
        cache = torch.load(a.teacher, weights_only=False)
        teacher, special = cache["traces"], cache["special"]
        seqs = cache["seqs"]["seqs"]
    if a.seqs:
        prep = torch.load(a.seqs, weights_only=False)
        seqs, special = prep["seqs"], prep.get("special", special)
    if not a.teacher and not a.seqs:
        raise SystemExit("--seqs or --teacher required (or --bench_len)")
    if "kl" in a.loss and teacher is None:
        raise SystemExit("--loss with kl needs --teacher")
    out = []
    for s in seqs:
        n = len(s["ids"]) - s["start"]
        if teacher is not None:
            if s["key"] not in teacher:
                raise SystemExit(f"{s['key']} missing from the teacher cache")
            if len(teacher[s["key"]]["top_ids"]) != n:
                raise SystemExit(f"{s['key']}: teacher has {len(teacher[s['key']]['top_ids'])} "
                                 f"positions, sequence has {n}")
        if len(s["ids"]) > a.max_len:
            if a.long == "drop":
                continue
            s = {**s, "ids": s["ids"][:a.max_len]}
        out.append(s)
    return out, teacher, special or {}


def teacher_for(teacher, ex):
    if teacher is None:
        return None
    t = teacher[ex["key"]]
    n = len(ex["ids"]) - ex["start"]
    return {k: t[k][:n] for k in ("top_ids", "top_lp", "tail_lp")}


def build_steps(lengths: list[int], tokens_per_step: int, seed: int, epoch: int) -> list[list[int]]:
    order = list(range(len(lengths)))
    random.Random(seed * 1000 + epoch).shuffle(order)
    steps, cur, n = [], [], 0
    for i in order:
        cur.append(i)
        n += lengths[i]
        if n >= tokens_per_step:
            steps.append(cur)
            cur, n = [], 0
    if cur:
        steps.append(cur)
    return steps


def synthetic_data(a, vocab: int, k: int = 64):
    """--bench_len: random sequences of exactly L tokens (speed and memory do not
    depend on token values) and, for KL, a random normalised top-K teacher."""
    g = torch.Generator().manual_seed(a.seed)
    exs, teacher = [], {}
    start = min(256, a.bench_len // 2)
    for i in range(a.bench_steps):
        ids = torch.randint(0, min(vocab, 150000), (a.bench_len,), generator=g).tolist()
        exs.append({"key": f"bench#{i}", "qid": "bench", "ids": ids, "start": start})
        n = a.bench_len - start
        lp = torch.log_softmax(torch.randn(n, k + 1, generator=g), -1)
        teacher[f"bench#{i}"] = {"top_ids": torch.randint(0, vocab, (n, k), generator=g).int(),
                                 "top_lp": lp[:, :k].contiguous(), "tail_lp": lp[:, k].contiguous()}
    return exs, (teacher if "kl" in a.loss else None), {}


# ------------------------------------------------------------------ checkpoints
def lr_at(step: int, total: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = (step - a.warmup) / max(1, total - a.warmup)
    return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def save_tensors(path: Path, trainable: dict) -> None:
    from safetensors.torch import save_file

    save_file({k: v.detach().cpu().contiguous() for k, v in trainable.items()}, str(path))


def train_config(a) -> dict:
    return {"mode": a.mode, "families": a.families, "lora_rank": a.lora_rank,
            "recover_lora_rank": getattr(a, "recover_lora_rank", 0),
            "recover_norms": getattr(a, "recover_norms", True),
            "recover_extra": getattr(a, "recover_extra", False),
            "lora_alpha": a.lora_alpha, "qat_bits": a.qat_bits, "qat_group": a.qat_group,
            "base_model": a.model, "loss": a.loss, "run": a.run}


def save_ckpt(out_dir: Path, step: int, trainable: dict, opt, a, hub) -> None:
    tmp, ck, old = out_dir / "ckpt.tmp", out_dir / "ckpt", out_dir / "ckpt.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_tensors(tmp / "trainable.safetensors", trainable)
    torch.save(opt.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps({"step": step, "args": vars(a),
                                                "train_config": train_config(a)}, indent=1))
    shutil.rmtree(old, ignore_errors=True)
    if ck.exists():
        ck.rename(old)
    tmp.rename(ck)
    shutil.rmtree(old, ignore_errors=True)
    print(f"[train] checkpoint step {step} -> {ck}", flush=True)
    if hub:
        hub(ck, f"{a.run}/ckpt", f"{a.run} step {step}")


def find_ckpt(out_dir: Path, a) -> Path | None:
    ck = out_dir / "ckpt"
    if (ck / "state.json").exists():
        return ck
    if a.hub_repo:
        try:
            from huggingface_hub import snapshot_download

            d = Path(snapshot_download(a.hub_repo, allow_patterns=[f"{a.run}/ckpt/*"],
                                       local_dir=str(out_dir / "_hub")))
            if (d / a.run / "ckpt" / "state.json").exists():
                return d / a.run / "ckpt"
        except Exception as e:                       # repo or run not there yet
            print(f"[train] no hub checkpoint ({type(e).__name__}: {e})")
    return None


def make_hub(a):
    if not a.hub_repo:
        return None
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.hub_repo, private=True, exist_ok=True, repo_type="model")

    def push(folder: Path, path_in_repo: str, msg: str):
        try:
            api.upload_folder(repo_id=a.hub_repo, folder_path=str(folder), path_in_repo=path_in_repo,
                              repo_type="model", commit_message=msg)
            print(f"[train] pushed {folder.name} -> {a.hub_repo}/{path_in_repo}", flush=True)
        except Exception as e:                       # never kill a run over an upload
            print(f"[train] WARNING hub push failed: {type(e).__name__}: {e}", flush=True)
    return push


# ------------------------------------------------------------------ main loop
def run(a) -> dict:
    device = a.device
    torch.manual_seed(a.seed)
    model = load_model(a.model, device)
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None:
            cfg.use_cache = False
    trainable = setup_trainable(model, a)
    model.train()
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    W = model.lm_head.weight
    n_train = sum(p.numel() for p in trainable.values())
    amp = ((lambda: torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16))
           if (a.mode == "full" and a.full_master == "fp32") or a.mode == "recover"
           else contextlib.nullcontext)

    if a.bench_len:
        exs, teacher, special = synthetic_data(a, W.shape[0])
    else:
        exs, teacher, special = load_data(a)
    think_end = special.get("think_end")
    lengths = [len(e["ids"]) for e in exs]
    tps = a.bench_len if a.bench_len else a.tokens_per_step
    steps_per_epoch = len(build_steps(lengths, tps, a.seed, 0))
    total = a.bench_steps if a.bench_len else (
        min(a.epochs * steps_per_epoch, a.max_steps) if a.max_steps else a.epochs * steps_per_epoch)

    params = list(trainable.values())
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=a.weight_decay,
                            fused=torch.device(device).type == "cuda")
    out_dir = Path(a.out_dir) if a.out_dir else None
    hub = make_hub(a) if out_dir else None
    start_step = 0
    if a.resume and out_dir:
        ck = find_ckpt(out_dir, a)
        if ck is not None:
            st = json.loads((ck / "state.json").read_text())
            # a key the checkpoint predates (added later) counts as its default: no mismatch
            bad = {k: (st["args"].get(k), getattr(a, k)) for k in RESUME_KEYS
                   if st["args"].get(k, getattr(a, k)) != getattr(a, k)}
            if bad:
                raise SystemExit(f"--resume: arguments differ from the checkpoint: {bad}")
            from safetensors.torch import load_file

            saved = load_file(str(ck / "trainable.safetensors"))
            with torch.no_grad():
                for k, p in trainable.items():
                    p.copy_(saved[k].to(p.device, p.dtype))
            opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location=device,
                                           weights_only=False))
            start_step = st["step"]
            print(f"[train] resumed from {ck} at step {start_step}/{total}", flush=True)

    info = {"kernels": kernel_report(), "trainable_params": n_train, "examples": len(exs),
            "tokens": sum(lengths), "steps_per_epoch": steps_per_epoch, "total_steps": total,
            "start_step": start_step}
    print("[train] " + json.dumps(info), flush=True)
    log = None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run_info.json").write_text(json.dumps({**info, "args": vars(a)}, indent=1))
        log = (out_dir / "log.jsonl").open("a")

    eval_exs = []
    if a.eval_seqs:
        eval_exs = torch.load(a.eval_seqs, weights_only=False)["seqs"]   # no length cap: no grad

    def evaluate():
        model.eval()
        ce = wsum = 0.0
        with torch.no_grad():
            for e in eval_exs:
                _, c, _, w = seq_loss(model, W, e, None, a, device, amp, think_end, grad=False)
                ce, wsum = ce + c, wsum + w
        model.train()
        return ce / max(wsum, 1)

    t_session, done_this_session, cache_e, step_times, peak = time.time(), 0, {}, [], 0.0
    hist = []
    if eval_exs and start_step == 0:                 # the untrained model, for reference
        rec = {"step": 0, "eval_ce": round(evaluate(), 5)}
        print("[train] " + json.dumps(rec), flush=True)
        if log:
            log.write(json.dumps(rec) + "\n")
    for step in range(start_step, total):
        epoch, j = divmod(step, steps_per_epoch)
        if epoch not in cache_e:
            cache_e = {epoch: build_steps(lengths, tps, a.seed, epoch)}
        batch = [step % len(exs)] if a.bench_len else cache_e[epoch][j]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        norm = sum(float(position_weights(exs[i], len(exs[i]["ids"]) - exs[i]["start"], a,
                                          think_end).sum()) for i in batch)
        opt.zero_grad(set_to_none=True)
        lr = lr_at(step, total, a)
        for gp in opt.param_groups:
            gp["lr"] = lr
        o_s = ce_s = kl_s = 0.0
        try:
            for i in batch:
                o, ce, kl, _ = seq_loss(model, W, exs[i], teacher_for(teacher, exs[i]), a, device,
                                        amp, think_end)
                (o / norm).backward()
                o_s, ce_s, kl_s = o_s + float(o), ce_s + ce, kl_s + kl
            gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            opt.step()
        except torch.cuda.OutOfMemoryError as e:
            if not a.bench_len:
                raise
            info.update(oom=True, error=str(e).splitlines()[0])
            break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 30)
        dt = time.time() - t0
        toks = sum(lengths[i] for i in batch)
        step_times.append((dt, toks))
        rec = {"step": step + 1, "epoch": epoch, "loss": o_s / norm, "ce": ce_s / norm,
               "kl": kl_s / norm, "tokens": toks, "sec": round(dt, 2), "tok_s": round(toks / dt),
               "lr": lr, "grad_norm": round(gn, 4),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
               if torch.cuda.is_available() else None}
        if eval_exs and a.eval_every and ((step + 1) % a.eval_every == 0 or step + 1 == total):
            rec["eval_ce"] = round(evaluate(), 5)
        hist.append(rec)
        print("[train] " + json.dumps(rec), flush=True)
        if log:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        done_this_session += 1
        last = step + 1 == total
        stop = ((a.stop_after and done_this_session >= a.stop_after)
                or (a.time_limit_min and time.time() - t_session > a.time_limit_min * 60))
        if out_dir and not a.bench_len and (last or stop or (a.save_every and (step + 1) % a.save_every == 0)):
            save_ckpt(out_dir, step + 1, trainable, opt, a, hub)
        if stop and not last:
            print(f"[train] stopping this session after step {step + 1} (resume with --resume)")
            info["stopped_at"] = step + 1
            break
    else:
        if out_dir and not a.bench_len:
            fin = out_dir / "final"
            fin.mkdir(parents=True, exist_ok=True)
            save_tensors(fin / "trainable.safetensors", trainable)
            (fin / "train_config.json").write_text(json.dumps(train_config(a), indent=1))
            print(f"[train] final -> {fin}", flush=True)
            if hub:
                hub(fin, f"{a.run}/final", f"{a.run} final")
            info["final"] = str(fin)

    if step_times:
        warm = step_times[a.bench_warmup:] if a.bench_len and len(step_times) > a.bench_warmup \
            else step_times
        info["tok_s"] = round(sum(t for _, t in warm) / sum(d for d, _ in warm))
        info["hours_per_10M_tokens"] = round(1e7 / info["tok_s"] / 3600, 2)
    info["peak_gib"] = round(peak, 2) if torch.cuda.is_available() else None
    info["history"] = hist
    if log:
        log.close()
    return info


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqs", default=None)
    ap.add_argument("--teacher", default=None, help="proxy_kl.py base cache")
    ap.add_argument("--eval_seqs", default=None, help="held-out seqs for teacher-forced CE")
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--loss", choices=("sft", "kl", "sft+kl"), default="sft")
    ap.add_argument("--sft_weight", type=float, default=None)
    ap.add_argument("--kl_weight", type=float, default=None)
    ap.add_argument("--mode", choices=("lora", "full", "recover"), default="lora")
    ap.add_argument("--families", nargs="+", choices=sorted(FAMILIES), default=sorted(FAMILIES))
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=float, default=None, help="default 2 x rank")
    ap.add_argument("--recover_lora_rank", type=int, default=0,
                    help="--mode recover: also a LoRA of this rank (measured; not shippable yet)")
    ap.add_argument("--recover_extra", action="store_true",
                    help="--mode recover: also the raw DeltaNet tensors (in_proj_a/b, conv1d, dt_bias, A_log)")
    ap.add_argument("--no_recover_norms", dest="recover_norms", action="store_false",
                    help="--mode recover: keep the norm weights frozen")
    ap.add_argument("--qat_bits", type=int, default=0)
    ap.add_argument("--qat_group", type=int, default=128)
    ap.add_argument("--full_master", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 lora, 1e-5 full")
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--tokens_per_step", type=int, default=131072)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=17000)
    ap.add_argument("--long", choices=("drop", "crop"), default="drop")
    ap.add_argument("--close_window", type=int, default=0)
    ap.add_argument("--close_weight", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--run", default="run")
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--hub_repo", default=None, help="private HF model repo for checkpoints")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop_after", type=int, default=0, help="end this session after N steps")
    ap.add_argument("--time_limit_min", type=float, default=0)
    ap.add_argument("--bench_len", type=int, default=0)
    ap.add_argument("--bench_steps", type=int, default=6)
    ap.add_argument("--bench_warmup", type=int, default=2)
    ap.add_argument("--bench_out", default=None)
    ap.add_argument("--bench_name", default=None)
    a = ap.parse_args(argv)
    a.lora_alpha = a.lora_alpha if a.lora_alpha is not None else 2.0 * (
        a.recover_lora_rank if a.mode == "recover" else a.lora_rank)
    a.lr = a.lr if a.lr is not None else {"lora": 1e-4, "full": 1e-5, "recover": 3e-4}[a.mode]
    a.sft_weight = a.sft_weight if a.sft_weight is not None else (0.0 if a.loss == "kl" else 1.0)
    a.kl_weight = a.kl_weight if a.kl_weight is not None else (0.0 if a.loss == "sft" else 1.0)
    if a.qat_bits and a.mode != "full":
        raise SystemExit("--qat_bits needs --mode full (it trains the latent weights)")
    return a


def main() -> None:
    a = parse()
    info = run(a)
    if a.bench_out:
        p = Path(a.bench_out)
        allb = json.loads(p.read_text()) if p.exists() else {}
        name = a.bench_name or f"{a.mode}_{a.bench_len}"
        allb[name] = {k: v for k, v in info.items() if k != "history"} | {
            "mode": a.mode, "loss": a.loss, "len": a.bench_len, "lora_rank": a.lora_rank,
            "qat_bits": a.qat_bits, "families": a.families, "full_master": a.full_master,
            "step_sec": [h["sec"] for h in info["history"]]}
        p.write_text(json.dumps(allb, indent=1))
        print(f"[bench] {name}: " + json.dumps(allb[name]))


if __name__ == "__main__":
    main()
