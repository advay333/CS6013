"""Layer-by-layer GPTQv2 driver: two activation streams instead of one.

GPTQ needs each Linear's input as the QUANTISED model sees it. GPTQv2 needs
that plus the input the ORIGINAL model sees, because the difference between
them is the accumulated error it is there to cancel. So this carries two
hidden-state streams down the stack:

    inps_q   hidden states in the model being quantised   (GPTQ's stream)
    inps_fp  hidden states in the untouched model         (new)

At layer 0 they are identical - nothing upstream has been quantised - so dXXT
is zero and layer 0 is plain GPTQ. They diverge from layer 1 onwards, and that
divergence is exactly the signal.

Per layer, three passes over the calibration batches instead of GPTQ's two:

    1. full-precision pass   layer(inps_fp) with ORIGINAL weights
                             -> captures x_fp per target, and inps_fp for the
                                next layer
    2. quantised-stream pass layer(inps_q) with ORIGINAL weights
                             -> captures x_q, accumulates H and dXXT
    3. propagation pass      layer(inps_q) with QUANTISED weights
                             -> inps_q for the next layer

Passes 1 and 2 are interleaved PER BATCH, not per layer: holding every batch's
x_fp for every target at once would be tens of gigabytes (down_proj alone is
128 x 4096 x 9216 floats). One batch's worth is held, then consumed.

Hybrid architectures pass DIFFERENT arguments to different layer types.
Qwen3.5 gives linear-attention layers a recurrent mask and full-attention
layers a causal mask. Replaying layer 0's arguments into a full-attention layer
drops its causal mask under eager attention (measured: 0.029 max abs output
difference on a tiny Qwen3.5), so arguments are captured once per layer type
and each layer replays those of its own type.

Copied from the gptq technique's driver rather than shared with it, so that
technique keeps working exactly as it did.
"""

from __future__ import annotations

import fnmatch
import gc
import time
import zlib

import torch
import torch.nn as nn

from ...codecs import ENCODERS, affine_int, affine_int_awq, rot_ecsq, ternary
from ...utils.contracts import EncodedEntry
from ...utils.config import DEFAULT_ERROR_CEILINGS
from ..common.recipe import ECSQ, KEEP, TERNARY, assign
from . import awq
from .gptqv2 import AsymmetricHessian, asymmetric_score, gptqv2_ecsq, gptqv2_quantize

_TYPE_ATTRS = ("layer_type", "block_type", "attention_type")


class _StopForward(Exception):
    """Raised to abort the forward pass once every layer type has been seen."""


def find_decoder_layers(model) -> tuple[nn.ModuleList, str]:
    """The decoder ModuleList and its dotted path, never the vision tower's."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and name.endswith("layers"):
            if "visual" in name or "vision" in name:
                continue
            score = (2 if "language_model" in name else 0, len(mod))
            if best is None or score > best[0]:
                best = (score, name, mod)
    if best is None:
        raise RuntimeError("could not find a decoder ModuleList in this model")
    _, name, mod = best
    return mod, name


def layer_type(layer: nn.Module) -> str:
    for attr in _TYPE_ATTRS:
        v = getattr(layer, attr, None)
        if isinstance(v, str):
            return v
    return "default"


def gptqv2_targets(model, recipe: dict, eligible) -> dict[str, tuple[int, str, object]]:
    """Every Linear weight inside a decoder layer that the recipe quantises.

    Returns {state_dict_key: (layer_index, module_name_in_layer, scheme)}.
    """
    layers, prefix = find_decoder_layers(model)
    eligible = set(eligible)
    out = {}
    for idx, layer in enumerate(layers):
        for mname, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            key = f"{prefix}.{idx}.{mname}.weight"
            scheme = assign(key, tuple(mod.weight.shape), recipe)
            if scheme.kind != KEEP and key in eligible:
                out[key] = (idx, mname, scheme)
    return out


@torch.no_grad()
def capture_inputs(model, layers, batches, device) -> tuple[list[torch.Tensor], dict]:
    """Per batch: the hidden states entering layer 0, and the keyword arguments
    each layer type receives. The forward stops at the first layer of the last
    type to appear, so only a few layers run."""
    types = [layer_type(l) for l in layers]
    first_of: dict[str, int] = {}
    for i, t in enumerate(types):
        first_of.setdefault(t, i)
    stop_at = max(first_of.values())

    hiddens: list[torch.Tensor] = []
    kwargs_by_type: dict[str, list[dict]] = {t: [] for t in first_of}
    current: dict = {}

    def make_hook(idx):
        def hook(mod, args, kwargs):
            kw = dict(kwargs)
            # Caches are stateful; replaying them would corrupt the run.
            kw.pop("past_key_value", None)
            kw.pop("past_key_values", None)
            kw["use_cache"] = False
            hidden = args[0] if args else kw.pop("hidden_states")
            if idx == 0:
                current["hidden"] = hidden.detach()
            current[types[idx]] = kw
            if idx == stop_at:
                raise _StopForward
        return hook

    handles = [layers[i].register_forward_pre_hook(make_hook(i), with_kwargs=True)
               for i in sorted(set(first_of.values()))]
    try:
        for b in batches:
            current.clear()
            try:
                model(b.to(device), use_cache=False)
            except _StopForward:
                pass
            missing = [t for t in first_of if t not in current] + \
                      ([] if "hidden" in current else ["hidden"])
            if missing:
                raise RuntimeError(f"calibration forward never reached {missing}")
            hiddens.append(current["hidden"])
            for t in first_of:
                kwargs_by_type[t].append(current[t])
    finally:
        for h in handles:
            h.remove()

    print(f"[gptqv2] captured {len(hiddens)} batches; layer types "
          + ", ".join(f"{t} (first at {i})" for t, i in first_of.items()))
    return hiddens, kwargs_by_type


def _forward(layer, hidden, kwargs):
    out = layer(hidden, **kwargs)
    return (out[0] if isinstance(out, tuple) else out).detach()


ECSQ_BITS_TOL = 0.02      # stop correcting the step once the code entropy is this close
ECSQ_MAX_PASSES = 3


@torch.no_grad()
def ecsq_candidates(key: str, W: torch.Tensor, H: torch.Tensor, dXXT, scheme, alpha: float,
                    blocksize: int, consider, info: dict) -> None:
    """rot_ecsq candidates for one target ("rtn" and "gptqv2"), handed to `consider`.

    Rotate (W' = W Q^T, H' = Q H Q^T, dXXT' = Q dXXT Q^T), pick the step whose
    RTN codes hit the recipe's bits per weight, run GPTQv2 on the rotated problem,
    and correct the step by the code-entropy miss (GPTQ's codes are wider than
    RTN's at the same step) until within ECSQ_BITS_TOL, at most ECSQ_MAX_PASSES
    passes. scheme.lam > 0 adds one rate-aware pass at the final step, with the
    code costs (-log2 p) of the previous pass; it lowers the rate below target.
    Both candidates are scored by the caller in the ORIGINAL basis on the decoded
    weight. No AWQ: the rotation is what handles the outlier channels here.
    """
    rows, cols = W.shape
    rot = rot_ecsq.Rotation(cols, seed=zlib.crc32(key.encode()), device=W.device)
    Wr, Hr = rot.weight(W), rot.square(H)
    Dr = rot.square(dXXT) if dXXT is not None else None
    mult, target = rot_ecsq.mult_for_bpw(Wr, scheme.bpw)
    steps = rot_ecsq.steps_for(Wr, mult)
    t, p = rot_ecsq.encode_codes(rot_ecsq.rtn_codes(Wr, steps), steps, rot, shape=W.shape)
    consider("rtn", rot_ecsq.NAME, t, p, rot_ecsq.dequantize(t, p).to(W.device))
    rec = {"target_code_bits": round(target, 4), "mult_rtn": round(mult, 5), "passes": []}

    rec["bytes"] = rot_ecsq.stored_bytes(t)          # the RTN candidate's, until GPTQ succeeds
    rec["bpw"] = round(8 * rec["bytes"] / W.numel(), 4)
    info["ecsq"] = rec
    try:
        codes = None
        for _ in range(ECSQ_MAX_PASSES):
            codes, steps = gptqv2_ecsq(Wr, Hr, Dr, mult, alpha=alpha, blocksize=blocksize)
            h = rot_ecsq.entropy_bits(codes)
            rec["passes"].append([round(mult, 5), round(h, 4)])
            if abs(h - target) <= ECSQ_BITS_TOL:
                break
            mult *= 2.0 ** (h - target)          # entropy ~ -log2(step) + const
        else:
            print(f"[gptqv2] WARNING {key}: code entropy {h:.4f} still off target "
                  f"{target:.4f} after {ECSQ_MAX_PASSES} passes")
        if scheme.lam > 0:
            vals, counts = torch.unique(codes.reshape(-1).long(), return_counts=True)
            pr = counts.double() / counts.sum()
            rate = {int(v): float(-torch.log2(q)) for v, q in zip(vals.tolist(), pr)}
            codes, steps = gptqv2_ecsq(Wr, Hr, Dr, mult, alpha=alpha, blocksize=blocksize,
                                       lam=scheme.lam, rate=rate)
            rec["passes"].append([round(mult, 5), round(rot_ecsq.entropy_bits(codes), 4), "rd"])
        t, p = rot_ecsq.encode_codes(codes, steps, rot, shape=W.shape)
    except Exception as exc:  # noqa: BLE001 - never lose a tensor: the RTN candidate stands
        info["gptqv2_exception"] = f"{type(exc).__name__}: {exc}"
        print(f"[gptqv2] WARNING {key}: ECSQ GPTQ failed ({info['gptqv2_exception']}); RTN kept")
        return
    rec["bytes"] = rot_ecsq.stored_bytes(t)
    rec["bpw"] = round(8 * rec["bytes"] / W.numel(), 4)
    consider("gptqv2", rot_ecsq.NAME, t, p, rot_ecsq.dequantize(t, p).to(W.device))


@torch.no_grad()
def quantize_sequential_v2(model, batches, targets: dict, device: str,
                           alpha: float, percdamp: float | None = None,
                           blocksize: int = 128, compare_v1: bool = True,
                           use_awq: bool = False, awq_grid: int = awq.DEFAULT_GRID,
                           awq_exclude: tuple = ()
                           ) -> tuple[dict[str, EncodedEntry], dict]:
    """GPTQv2 over every target. Returns ({key: EncodedEntry}, diagnostics).

    Target weights are replaced in place by their dequantised values, so later
    layers calibrate against the compressed model - while `inps_fp` keeps
    carrying what the original model would have produced.
    """
    layers, _ = find_decoder_layers(model)
    inps_q, kwargs_by_type = capture_inputs(model, layers, batches, device)
    # Layer 0 sees the same thing in both models: nothing upstream is quantised.
    inps_fp = [h.clone() for h in inps_q]

    by_layer: dict[int, dict[str, tuple[str, object]]] = {}
    for key, (idx, mname, scheme) in targets.items():
        by_layer.setdefault(idx, {})[mname] = (key, scheme)

    entries: dict[str, EncodedEntry] = {}
    diag: dict[str, dict] = {}
    t_start = time.time()
    ecsq_bytes = 0

    for idx, layer in enumerate(layers):
        t_layer = time.time()
        kws = kwargs_by_type[layer_type(layer)]
        layer_targets = by_layer.get(idx, {})
        modules = dict(layer.named_modules())
        next_fp: list[torch.Tensor] = []

        if layer_targets:
            accs = {m: AsymmetricHessian(modules[m].weight.shape[1], device)
                    for m in layer_targets}
            captured: dict[str, torch.Tensor] = {}
            mode = {"stream": "fp"}

            def hook(mod, inp, out, _m=None):
                x = inp[0].detach()
                if mode["stream"] == "fp":
                    captured[_m] = x
                else:
                    accs[_m].add(x, captured.pop(_m))

            handles = [modules[m].register_forward_hook(
                lambda mod, i, o, _m=m: hook(mod, i, o, _m)) for m in layer_targets]
            try:
                # Interleaved per batch: one batch's full-precision inputs are
                # held, consumed by the quantised-stream pass, then dropped.
                for h_fp, h_q, kw in zip(inps_fp, inps_q, kws):
                    mode["stream"] = "fp"
                    next_fp.append(_forward(layer, h_fp, kw))
                    mode["stream"] = "q"
                    layer(h_q, **kw)
                    if captured:
                        raise RuntimeError(
                            f"layer {idx}: {sorted(captured)} saw the full-precision "
                            f"pass but not the quantised one")
            finally:
                for hd in handles:
                    hd.remove()

            for mname, (key, scheme) in layer_targets.items():
                mod = modules[mname]
                W = mod.weight.data.to(device=device, dtype=torch.float32)
                acc = accs[mname]
                H, dXXT = acc.H, acc.dXXT

                # The referee judges every candidate on GPTQv2's OWN objective -
                # how far the output lands from the ORIGINAL model, not from
                # this layer's own full-precision output. Refereeing on
                # hessian_error would be refereeing on GPTQ's objective, which
                # GPTQv2 deliberately does not optimise: it scores worse there
                # while being better on what matters, so every GPTQv2 tensor
                # would be rejected. See asymmetric_score.
                #
                # Every candidate is scored in the ORIGINAL weight space: an AWQ
                # candidate is decoded (divided by its pre-scale) first, so all
                # of them are compared against the same W with the same H.
                def score(Q):
                    return asymmetric_score(W, Q, H, dXXT)

                info = {"asymmetry": float(dXXT.norm() / max(float(H.norm()), 1e-12)),
                        "chosen": None, "scores": {}}
                cands: dict[str, tuple] = {}

                # Validation-safety guard. AWQ redistributes error across input
                # channels, so an AWQ candidate can be better on the output while
                # WORSE in weight space - and validation's corruption tripwire
                # is measured in weight space. An AWQ candidate above
                # AWQ_GUARD_FRACTION of its width's ceiling is not eligible, so
                # AWQ can never make a run abort in validation after the full
                # GPU pass. Plain candidates are never guarded: plain GPTQv2
                # passed on the real 4B with wide margins (Submission01).
                # Ternary targets (10%): the same referee and GPTQv2 kernel on
                # the {-s, 0, +s} grid (codecs/ternary.py). No AWQ candidates:
                # its scale search runs on the integer grid, and a ternary
                # pre-scale would need its own codec.
                tern = scheme.kind == TERNARY
                plain = ternary if tern else affine_int
                grid = "ternary" if tern else "affine"
                _ceiling = DEFAULT_ERROR_CEILINGS.get("tern" if tern else f"int{scheme.bits}")
                _guard = None if _ceiling is None else awq.AWQ_GUARD_FRACTION * _ceiling
                _wnorm = max(float(W.norm()), 1e-12)

                def consider(label, codec, t, p, Q):
                    if label.endswith("+awq") and _guard is not None:
                        rel = float((Q.reshape(W.shape) - W).norm()) / _wnorm
                        if rel > _guard:
                            info.setdefault("awq_guard_rejected", {})[label] = round(rel, 6)
                            return
                    s_ = score(Q)
                    info["scores"][label] = s_
                    cands[label] = (s_, codec, t, p)

                awq_on = False
                if scheme.kind == ECSQ:
                    ecsq_candidates(key, W, H, dXXT, scheme, alpha, blocksize, consider, info)
                else:
                    # Plain RTN - the original referee.
                    if tern:
                        _t, _p = ternary.encode_rtn(W, scheme.group_size)
                    else:
                        _t, _p = affine_int.encode_rtn(W, scheme.bits, scheme.group_size)
                    consider("rtn", plain.NAME, _t, _p, plain.dequantize(_t, _p).to(device))

                    # Plain GPTQv2 - with use_awq off, this is the whole technique;
                    # with it on, this is exactly what Submission01 would have
                    # chosen, so keeping it as a candidate means AWQ can never make
                    # a tensor worse on the objective than the no-AWQ answer.
                    try:
                        _t, _p = gptqv2_quantize(W, H, dXXT, scheme.bits, scheme.group_size,
                                                 alpha=alpha, percdamp=percdamp,
                                                 blocksize=blocksize, grid=grid)
                        consider("gptqv2", plain.NAME, _t, _p, plain.dequantize(_t, _p).to(device))
                    except Exception as exc:  # noqa: BLE001 - never lose a tensor to this
                        info["gptqv2_exception"] = f"{type(exc).__name__}: {exc}"

                    if compare_v1:
                        # Same Hessian, same stream, alpha off: an exact like-for-like
                        # reading of what the asymmetry term is worth. Diagnostic only
                        # - never eligible to be chosen.
                        try:
                            _t, _p = gptqv2_quantize(W, H, None, scheme.bits, scheme.group_size,
                                                     alpha=0.0, percdamp=percdamp,
                                                     blocksize=blocksize, grid=grid)
                            info["gptq_score"] = score(plain.dequantize(_t, _p).to(device))
                        except Exception as exc:  # noqa: BLE001 - diagnostic only
                            info["gptq_v1_exception"] = f"{type(exc).__name__}: {exc}"

                    awq_on = (use_awq and not tern
                              and not any(fnmatch.fnmatch(key, pat) for pat in awq_exclude))
                    if awq_on:
                        found = awq.search(W, H, dXXT, acc.absmean, scheme.bits,
                                           scheme.group_size, n_grid=awq_grid)
                        info["awq_alpha"] = found["alpha"]
                        s = found["s"]
                        # alpha = 0 is s = 1 exactly: the plain candidates already
                        # cover it, so only a genuinely non-trivial s adds any.
                        if found["alpha"] > 0:
                            _t, _p = affine_int_awq.encode_rtn(W, s, scheme.bits,
                                                               scheme.group_size)
                            consider("rtn+awq", affine_int_awq.NAME, _t, _p,
                                     affine_int_awq.dequantize(_t, _p).to(device))
                            try:
                                Hs, Ds = awq.transform(H, dXXT, s)
                                _t, _p = gptqv2_quantize(W * s[None, :], Hs, Ds, scheme.bits,
                                                         scheme.group_size, alpha=alpha,
                                                         percdamp=percdamp, blocksize=blocksize)
                                del Hs, Ds
                                _t, _p = affine_int_awq.wrap(_t, _p, s)
                                consider("gptqv2+awq", affine_int_awq.NAME, _t, _p,
                                         affine_int_awq.dequantize(_t, _p).to(device))
                            except Exception as exc:  # noqa: BLE001 - never lose a tensor
                                info["gptqv2_awq_exception"] = f"{type(exc).__name__}: {exc}"

                produced_by = min(cands, key=lambda k: cands[k][0])
                _, codec, t, p = cands[produced_by]
                info["chosen"] = produced_by
                # Flat keys kept for apply.py's summary and the notebook report.
                info["rtn_score"] = info["scores"]["rtn"]
                info["gptqv2_score"] = info["scores"].get("gptqv2")
                entries[key] = EncodedEntry(codec, t, p, produced_by)
                diag[key] = info
                dec = ENCODERS[codec]
                mod.weight.data = dec.dequantize(t, p).to(device=mod.weight.device,
                                                          dtype=mod.weight.dtype)
                acc.free()
                del cands

                # Scores share a dropped W-independent constant, so report
                # DIFFERENCES. A ratio of two asymmetric scores is meaningless
                # and can be negative; a difference is exactly what is optimised.
                sc = info["scores"]
                parts = [f"{scheme.label():<10}", f"{produced_by:<11}"]
                if "gptqv2" in sc:
                    parts.append(f"v2-rtn={sc['gptqv2'] - sc['rtn']:+.4f}")
                if awq_on:
                    parts.append(f"a={info['awq_alpha']:.2f}")
                    best_awq = min((sc[k] for k in ("rtn+awq", "gptqv2+awq") if k in sc),
                                   default=None)
                    if best_awq is not None and "gptqv2" in sc:
                        parts.append(f"awq-plain={best_awq - sc['gptqv2']:+.4f}")
                if info.get("gptq_score") is not None and "gptqv2" in sc:
                    parts.append(f"v2-v1={sc['gptqv2'] - info['gptq_score']:+.4f}")
                if "ecsq" in info:
                    ecsq_bytes += info["ecsq"]["bytes"]
                    parts.append(f"bpw={info['ecsq']['bpw']:.3f} (target {scheme.bpw:g}, "
                                 f"passes {len(info['ecsq']['passes'])})  "
                                 f"ecsq total {ecsq_bytes / 2 ** 20:.1f} MiB")
                parts.append(f"asym={info['asymmetry']:.4f}")
                print(f"[gptqv2] layer {idx:>2} {mname:<28} " + "  ".join(parts))
            del accs
        else:
            # No targets here, but both streams still have to pass through.
            next_fp = [_forward(layer, h, kw) for h, kw in zip(inps_fp, kws)]

        # Outputs of the QUANTISED layer feed the next one's quantised stream;
        # next_fp already holds what the ORIGINAL layer produced.
        inps_q = [_forward(layer, h, kw) for h, kw in zip(inps_q, kws)]
        inps_fp = next_fp
        del next_fp
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        done = time.time() - t_start
        eta = done / (idx + 1) * (len(layers) - idx - 1)
        print(f"[gptqv2] layer {idx:>2}/{len(layers) - 1} done in {time.time() - t_layer:6.1f}s  "
              f"elapsed {done / 60:6.1f} min  eta {eta / 60:6.1f} min")

    return entries, diag
