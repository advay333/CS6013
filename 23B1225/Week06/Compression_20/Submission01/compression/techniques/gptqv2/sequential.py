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

import gc
import time

import torch
import torch.nn as nn

from ...codecs import affine_int
from ...utils.contracts import EncodedEntry
from ..common.recipe import KEEP, assign
from .gptqv2 import (AsymmetricHessian, asymmetric_score, gptqv2_quantize,
                     hessian_error)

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


@torch.no_grad()
def quantize_sequential_v2(model, batches, targets: dict, device: str,
                           alpha: float, percdamp: float | None = None,
                           blocksize: int = 128, compare_v1: bool = True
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

                # RTN is the referee, judged on GPTQv2's OWN objective - how far
                # the output lands from the ORIGINAL model, not from this
                # layer's own full-precision output. Refereeing on
                # hessian_error would be refereeing on GPTQ's objective, which
                # GPTQv2 deliberately does not optimise: it scores worse there
                # while being better on what matters, so every GPTQv2 tensor
                # would be rejected. See asymmetric_score.
                def score(Q):
                    return asymmetric_score(W, Q, H, dXXT)

                rtn_t, rtn_p = affine_int.encode_rtn(W, scheme.bits, scheme.group_size)
                rtn_Q = affine_int.dequantize(rtn_t, rtn_p).to(device)
                rtn_s = score(rtn_Q)
                chosen = ("rtn", rtn_t, rtn_p)
                info = {"rtn_score": rtn_s,
                        "rtn_hessian_error": hessian_error(W, rtn_Q, H),
                        "gptqv2_score": None, "gptq_score": None,
                        "gptqv2_hessian_error": None, "chosen": "rtn",
                        "asymmetry": float(dXXT.norm() / max(float(H.norm()), 1e-12))}
                del rtn_Q

                if compare_v1:
                    # Same Hessian, same stream, alpha off: an exact like-for-like
                    # reading of what the asymmetry term is worth on this tensor.
                    try:
                        v1_t, v1_p = gptqv2_quantize(W, H, None, scheme.bits,
                                                     scheme.group_size, alpha=0.0,
                                                     percdamp=percdamp, blocksize=blocksize)
                        v1_Q = affine_int.dequantize(v1_t, v1_p).to(device)
                        info["gptq_score"] = score(v1_Q)
                        info["gptq_hessian_error"] = hessian_error(W, v1_Q, H)
                        del v1_Q
                    except Exception as exc:  # noqa: BLE001 - diagnostic only
                        info["gptq_v1_exception"] = f"{type(exc).__name__}: {exc}"

                try:
                    g_t, g_p = gptqv2_quantize(W, H, dXXT, scheme.bits, scheme.group_size,
                                               alpha=alpha, percdamp=percdamp,
                                               blocksize=blocksize)
                    g_Q = affine_int.dequantize(g_t, g_p).to(device)
                    g_s = score(g_Q)
                    info["gptqv2_score"] = g_s
                    info["gptqv2_hessian_error"] = hessian_error(W, g_Q, H)
                    del g_Q
                    if g_s < rtn_s:
                        chosen = ("gptqv2", g_t, g_p)
                        info["chosen"] = "gptqv2"
                except Exception as exc:  # noqa: BLE001 - never lose a tensor to this
                    info["gptqv2_exception"] = f"{type(exc).__name__}: {exc}"

                produced_by, t, p = chosen
                entries[key] = EncodedEntry(affine_int.NAME, t, p, produced_by)
                diag[key] = info
                mod.weight.data = affine_int.dequantize(t, p).to(device=mod.weight.device,
                                                                 dtype=mod.weight.dtype)
                acc.free()

                bits_of = f"{scheme.label():<10}"
                # Scores share a dropped W-independent constant, so report
                # DIFFERENCES. A ratio of two asymmetric scores is meaningless
                # and can be negative; a difference is exactly what is optimised.
                gap = "" if info["gptqv2_score"] is None else \
                    f"  v2-rtn={info['gptqv2_score'] - rtn_s:+.4f}"
                vs_v1 = "" if info.get("gptq_score") is None or info["gptqv2_score"] is None \
                    else f"  v2-v1={info['gptqv2_score'] - info['gptq_score']:+.4f}"
                print(f"[gptqv2] layer {idx:>2} {mname:<28} {bits_of}{produced_by}"
                      f"{gap}{vs_v1}  asym={info['asymmetry']:.4f}")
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
