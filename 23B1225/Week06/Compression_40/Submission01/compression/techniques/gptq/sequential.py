"""Layer-by-layer GPTQ driver.

RTN can treat tensors in isolation. GPTQ needs each Linear's input activations,
and they must reflect the error already introduced upstream. So this walks the
decoder layers in order and, for each one:

    1. runs the calibration batches through it, accumulating a Hessian per
       target Linear from the inputs it actually sees;
    2. quantises each target with GPTQ, refereed against RTN, and writes the
       DEQUANTISED weight back into the live module;
    3. re-runs the batches through the now-quantised layer, so the next layer
       is calibrated on inputs that already carry the compression error.

Hybrid architectures pass DIFFERENT arguments to different layer types.
Qwen3.5 gives linear-attention layers a recurrent mask and full-attention
layers a causal mask. Replaying layer 0's arguments into a full-attention
layer drops its causal mask under eager attention (measured: 0.029 max abs
output difference on a tiny Qwen3.5), so arguments are captured once per layer
type and each layer replays those of its own type.
"""

from __future__ import annotations

import gc
import time

import torch
import torch.nn as nn

from ...codecs import affine_int
from ...utils.contracts import EncodedEntry
from ..common.recipe import KEEP, assign
from .gptq import HessianAccumulator, gptq_quantize, hessian_error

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


def gptq_targets(model, recipe: dict, eligible) -> dict[str, tuple[int, str, object]]:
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
            missing = [t for t in first_of if t not in current] + ([] if "hidden" in current else ["hidden"])
            if missing:
                raise RuntimeError(f"calibration forward never reached {missing}")
            hiddens.append(current["hidden"])
            for t in first_of:
                kwargs_by_type[t].append(current[t])
    finally:
        for h in handles:
            h.remove()

    print(f"[gptq] captured {len(hiddens)} batches; layer types "
          + ", ".join(f"{t} (first at {i})" for t, i in first_of.items()))
    return hiddens, kwargs_by_type


def _forward(layer, hidden, kwargs):
    out = layer(hidden, **kwargs)
    return (out[0] if isinstance(out, tuple) else out).detach()


@torch.no_grad()
def quantize_sequential(model, batches, targets: dict, device: str,
                        percdamp: float | None = None, blocksize: int = 128
                        ) -> tuple[dict[str, EncodedEntry], dict]:
    """GPTQ over every target. Returns ({key: EncodedEntry}, per-tensor diagnostics).

    The model's target weights are replaced in place by their dequantised
    values, so later layers calibrate against the compressed model.
    """
    layers, _ = find_decoder_layers(model)
    inps, kwargs_by_type = capture_inputs(model, layers, batches, device)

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

        if layer_targets:
            accs = {m: HessianAccumulator(modules[m].weight.shape[1], device) for m in layer_targets}
            handles = [modules[m].register_forward_hook(
                lambda mod, inp, out, _m=m: accs[_m].add(inp[0])) for m in layer_targets]
            try:
                for h, kw in zip(inps, kws):
                    layer(h, **kw)
            finally:
                for hd in handles:
                    hd.remove()

            for mname, (key, scheme) in layer_targets.items():
                mod = modules[mname]
                W = mod.weight.data.to(device=device, dtype=torch.float32)
                H = accs[mname].H

                # RTN is the referee. GPTQ is not unconditionally better, so
                # keep whichever has the lower Hessian-weighted error - the
                # error that actually reaches the next layer.
                rtn_t, rtn_p = affine_int.encode_rtn(W, scheme.bits, scheme.group_size)
                rtn_e = hessian_error(W, affine_int.dequantize(rtn_t, rtn_p).to(device), H)
                chosen = ("rtn", rtn_t, rtn_p)
                info = {"rtn_error": rtn_e, "gptq_error": None, "chosen": "rtn"}
                try:
                    g_t, g_p = gptq_quantize(W, H, scheme.bits, scheme.group_size,
                                             percdamp=percdamp, blocksize=blocksize)
                    g_e = hessian_error(W, affine_int.dequantize(g_t, g_p).to(device), H)
                    info["gptq_error"] = g_e
                    if g_e < rtn_e:
                        chosen = ("gptq", g_t, g_p)
                        info["chosen"] = "gptq"
                except Exception as exc:  # noqa: BLE001 - never lose a tensor to this
                    info["gptq_exception"] = f"{type(exc).__name__}: {exc}"

                produced_by, t, p = chosen
                entries[key] = EncodedEntry(affine_int.NAME, t, p, produced_by)
                diag[key] = info
                mod.weight.data = affine_int.dequantize(t, p).to(device=mod.weight.device,
                                                                 dtype=mod.weight.dtype)
                accs[mname].free()
                ratio = "" if info["gptq_error"] is None else \
                    f"  gptq/rtn={info['gptq_error'] / max(rtn_e, 1e-12):.3f}"
                print(f"[gptq] layer {idx:>2} {mname:<28} {scheme.label():<10} {produced_by}{ratio}")
            del accs

        # Outputs of the QUANTISED layer feed the next one.
        inps = [_forward(layer, h, kw) for h, kw in zip(inps, kws)]
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        done = time.time() - t_start
        eta = done / (idx + 1) * (len(layers) - idx - 1)
        print(f"[gptq] layer {idx:>2}/{len(layers) - 1} done in {time.time() - t_layer:6.1f}s  "
              f"elapsed {done / 60:6.1f} min  eta {eta / 60:6.1f} min")

    return entries, diag
