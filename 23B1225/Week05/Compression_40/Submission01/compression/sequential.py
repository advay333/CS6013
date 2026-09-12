"""Layer-by-layer GPTQ driver.

RTN can walk the state dict, because each tensor is quantised in isolation.
GPTQ cannot: it needs each Linear's input activations, and it needs them to
reflect the error already introduced upstream. So this walks the decoder
layers in order and, for each one:

    1. runs the calibration batches through it, accumulating a Hessian per
       Linear from the inputs those Linears actually see;
    2. quantises each Linear with GPTQ and writes the DEQUANTISED weight back
       into the live module;
    3. re-runs the batches through the now-quantised layer, so the next layer
       is calibrated on inputs that already carry the compression error.

Step 3 is the point. Calibrating every layer on pristine activations would
measure a model that will never exist at inference.

Scope: this covers the Linears inside the decoder layers. `embed_tokens` (tied
to the LM head) is a lookup table with no meaningful input activations, so
there is no Hessian to build and it stays on the RTN path - which is standard,
and it is already at int8 where RTN error is only 0.006 relative.
"""

from __future__ import annotations

import gc

import torch
import torch.nn as nn

from .gptq import HessianAccumulator, gptq_quantize, hessian_error
from .plan import KEEP, assign
from .quantize import rtn_dequantize, rtn_quantize


class _StopForward(Exception):
    """Raised to abort the forward pass once layer-0 inputs are captured."""


def find_decoder_layers(model):
    """Locate the decoder layer list and the prefix its weights use.

    Qwen3.5 nests them at model.model.language_model.layers, so state-dict keys
    read `model.language_model.layers.N...`. Other models differ, so search
    rather than hard-code, and prefer a container under `language_model` so we
    never walk into the vision tower.
    """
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
    # state_dict keys drop the top module, module paths do not. For a top-level
    # attribute chain "model.language_model.layers" the named_modules name is
    # identical, so the prefix is the name itself.
    print(f"[seq] decoder layers: {name}  ({len(mod)} layers)")
    return mod, name


@torch.no_grad()
def _capture_layer0_inputs(model, layers, batches, device):
    """Run the model far enough to record what layer 0 receives.

    We replace layer 0 with a catcher that records its inputs and aborts the
    forward. That gives us the hidden states AND the exact keyword arguments
    (position ids, rotary embeddings, masks) the real layers expect, without
    us having to reconstruct them for a hybrid architecture we do not control.
    """
    captured = []

    class Catcher(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, hidden_states, **kwargs):
            # Caches are stateful; replaying them later would corrupt the run.
            kwargs.pop("past_key_value", None)
            kwargs.pop("past_key_values", None)
            kwargs["use_cache"] = False
            captured.append((hidden_states.detach(), kwargs))
            raise _StopForward

    original = layers[0]
    layers[0] = Catcher(original)
    for b in batches:
        try:
            model(b.to(device))
        except _StopForward:
            pass
        except Exception as exc:  # noqa: BLE001 - surface the real problem
            layers[0] = original
            raise RuntimeError(
                f"calibration forward failed before layer 0: "
                f"{type(exc).__name__}: {exc}") from exc
    layers[0] = original

    if not captured:
        raise RuntimeError("captured no layer-0 inputs; did the model run?")
    print(f"[seq] captured {len(captured)} calibration activations, "
          f"hidden={tuple(captured[0][0].shape)}")
    return captured


def _forward(layer, hidden, kwargs):
    """Call a decoder layer and return just the hidden states.

    Layers return either a tensor or a tuple whose first element is the hidden
    state, depending on the architecture and the flags passed.
    """
    out = layer(hidden, **kwargs)
    return (out[0] if isinstance(out, tuple) else out).detach()


def _target_linears(layer, layer_prefix, config):
    """Which Linears in this layer does the recipe send to the quantiser?

    Anything the plan marks `keep` - the Gated-DeltaNet control parameters, the
    norms, anything below the size threshold - is skipped here and handled by
    the ordinary fp16 passthrough.
    """
    out = {}
    for name, mod in layer.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        key = f"{layer_prefix}.{name}.weight"
        scheme = assign(key, tuple(mod.weight.shape), config)
        if scheme.kind == KEEP:
            continue
        out[name] = (mod, key, scheme)
    return out


@torch.no_grad()
def quantize_sequential(model, batches, config, device="cuda",
                        percdamp: float | None = None) -> dict:
    """GPTQ over every decoder layer. Returns {state_dict_key: storage dict}.

    The model's weights are modified in place (each quantised Linear is
    replaced by its dequantised values) so later layers calibrate against the
    compressed model. Callers must therefore use the returned storage for those
    tensors rather than re-quantising the mutated weights.
    """
    layers, prefix = find_decoder_layers(model)
    captured = _capture_layer0_inputs(model, layers, batches, device)

    inps = [h for h, _ in captured]
    kwargs_per_batch = [k for _, k in captured]
    storage: dict[str, dict] = {}

    for idx in range(len(layers)):
        layer = layers[idx].to(device)
        layer_prefix = f"{prefix}.{idx}"
        targets = _target_linears(layer, layer_prefix, config)
        if not targets:
            # Nothing to quantise, but outputs still have to advance.
            inps = [_forward(layer, h.to(device), kw) for h, kw in
                    zip(inps, kwargs_per_batch)]
            layers[idx] = layer.cpu()
            continue

        # --- pass 1: accumulate one Hessian per target Linear
        accs = {n: HessianAccumulator(m.weight.shape[1], device)
                for n, (m, _, _) in targets.items()}
        handles = []
        for n, (m, _, _) in targets.items():
            handles.append(m.register_forward_hook(
                lambda mod, inp, out, _n=n: accs[_n].add(inp[0])))
        for h, kw in zip(inps, kwargs_per_batch):
            layer(h.to(device), **kw)
        for hd in handles:
            hd.remove()

        # --- quantise, newest error folded into the columns still to come
        for n, (m, key, scheme) in targets.items():
            W = m.weight.data.to(device)
            H = accs[n].H

            # Always compute RTN as the referee. GPTQ is not unconditionally
            # better: at low bit widths its error compensation can diverge and
            # come out WORSE than plain rounding. Comparing the two under the
            # Hessian-weighted error - the thing that actually reaches the next
            # layer - costs one extra quantise and one matmul, and guarantees
            # we never ship a recipe that GPTQ made worse.
            rtn_store = rtn_quantize(W, scheme.bits, scheme.group_size)
            rtn_W = rtn_dequantize(rtn_store, torch.float32).to(device)
            rtn_e = hessian_error(W.float(), rtn_W, H)

            store, how, gptq_e = rtn_store, "rtn", None
            try:
                g_store = gptq_quantize(W, H, scheme.bits, scheme.group_size,
                                        percdamp=percdamp)
                g_W = rtn_dequantize(g_store, torch.float32).to(device)
                gptq_e = hessian_error(W.float(), g_W, H)
                if gptq_e < rtn_e:
                    store, how = g_store, "gptq"
                else:
                    how = "rtn(gptq worse)"
            except Exception as exc:  # noqa: BLE001 - never lose a layer to this
                print(f"[seq]   {key}: GPTQ raised {type(exc).__name__}: {exc}")

            storage[key] = store
            # Write the dequantised weight back so the next layer calibrates
            # against the compressed model, not the pristine one.
            m.weight.data = rtn_dequantize(store, m.weight.dtype).to(m.weight.device)
            accs[n].free()

            gain = "" if gptq_e is None else f"  gptq/rtn={gptq_e / max(rtn_e, 1e-12):.3f}"
            print(f"[seq] layer {idx:>2} {n:<26} {scheme.label():<12} "
                  f"{how:<16}{gain}")

        del accs
        # --- pass 2: outputs of the QUANTISED layer feed the next one
        inps = [_forward(layer, h.to(device), kw)
                for h, kw in zip(inps, kwargs_per_batch)]

        layers[idx] = layer.cpu()
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    print(f"[seq] GPTQ produced storage for {len(storage)} tensors")
    return storage
