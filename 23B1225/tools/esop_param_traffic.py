"""ESOP dump, sections A3 and H: parameter census and batch-1 decode memory traffic.

Reads only committed files: tests/fixtures/qwen35_4b_{config,tensors}.json, results/meta/hdr_*.json
(safetensors headers of the shipped compressed checkpoints) and results/esop/trace_stats inputs
(saved generations in results/). No model is loaded or run.

Usage: python tools/esop_param_traffic.py > results/esop/param_traffic.json
"""
import json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures"
cfg = json.load(open(FX / "qwen35_4b_config.json"))
t = cfg["text_config"]
T = json.load(open(FX / "qwen35_4b_tensors.json"))["tensors"]
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "U8": 1, "I8": 1, "I64": 8}


def numel(s):
    return math.prod(s["shape"])


def comp(name):
    if "visual" in name:
        return "vision"
    if name.startswith("mtp"):
        return "mtp_head"
    if "embed_tokens" in name:
        return "embedding_tied_lm_head"
    if "self_attn" in name and name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")):
        return "full_attention_qkvo"
    if "linear_attn" in name and name.endswith(("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight")):
        return "deltanet_projections"
    if ".mlp." in name:
        return "mlp"
    if "linear_attn" in name:
        return "deltanet_control(a,b,conv1d,A_log,dt_bias,norm)"
    return "norms_other"


census = {}
for n, s in T.items():
    c = comp(n)
    e = census.setdefault(c, {"params": 0, "bytes_on_hub": 0, "tensors": 0})
    e["params"] += numel(s)
    e["bytes_on_hub"] += numel(s) * BYTES[s["dtype"]]
    e["tensors"] += 1
text_keys = [k for k in census if k not in ("vision", "mtp_head")]
text_params = sum(census[k]["params"] for k in text_keys)
for k in census:
    census[k]["share_of_text_params"] = round(census[k]["params"] / text_params, 5) if k in text_keys else None

# --- KV cache / recurrent state per token (COMPUTED) ---
L_full = t["layer_types"].count("full_attention")
L_lin = t["layer_types"].count("linear_attention")
kv_per_token = L_full * 2 * t["num_key_value_heads"] * t["head_dim"] * 2  # K and V, bf16
key_dim = t["linear_num_key_heads"] * t["linear_key_head_dim"]
val_dim = t["linear_num_value_heads"] * t["linear_value_head_dim"]
state_elems_layer = t["linear_num_value_heads"] * t["linear_key_head_dim"] * t["linear_value_head_dim"]
ssm_bytes = 4 if t.get("mamba_ssm_dtype") == "float32" else 2
rec_state = L_lin * state_elems_layer * ssm_bytes
conv_state = L_lin * (2 * key_dim + val_dim) * (t["linear_conv_kernel_dim"] - 1) * 2

# --- weight bytes read per decode token, batch 1 (COMPUTED) ---
# Served model = restored dense bf16 checkpoint for EVERY config (decompress.py restores bf16; vLLM serves it).
# Per token: all decoder weights + the full LM-head matrix (V x H) + ONE embedding row; vision/mtp not read.
dec_bytes = sum(numel(s) * BYTES[s["dtype"]] for n, s in T.items() if comp(n) not in ("vision", "mtp_head", "embedding_tied_lm_head"))
emb = T["model.language_model.embed_tokens.weight"]
head_bytes = numel(emb) * 2
row_bytes = emb["shape"][1] * 2
W_served = dec_bytes + head_bytes + row_bytes


def hdr_text_bytes(p):
    h = json.load(open(p))
    tot = 0
    for k, v in h.items():
        if k == "__metadata__" or "visual" in k:
            continue
        tot += v["data_offsets"][1] - v["data_offsets"][0]
    return tot


hyp = {}
for lab in ["mid20", "final20", "mid10", "final10"]:
    p = ROOT / "results" / "meta" / f"hdr_{lab}.json"
    if p.exists():
        hyp[lab] = hdr_text_bytes(p)

out = {
    "config": {k: t[k] for k in ["num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                                 "intermediate_size", "vocab_size", "tie_word_embeddings", "max_position_embeddings",
                                 "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                                 "linear_value_head_dim", "linear_conv_kernel_dim", "full_attention_interval", "mamba_ssm_dtype"]},
    "layers_full_attention": L_full, "layers_linear_attention": L_lin,
    "census": census, "text_params_excl_vision_mtp": text_params,
    "hub_bytes_total": sum(e["bytes_on_hub"] for e in census.values()),
    "kv_bytes_per_context_token": kv_per_token,
    "deltanet_recurrent_state_bytes_total": rec_state,
    "deltanet_conv_state_bytes_total": conv_state,
    "served_weight_bytes_per_decode_token": W_served,
    "served_weight_breakdown": {"decoder_non_embedding": dec_bytes, "lm_head_full": head_bytes, "embedding_row": row_bytes},
    "compressed_text_bytes_from_headers": hyp,
    "crossover_context_served": W_served / kv_per_token,
    "crossover_context_if_read_compressed": {k: v / kv_per_token for k, v in hyp.items()},
}
json.dump(out, sys.stdout, indent=1)
