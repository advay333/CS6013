"""A tiny random Qwen3.5 checkpoint for end-to-end tests on CPU.

Same class, same key names, same tied embeddings, same vision tower layout and
same dtype mix as Qwen/Qwen3.5-4B (bf16, with A_log and linear_attn.norm in
fp32), just with every dimension shrunk. Built from the real config in
fixtures/qwen35_4b_config.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

FIXTURES = Path(__file__).resolve().parent / "fixtures"

TINY_RECIPE = {
    "name": "tiny_w4g16",
    "keep_below": 256,
    "default": {"kind": "int", "bits": 4, "group_size": 16},
    "rules": [
        {"match": "*linear_attn.A_log", "scheme": {"kind": "keep"}},
        {"match": "*linear_attn.dt_bias", "scheme": {"kind": "keep"}},
        {"match": "*linear_attn.in_proj_a.weight", "scheme": {"kind": "keep"}},
        {"match": "*linear_attn.in_proj_b.weight", "scheme": {"kind": "keep"}},
        {"match": "*linear_attn.conv1d.weight", "scheme": {"kind": "keep"}},
        {"match": "*norm.weight", "scheme": {"kind": "keep"}},
        {"match": "*embed_tokens.weight", "scheme": {"kind": "int", "bits": 8, "group_size": 16}},
        {"match": "*mlp.down_proj.weight", "scheme": {"kind": "int", "bits": 8, "group_size": 16}},
    ],
}


def tiny_config_dict() -> dict:
    cfg = json.loads((FIXTURES / "qwen35_4b_config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    tc.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              layer_types=["linear_attention"] * 3 + ["full_attention"],
              head_dim=16, num_attention_heads=4, num_key_value_heads=2,
              linear_key_head_dim=16, linear_value_head_dim=16,
              linear_num_key_heads=2, linear_num_value_heads=4,
              vocab_size=512, eos_token_id=1, mtp_num_hidden_layers=0)
    cfg.update(image_token_id=500, video_token_id=501, vision_start_token_id=502,
               vision_end_token_id=503)
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                out_hidden_size=64, num_position_embeddings=64)
    return cfg


@torch.no_grad()
def build_tiny_checkpoint(directory: Path, seed: int = 0) -> Path:
    """Write a tiny base checkpoint (config + model.safetensors) and return it."""
    import transformers
    from transformers import AutoConfig

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(tiny_config_dict()), encoding="utf-8")
    cfg = AutoConfig.from_pretrained(directory)
    cls = getattr(transformers, cfg.architectures[0])

    torch.manual_seed(seed)
    model = cls._from_config(cfg, dtype=torch.bfloat16)
    for name, p in model.named_parameters():
        p.data = (torch.randn(p.shape) * 0.05).to(torch.bfloat16)
        if name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight"):
            p.data = p.data.float()   # match the base checkpoint's fp32 tensors
    model.save_pretrained(directory)

    # Stand-ins for the non-weight files Qwen/Qwen3.5-4B ships, plus two that
    # must NOT end up in an artifact.
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
    for name in ("tokenizer.json", "vocab.json", "preprocessor_config.json",
                 "video_preprocessor_config.json"):
        (directory / name).write_text(json.dumps({"stand_in": name}), encoding="utf-8")
    (directory / "merges.txt").write_text("#version: stand-in\n", encoding="utf-8")
    (directory / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (directory / "README.md").write_text("model card", encoding="utf-8")
    (directory / "LICENSE").write_text("license", encoding="utf-8")
    return directory
