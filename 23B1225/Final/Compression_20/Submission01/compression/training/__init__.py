"""The training half of compress.py: how the shipped checkpoint was trained, not just compressed.

  stages.py    the stage runner compress.py calls (recipe: compression/recipe.json)
  inputs.py    pinned hf:// inputs (A2 adapter, SFT set, proxy problem ids) and the recovery subset
  train.py     LoRA SFT and zero-byte recovery (copy of the repo's training/train.py)
  merge.py     adapter -> full checkpoint (copy of training/merge.py)
  teacher.py   teacher top-K log-probs for KL training (from evaluation/proxy_kl.py `base`)
  recovery.py  recovery -> artifact, head penalty on the recovered model (tools/apply_recovery.py)

The copies keep the repo's code byte-for-byte except their import paths and usage text, so the
defaults run exactly what built the submitted artifact. decompress.py never imports this package.
"""
