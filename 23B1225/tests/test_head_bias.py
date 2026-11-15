"""tools/head_bias.py (E2: logit bias in the weights) on a tiny Qwen3.5, CPU.

Checks:
  * fit_direction: H u ~ 1 on the fitted states (the least-squares property);
  * build untied with NO bias: transformers loads it as an untied model and its
    logits equal the tied original exactly;
  * build untied WITH bias b on token v: logit_v moves by exactly b * (h . u),
    every other token's logit and the input embedding are unchanged;
  * build tied: the input embedding row moves too (the side effect);
  * the direction report runs and its candidate share is in [0, 1].

    python tests/test_head_bias.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("tools", "evaluation", "tests"):
    sys.path.insert(0, str(ROOT / p))

import torch  # noqa: E402

import head_bias as HB  # noqa: E402
import proxy_kl as P  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


@torch.no_grad()
def logits_and_hidden(path, ids):
    m = P.load_model(str(path), "cpu")
    h = P.hidden(m, ids, "cpu").float()
    return h @ m.lm_head.weight.float().T, h, m


def test_all():
    torch.set_grad_enabled(False)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ck = build_tiny_checkpoint(d / "tiny")
        ids = [3, 17, 99, 250, 7, 42, 400, 11, 5, 300]
        L0, h0, m0 = logits_and_hidden(ck, ids)
        H = torch.randn(500, h0.shape[1]) + 0.5
        u = HB.fit_direction(H, ridge=1e-8)
        r = (H @ u - 1)
        check(r.abs().mean() < 1.0 and (H.T @ r).abs().max() < 1e-2 * H.abs().sum(0).max(),
              f"least squares: residual orthogonal to H (mean |H u - 1| = {r.abs().mean():.3f})")

        HB.build(ck, d / "untied", {}, None, "untied")
        L1, h1, m1 = logits_and_hidden(d / "untied", ids)
        tied = m1.lm_head.weight.data_ptr() == P.text_model(m1).embed_tokens.weight.data_ptr()
        check(not tied, "untied build loads as an UNTIED model (separate head tensor)")
        check(torch.equal(L1, L0), "untied, no bias: logits identical to the tied original")

        v, b = 123, 2.5
        uu = torch.randn(h0.shape[1]) * 0.1
        HB.build(ck, d / "biased", {v: b}, uu, "untied")
        L2, h2, m2 = logits_and_hidden(d / "biased", ids)
        want = b * (h2 @ uu.to(torch.bfloat16).float())
        got = L2[:, v] - L0[:, v]
        # The edited row is stored in bf16, so allow its rounding.
        tol = 0.02 * want.abs().max() + 1e-2
        check(torch.equal(h2, h0), "untied bias: hidden states unchanged (input side untouched)")
        check((got - want).abs().max() < tol, f"untied bias: logit_v shift == b (h.u) "
                                              f"(max err {(got - want).abs().max():.4f})")
        others = torch.ones(L0.shape[1], dtype=torch.bool)
        others[v] = False
        check(torch.equal(L2[:, others], L0[:, others]), "untied bias: every other logit unchanged")

        HB.build(ck, d / "tiedb", {v: b}, uu, "tied")
        m3 = P.load_model(str(d / "tiedb"), "cpu")
        e0 = P.text_model(m0).embed_tokens.weight[v].float()
        e3 = P.text_model(m3).embed_tokens.weight[v].float()
        check((e3 - e0 - b * uu).abs().max() < 0.02 * (b * uu).abs().max() + 1e-3,
              "tied build: the input embedding row moves by b u (the side effect)")

        # A SHARDED source with an index (the real base and restored models).
        m0.save_pretrained(d / "sharded", max_shard_size="200KB")
        for f in ck.iterdir():
            if f.suffix != ".safetensors" and not (d / "sharded" / f.name).exists():
                shutil.copy2(f, d / "sharded" / f.name)
        check((d / "sharded" / "model.safetensors.index.json").exists(), "sharded fixture has an index")
        HB.build(d / "sharded", d / "sharded_b", {v: b}, uu, "untied")
        L4, h4, _ = logits_and_hidden(d / "sharded_b", ids)
        L5, _, _ = logits_and_hidden(d / "sharded", ids)
        check(torch.equal(L5, L0) and torch.equal(L4[:, others], L5[:, others])
              and (L4[:, v] - L5[:, v] - b * (h4 @ uu.to(torch.bfloat16).float())).abs().max() < tol,
              "sharded source: untied build shifts only token v, by b (h.u)")

        rep = HB.direction_report(h0, m0.lm_head.weight, uu, [v, 5])
        sh = rep["tokens"][str(v)]["candidate_share"]
        check(0 <= sh <= 1 and rep["all_positions"]["n"] == len(ids), f"direction report (share {sh:.2f})")


if __name__ == "__main__":
    test_all()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
