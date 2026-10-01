"""evaluation/proxy_kl.py on a tiny random Qwen3.5, on CPU, against brute force.

Every number the proxy reports is recomputed here the slow, obvious way (full
log-softmax, Python loops) and compared. A proxy that is wrong is worse than
none: it would steer the recipe search.

    python tests/test_proxy_kl.py
"""

from __future__ import annotations

import math
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import proxy_kl as P  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

FAIL = 0
THINK, IM = 500, 501           # stand-in special ids inside the tiny vocab (512)


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def synthetic_prep(n: int = 3, seed: int = 0) -> dict:
    rng = random.Random(seed)
    seqs = []
    for i in range(n):
        start = rng.randint(5, 12)
        comp = [rng.randrange(0, 499) for _ in range(rng.randint(20, 40))]
        comp.insert(rng.randint(10, len(comp) - 2), THINK)
        ids = [rng.randrange(0, 499) for _ in range(start)] + comp + [IM]
        seqs.append({"key": f"q{i}#0", "qid": f"q{i}", "ids": ids, "start": start})
    return {"seqs": seqs, "special": {"think_end": THINK, "im_end": IM}}


def brute_logprobs(model, s) -> torch.Tensor:
    """(N, V) log-probs of the next token at every completion position."""
    h = P.hidden(model, s["ids"], "cpu")
    pos = torch.arange(s["start"] - 1, len(s["ids"]) - 1)
    return torch.log_softmax(h[pos].float() @ model.lm_head.weight.float().T, dim=-1)


def perturbed(path: Path, scale: float):
    m = P.load_model(str(path), "cpu")
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "mlp" in name and p.ndim == 2:
                p.add_(torch.randn_like(p) * scale)
    return m


def test_all() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = build_tiny_checkpoint(Path(d) / "base")
        base = P.load_model(str(path), "cpu")
        V = base.lm_head.weight.shape[0]
        check(base.lm_head.weight.data_ptr() == P.text_model(base).embed_tokens.weight.data_ptr(),
              "lm_head is tied to embed_tokens in the loaded model")
        prep = synthetic_prep()

        print("\nidentity: a candidate equal to the base")
        cache = P.base_pass(base, prep, "cpu", k=V)
        per = P.cand_pass(base, prep, cache, "cpu")
        s = P.summarise(per)
        check(abs(s["kl"]) < 1e-5, f"KL(base||base) = {s['kl']:.2e} ~ 0")
        check(s["agree"] == 1.0, "argmax agreement is 1")
        check(abs(s["nll"] - s["base_nll"]) < 1e-5, "nll equals base_nll")

        print("\nexactness: K = vocab gives the exact KL; K < vocab never exceeds it")
        noisy = perturbed(path, 0.05)
        per_full = P.cand_pass(noisy, prep, cache, "cpu")
        exact = {}
        for sq in prep["seqs"]:
            lp, lq = brute_logprobs(base, sq), brute_logprobs(noisy, sq)
            exact[sq["key"]] = (lp.exp() * (lp - lq)).sum(-1).mean().item()
        err = max(abs(per_full[k]["kl"] - exact[k]) for k in exact)
        check(err < 1e-4, f"K = V: proxy KL equals brute-force KL (max err {err:.2e})")
        check(min(exact.values()) > 1e-4, f"the perturbation is visible (min exact KL "
              f"{min(exact.values()):.2e})")
        cache8 = P.base_pass(base, prep, "cpu", k=8)
        per8 = P.cand_pass(noisy, prep, cache8, "cpu")
        check(all(per8[k]["kl"] <= exact[k] + 1e-5 for k in exact),
              "K = 8: coarse KL is a lower bound on the exact KL")
        check(all(per8[k]["kl"] > 0 for k in exact), "K = 8: coarse KL still positive")
        bigger = P.summarise(P.cand_pass(perturbed(path, 0.2), prep, cache8, "cpu"))["kl"]
        check(bigger > P.summarise(per8)["kl"], "more noise -> larger proxy KL")

        print("\nchunking does not change anything")
        a = P.cand_pass(noisy, prep, cache8, "cpu", chunk=3)
        b = P.cand_pass(noisy, prep, P.base_pass(base, prep, "cpu", k=8, chunk=1000), "cpu", chunk=1000)
        diff = max(abs(a[k]["kl"] - b[k]["kl"]) for k in a)
        check(diff < 1e-6, f"chunk 3 vs 1000: max KL difference {diff:.1e}")

        print("\ntermination metrics read the right positions")
        sq = prep["seqs"][0]
        lq = brute_logprobs(noisy, sq)
        tgt = sq["ids"][sq["start"]:]
        i = tgt.index(THINK)
        t = per8[sq["key"]]
        check(abs(t["lq_think_end"] - lq[i, THINK].item()) < 1e-5,
              "lq_think_end is log q(</think>) where the trace closed thinking")
        check(abs(t["lq_im_end"] - lq[len(tgt) - 1, IM].item()) < 1e-5,
              "lq_im_end is log q(<|im_end|>) at the final position")
        lo = max(0, i - P.WINDOW)
        check(abs(t["q_think_end_window"] - lq[lo:i, THINK].exp().mean().item()) < 1e-6,
              "q_think_end_window is the mean q(</think>) before the close")
        check(abs(t["nll"] + lq.gather(1, torch.tensor(tgt)[:, None]).mean().item()) < 1e-5,
              "nll is the mean -log q(trace token)")

        print("\nvocabulary pruning statistics vs brute force")
        rng = random.Random(3)
        # 490 of 512 kept: the rates land strictly between 0 and 1, so a wrong
        # implementation cannot pass by being trivially 0 or 1.
        keep_ids = sorted(set(rng.sample(range(V), 488)) | {THINK, IM})
        vc = P.base_pass(base, prep, "cpu", k=8, keep_ids=keep_ids)
        rep = vc["vocab_report"]
        keep = torch.zeros(V, dtype=torch.bool)
        keep[keep_ids] = True
        W = base.lm_head.weight.float()
        mean_dropped = W[~keep].mean(0)
        n = top20 = nucleus = zero_hits = md_hits = 0
        mass = 0.0
        for sq in prep["seqs"]:
            h = P.hidden(base, sq["ids"], "cpu")
            pos = range(sq["start"] - 1, len(sq["ids"]) - 1)
            for p_ in pos:
                logits = (h[p_].float() @ W.T)
                kept_sorted = sorted(logits[keep].tolist(), reverse=True)
                l20 = kept_sorted[19]
                top20 += int(logits[~keep].max().item() >= l20)
                order = torch.argsort(logits, descending=True)[:20]
                probs = torch.softmax(logits[order], 0)
                acc, elig = 0.0, []
                for j in range(20):
                    if acc < 0.95:
                        elig.append(int(order[j]))
                    acc += probs[j].item()
                nucleus += int(any(not keep[e] for e in elig))
                mass += torch.softmax(logits, 0)[~keep].sum().item()
                zero_hits += int(0.0 >= l20)
                md_hits += int((h[p_].float() @ mean_dropped).item() >= l20)
                n += 1
        check(0 < top20 < n and 0 < nucleus < n,
              f"brute rates are non-trivial ({top20}/{n} top20, {nucleus}/{n} nucleus)")
        check(rep["fills"]["mean_dropped"]["hits"] == md_hits,
              f"mean-dropped fill hits {rep['fills']['mean_dropped']['hits']} == brute {md_hits}")
        check(rep["positions"] == n, f"positions counted: {rep['positions']} == {n}")
        check(abs(rep["dropped_in_top20_rate"] - top20 / n) < 1e-9,
              f"dropped-in-top20 rate {rep['dropped_in_top20_rate']:.3f} == brute {top20 / n:.3f}")
        check(abs(rep["dropped_in_nucleus_rate"] - nucleus / n) < 1e-9,
              f"dropped-in-nucleus rate {rep['dropped_in_nucleus_rate']:.3f} == brute {nucleus / n:.3f}")
        check(abs(rep["dropped_mass_mean"] - mass / n) < 1e-4, "dropped mass mean matches")
        check(rep["fills"]["zero"]["hits"] == zero_hits,
              f"zero-fill hits {rep['fills']['zero']['hits']} == brute {zero_hits}")
        check(set(rep["fills"]) == {"zero", "mean_dropped", "neg_mean_hidden"},
              "three fill candidates reported")
        allkeep = P.base_pass(base, prep, "cpu", k=8, keep_ids=list(range(V)))["vocab_report"]
        check(allkeep["dropped_in_top20_rate"] == 0 and allkeep["dropped_mass_mean"] == 0,
              "keeping every row drops nothing")

        print("\ncandidate fill check on pruned models (a safe and an unsafe fill)")
        drop = torch.tensor([i for i in range(V) if i not in set(keep_ids)])
        hits = {}
        for label, make_fill in (("zero", lambda w: torch.zeros_like(w[0])),
                                 ("10x a kept row", lambda w: w[keep_ids[0]] * 10)):
            pruned = P.load_model(str(path), "cpu")
            with torch.no_grad():
                pruned.lm_head.weight[drop] = make_fill(pruned.lm_head.weight)
            cp = P.cand_pass(pruned, prep, cache8, "cpu", keep_ids=keep_ids)
            brute_hits = 0
            for sq in prep["seqs"]:
                h = P.hidden(pruned, sq["ids"], "cpu")
                for p_ in range(sq["start"] - 1, len(sq["ids"]) - 1):
                    logits = h[p_].float() @ pruned.lm_head.weight.float().T
                    l20 = sorted(logits[keep].tolist(), reverse=True)[19]
                    brute_hits += int(logits[~keep].max().item() >= l20)
            got = sum(r["fill_in_top20"] for r in cp.values())
            hits[label] = got
            check(got == brute_hits, f"{label} fill: cand fill_in_top20 {got} == brute {brute_hits}")
            check(math.isfinite(P.summarise(cp)["kl"]), f"{label} fill: finite KL")
        check(hits["10x a kept row"] > 0, "an unsafe fill is detected (hits > 0)")

        print("\napply_vocab_pruning (the in-memory simulation of a pruned artifact)")
        mh = vc["mean_hidden"]
        for fill in P.FILLS:
            m = P.load_model(str(path), "cpu")
            before = m.lm_head.weight.detach().clone()
            info = P.apply_vocab_pruning(m, keep_ids, fill, mh)
            W2 = m.lm_head.weight
            E2 = P.text_model(m).embed_tokens.weight
            ok_keep = torch.equal(W2[keep], before[keep])
            rows = W2[~keep]
            ok_fill = bool((rows == rows[0]).all())
            ok_tied = torch.equal(E2[~keep], W2[~keep])
            check(ok_keep and ok_fill and ok_tied and info["kept_rows"] == len(keep_ids),
                  f"{fill}: kept rows untouched, every dropped row = the fill, input side too")
        m = P.load_model(str(path), "cpu")
        P.apply_vocab_pruning(m, keep_ids, "zero")
        check(not P.text_model(m).embed_tokens.weight[~keep].any(), "zero fill is zero")
        sim = sum(r["fill_in_top20"] for r in P.cand_pass(m, prep, cache8, "cpu",
                                                          keep_ids=keep_ids).values())
        check(sim == hits["zero"], f"simulated zero-pruned model == hand-pruned one ({sim})")
        try:
            P.apply_vocab_pruning(P.load_model(str(path), "cpu"), keep_ids, "neg_mean_hidden")
            check(False, "neg_mean_hidden without mean_hidden should raise")
        except ValueError:
            check(True, "neg_mean_hidden requires the cache's mean_hidden")


def test_prepare_boundary() -> None:
    """prepare() with the REAL Qwen3.5 tokenizer (HF cache): the completion
    tokens must decode to exactly the completion plus <|im_end|>, and the
    selection rules (completed traces only, per_problem cap) must hold."""
    import glob
    import json
    import os

    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/tokenizer.json"))
    if not hits:
        print("\nprepare: SKIPPED (Qwen3.5-4B tokenizer not cached)")
        return
    print("\nprepare: real tokenizer, boundary and selection")
    tok_dir = str(Path(hits[0]).parent)
    with tempfile.TemporaryDirectory() as d:
        pool = Path(d) / "pool.jsonl"
        pool.write_text("".join(json.dumps({"qid": q, "problem": f"Compute {q} + 1."}) + "\n"
                                for q in ("a/1", "a/2")), encoding="utf-8")
        text = "Let me think.\nWait, 2 + 1 = 3.\n</think>\n\nThe answer is $\\boxed{3}$."
        recs = [
            {"qid": "a/1", "sample": 0, "text": text, "truncated": False},
            {"qid": "a/1", "sample": 1, "text": text, "truncated": False},
            {"qid": "a/1", "sample": 2, "text": text, "truncated": False},
            {"qid": "a/2", "sample": 0, "text": "no close", "truncated": False},
            {"qid": "a/2", "sample": 1, "text": text, "truncated": True},
        ]
        res = Path(d) / "r.json"
        res.write_text(json.dumps({"summary": {}, "records": recs}), encoding="utf-8")
        prep = P.prepare([str(res)], [str(pool)], tok_dir, per_problem=2,
                         token_budget=10 ** 9, max_len=33000)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_dir)
        keys = [s["key"] for s in prep["seqs"]]
        check(keys == ["a/1#0", "a/1#1"], f"completed traces only, capped per problem: {keys}")
        s = prep["seqs"][0]
        tail = tok.decode(s["ids"][s["start"]:])
        check(tail == text + "<|im_end|>", f"completion tokens decode to the completion: {tail!r}")
        check(prep["special"]["think_end"] == tok.convert_tokens_to_ids("</think>")
              and prep["special"]["im_end"] == tok.convert_tokens_to_ids("<|im_end|>"),
              f"special ids {prep['special']}")
        check(prep["special"]["think_end"] in s["ids"][s["start"]:],
              "</think> is a single token inside the completion")


if __name__ == "__main__":
    test_all()
    test_prepare_boundary()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
