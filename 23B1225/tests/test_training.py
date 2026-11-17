"""training/ (train.py, merge.py, build_sft.py) on a tiny random Qwen3.5, on CPU.

Checks, each against a slow obvious computation:
  * LoRA at init is the base model exactly (B = 0);
  * the chunked, checkpointed loss equals a full log-softmax, in value and in
    gradient, for any chunk size;
  * the KL loss on a proxy_kl.py teacher cache equals the proxy's own KL;
  * close-window weights land on the tokens before and at </think>;
  * fake quantisation equals our affine int codec's rule (Final codec);
  * SFT lowers the loss (LoRA, full fp32-master, full + QAT);
  * stop + resume reproduces an uninterrupted run bit for bit;
  * merge.py writes W + scale B A (LoRA) / the trained tensors (full), and the
    merged checkpoint matches the in-memory trained model;
  * build_sft selection: holdout / excluded problems (by qid and by text) and
    incorrect / truncated / long traces are dropped; shortest-first per problem.

    python tests/test_training.py
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import proxy_kl as P  # noqa: E402
import train as T  # noqa: E402
import merge as M  # noqa: E402
import build_sft as B  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

FAIL = 0
THINK, IM = 500, 501


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def synthetic_prep(n=4, seed=0) -> dict:
    rng = random.Random(seed)
    seqs = []
    for i in range(n):
        start = rng.randint(5, 12)
        comp = [rng.randrange(0, 499) for _ in range(rng.randint(20, 40))]
        comp.insert(rng.randint(10, len(comp) - 2), THINK)
        seqs.append({"key": f"q{i}#0", "qid": f"q{i}",
                     "ids": [rng.randrange(0, 499) for _ in range(start)] + comp + [IM],
                     "start": start})
    return {"seqs": seqs, "special": {"think_end": THINK, "im_end": IM}}


def args(model, **kw):
    base = ["--model", str(model), "--device", "cpu", "--warmup", "1", "--chunk", "7"]
    for k, v in kw.items():
        if v is True:
            base.append(f"--{k}")
        elif isinstance(v, list):
            base += [f"--{k}", *map(str, v)]
        else:
            base += [f"--{k}", str(v)]
    return T.parse(base)


def brute_ce(model, ex):
    h = P.text_model(model)(input_ids=torch.tensor([ex["ids"]]), use_cache=False).last_hidden_state[0]
    pos = torch.arange(ex["start"] - 1, len(ex["ids"]) - 1)
    lp = torch.log_softmax((h[pos] @ model.lm_head.weight.T).float(), -1)
    return -lp.gather(1, torch.tensor(ex["ids"][ex["start"]:])[:, None])[:, 0]


def test_lora_and_loss(ck: Path, prep: dict) -> None:
    print("\nLoRA identity, chunked loss = brute force (value and gradient)")
    base = P.load_model(str(ck), "cpu")
    a = args(ck, mode="lora", lora_rank=4)
    m = P.load_model(str(ck), "cpu")
    tr = T.setup_trainable(m, a)
    ex = prep["seqs"][0]
    with torch.no_grad():
        same = torch.equal(P.hidden(base, ex["ids"], "cpu"), P.hidden(m, ex["ids"], "cpu"))
    check(same, f"LoRA at init leaves the model unchanged ({len(tr)} tensors)")
    check(all(k.endswith((".lora_A", ".lora_B")) and ".layers." in k for k in tr),
          "LoRA save names are <module>.lora_A|B on decoder layers")
    torch.manual_seed(3)
    with torch.no_grad():
        for k, p in tr.items():
            if k.endswith("lora_B"):
                p.normal_(0, 0.05)
    W = m.lm_head.weight
    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    import contextlib
    res = {}
    for chunk in (3, 7, 10000):
        a.chunk = chunk
        for p in tr.values():
            p.grad = None
        o, ce, kl, w = T.seq_loss(m, W, ex, None, a, "cpu", contextlib.nullcontext, THINK)
        o.backward()
        res[chunk] = (float(o.detach()), {k: p.grad.clone() for k, p in tr.items()})
    for p in tr.values():
        p.grad = None
    ref = brute_ce(m, ex).sum()
    ref.backward()
    gref = {k: p.grad.clone() for k, p in tr.items()}
    for chunk, (val, g) in res.items():
        check(abs(val - float(ref)) < 1e-3 * abs(float(ref)), f"chunk {chunk}: loss {val:.5f} vs "
              f"brute {float(ref):.5f}")
        err = max(float((g[k] - gref[k]).abs().max() / gref[k].abs().max().clamp(min=1e-12))
                  for k in g)
        check(err < 2e-2, f"chunk {chunk}: gradients match brute force (max rel err {err:.2e})")


def test_kl_matches_proxy(ck: Path, ck2: Path, prep: dict) -> None:
    print("\nKL loss on a proxy teacher cache = the proxy's KL")
    teacher = P.load_model(str(ck2), "cpu")
    cache = P.base_pass(teacher, prep, "cpu", k=64, chunk=16)
    student = P.load_model(str(ck), "cpu")
    per = P.cand_pass(student, prep, cache, "cpu", chunk=16)
    a = args(ck, loss="kl")
    import contextlib
    worst = 0.0
    for ex in prep["seqs"]:
        with torch.no_grad():
            o, ce, kl, w = T.seq_loss(student, student.lm_head.weight, ex,
                                      T.teacher_for(cache["traces"], ex), a, "cpu",
                                      contextlib.nullcontext, THINK, grad=False)
        ours, theirs = kl / w, per[ex["key"]]["kl"]
        worst = max(worst, abs(ours - theirs) / max(theirs, 1e-9))
        check(abs(float(o) - kl) < 1e-4 * max(1.0, kl), f"{ex['key']}: kl-only objective == kl sum")
    check(worst < 2e-2, f"mean KL per trace matches proxy cand_pass (worst rel diff {worst:.2e}; "
          "train uses a bf16 head matmul, the proxy fp32)")


def test_weights_and_quant() -> None:
    print("\nclose-window weights; fake quantisation = the Final codec's rule")
    ex = {"ids": [9] * 5 + [1, 2, 3, THINK, 4, 5], "start": 5}
    a = T.parse(["--model", "x", "--close_window", "2", "--close_weight", "3"])
    w = T.position_weights(ex, 6, a, THINK)
    check(w.tolist() == [1, 1, 3, 3, 1, 1], f"weights {w.tolist()}")
    sys.path.insert(0, str(ROOT / "Final" / "Compression_20" / "Submission01"))
    from compression.codecs import affine_int as AI
    torch.manual_seed(0)
    x = torch.randn(8, 64) * 0.02
    x[0, :16] = x[0, :16].abs() + 0.01          # an all-positive group (range clamped to 0)
    for bits in (2, 3, 4):
        q = T.fake_quant(x, bits, 16)
        g = x.float().reshape(8, 4, 16)
        scale, zero = AI.group_params(g, bits)
        ref = (torch.round(g / scale + zero).clamp(0, (1 << bits) - 1) - zero) * scale
        check(torch.equal(q, ref.reshape(8, 64)), f"int{bits} g16 equals affine_int rule")
        levels = max(len(torch.unique(q.reshape(8, 4, 16)[r, c])) for r in range(8) for c in range(4))
        check(levels <= 2 ** bits and torch.equal(T.fake_quant(q, bits, 16), q),
              f"int{bits}: <= {2 ** bits} levels per group, idempotent")
    lin = torch.nn.Linear(64, 8, bias=False)
    ql = T.QATLinear(lin, 3, 16)
    inp = torch.randn(5, 64)
    ql(inp).sum().backward()
    check(torch.allclose(lin.weight.grad, torch.ones(5, 8).T @ inp), "STE: gradient = identity's")


def run_train(ck, prep_path, out, **kw):
    a = args(ck, seqs=prep_path, out_dir=out, tokens_per_step=60, save_every=0, **kw)
    return T.run(a)


def test_training_runs(ck: Path, prep_path: Path) -> None:
    print("\nSFT lowers the loss; stop + resume == uninterrupted; merge")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, kw in (("lora", dict(mode="lora", lora_rank=4, lr=1e-2, eval_seqs=prep_path,
                                       eval_every=4)),
                         ("full", dict(mode="full", lr=1e-3)),
                         ("full_qat3", dict(mode="full", lr=1e-3, qat_bits=3, qat_group=16))):
            info = run_train(ck, prep_path, d / name, epochs=8, **kw)
            h = info["history"]
            first, last = h[0]["ce"], sum(r["ce"] for r in h[-3:]) / 3
            check(last < first * 0.9, f"{name}: ce {first:.3f} -> {last:.3f} over {len(h)} steps")
            check((d / name / "final" / "trainable.safetensors").exists(), f"{name}: final saved")
            if name == "lora":
                logs = [json.loads(l) for l in (d / name / "log.jsonl").read_text().splitlines()]
                ev = [(r["step"], r["eval_ce"]) for r in logs if "eval_ce" in r]
                check(ev[0][0] == 0 and len(ev) == 5 and ev[-1][1] < ev[0][1],
                      f"eval CE at step 0 and every 4 steps, falling: {ev}")

        # Resume: 3 steps, stop, resume to the end == one uninterrupted run.
        kw = dict(mode="lora", lora_rank=4, lr=1e-2, epochs=3)
        full = run_train(ck, prep_path, d / "straight", **kw)
        part = run_train(ck, prep_path, d / "resumed", stop_after=3, **kw)
        check(part.get("stopped_at") == 3 and (d / "resumed" / "ckpt" / "state.json").exists(),
              "stopped after 3 steps with a checkpoint")
        rest = run_train(ck, prep_path, d / "resumed", resume=True, **kw)
        check(rest["start_step"] == 3, f"resumed at step {rest['start_step']}")
        from safetensors.torch import load_file
        A = load_file(str(d / "straight" / "final" / "trainable.safetensors"))
        Bt = load_file(str(d / "resumed" / "final" / "trainable.safetensors"))
        check(A.keys() == Bt.keys() and all(torch.equal(A[k], Bt[k]) for k in A),
              "resumed run's final tensors == uninterrupted run's (bit for bit)")
        bad = False
        try:
            run_train(ck, prep_path, d / "resumed", resume=True, mode="lora", lora_rank=8,
                      lr=1e-2, epochs=3)
        except SystemExit:
            bad = True
        check(bad, "resume refuses changed training arguments")

        # Merge (LoRA): tensors exact, model outputs equal the in-memory LoRA model.
        man = M.merge(ck, d / "straight" / "final", d / "merged")
        check(man["keys_changed"] == len(A) // 2, f"merged {man['keys_changed']} tensors")
        check({f.name for f in ck.iterdir()} == {f.name for f in (d / "merged").iterdir()},
              "merged dir has exactly the base dir's files")
        base_t = load_file(str(ck / "model.safetensors"))
        mer_t = load_file(str(d / "merged" / "model.safetensors"))
        cfg = json.loads((d / "straight" / "final" / "train_config.json").read_text())
        sc = cfg["lora_alpha"] / cfg["lora_rank"]
        ok, untouched = True, True
        for k in base_t:
            mod = k[:-len(".weight")]
            if f"{mod}.lora_A" in A:
                exp = (base_t[k].float() + sc * A[f"{mod}.lora_B"] @ A[f"{mod}.lora_A"]).to(base_t[k].dtype)
                ok &= torch.equal(mer_t[k], exp)
            else:
                untouched &= torch.equal(mer_t[k], base_t[k]) and mer_t[k].dtype == base_t[k].dtype
        check(ok, "merged LoRA tensors == W + (alpha/r) B A in the base dtype")
        check(untouched, "every other tensor (vision, norms, embedding) unchanged, same dtype")
        mem = P.load_model(str(ck), "cpu")
        a = args(ck, mode="lora", lora_rank=4)
        tr = T.setup_trainable(mem, a)
        with torch.no_grad():
            for k, p in tr.items():
                p.copy_(A[k])
        mm = P.load_model(str(d / "merged"), "cpu")
        ex = synthetic_prep()["seqs"][1]
        with torch.no_grad():
            h1, h2 = P.hidden(mem, ex["ids"], "cpu").float(), P.hidden(mm, ex["ids"], "cpu").float()
        rel = float((h1 - h2).norm() / h1.norm())
        check(rel < 3e-2, f"merged model's hidden states == in-memory LoRA model (rel {rel:.1e}, "
              "bf16 rounding of W')")

        # Merge from a checkpoint dir (state.json, no train_config.json): the notebook's
        # intermediate snapshots. The resumed run's last ckpt is its final step.
        man_c = M.merge(ck, d / "resumed" / "ckpt", d / "merged_ckpt")
        mc_t = load_file(str(d / "merged_ckpt" / "model.safetensors"))
        check(not (d / "resumed" / "ckpt" / "train_config.json").exists()
              and man_c["keys_changed"] == man["keys_changed"]
              and all(torch.equal(mc_t[k], mer_t[k]) for k in mer_t),
              "merge reads a ckpt dir (state.json) == merge of final/")

        # Merge (full): trained tensors land in place.
        man = M.merge(ck, d / "full" / "final", d / "merged_full")
        F_ = load_file(str(d / "full" / "final" / "trainable.safetensors"))
        mf = load_file(str(d / "merged_full" / "model.safetensors"))
        check(all(torch.equal(mf[k], F_[k].to(base_t[k].dtype)) for k in F_),
              f"full merge: {man['keys_changed']} trained tensors written in the base dtype")


def test_bench(ck: Path) -> None:
    print("\nbench mode (synthetic sequences)")
    a = args(ck, mode="lora", lora_rank=4, bench_len=40, bench_steps=3, bench_warmup=1, loss="sft+kl")
    info = T.run(a)
    check(len(info["history"]) == 3 and info["tok_s"] > 0 and "hours_per_10M_tokens" in info,
          f"bench: 3 steps, {info['tok_s']} tok/s on CPU")


def test_select() -> None:
    print("\nbuild_sft selection")
    problems = {"a/1": "Find x.", "a/2": "Find y.", "a/3": "Find  z.", "b/9": "Find w."}
    T_ = "think </think> \\boxed{1}"

    def rec(q, s, n, correct=True, trunc=False, text=T_):
        return {"qid": q, "sample": s, "completion_tokens": n, "correct": correct,
                "truncated": trunc, "text": text}
    recs = [rec("a/1", 0, 900), rec("a/1", 1, 500), rec("a/1", 2, 500), rec("a/1", 3, 100, correct=False),
            rec("a/2", 0, 300, trunc=True), rec("a/2", 1, 20000), rec("a/2", 2, 400, text="no close"),
            rec("a/3", 0, 50), rec("b/9", 0, 70), rec("zz/1", 0, 10)]
    # a/3 excluded by text only (different qid, same normalised problem).
    ex_q, ex_t = B.excluded_set([[{"qid": "h/5", "problem": "Find z."}], [{"qid": "b/9", "problem": "?"}]])
    got, drops = B.select_traces(recs, problems, "shortest", 1, 16000, ex_q, ex_t)
    check([(r["qid"], r["sample"]) for r in got] == [("a/1", 1)],
          f"shortest correct, seed tie-break, exclusions: {[(r['qid'], r['sample']) for r in got]}")
    got2, _ = B.select_traces(recs, problems, "all_correct", 1, 16000, set(), set())
    check(sorted((r["qid"], r["sample"]) for r in got2) ==
          [("a/1", 0), ("a/1", 1), ("a/1", 2), ("a/3", 0), ("b/9", 0)], "all_correct")
    check(drops == {"incorrect": 1, "truncated or unclosed": 2, "longer than --max_completion": 1,
                    "excluded (holdout / --exclude_pool)": 2, "problem not in --pools": 1},
          f"drop counts {drops}")


def test_all() -> None:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ck, ck2 = build_tiny_checkpoint(d / "tiny", seed=0), build_tiny_checkpoint(d / "tiny2", seed=1)
        prep = synthetic_prep()
        prep_path = d / "prep.pt"
        torch.save(prep, prep_path)
        test_lora_and_loss(ck, prep)
        test_kl_matches_proxy(ck, ck2, prep)
        test_weights_and_quant()
        test_training_runs(ck, prep_path)
        test_bench(ck)
    test_select()


if __name__ == "__main__":
    test_all()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
