"""evaluation/sensitivity_sweep.py on a tiny random Qwen3.5, on CPU.

    python tests/test_sensitivity_sweep.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import proxy_kl as P  # noqa: E402
import sensitivity_sweep as S  # noqa: E402
from test_proxy_kl import synthetic_prep  # noqa: E402
from tiny_qwen import build_tiny_checkpoint  # noqa: E402

CODE = ROOT / "Week07" / "Compression_20" / "Submission01"
FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def test_all() -> None:
    rtn_qdq = S.load_rtn_qdq(CODE)
    with tempfile.TemporaryDirectory() as d:
        path = build_tiny_checkpoint(Path(d) / "base")
        model = P.load_model(str(path), "cpu")
        V = model.lm_head.weight.shape[0]
        prep = synthetic_prep(4)
        cache = P.base_pass(model, prep, "cpu", k=V)
        cache["seqs"] = prep

        print("\nunits select the right tensors")
        check(S.unit_tensors(model, "embed", None) == ["model.language_model.embed_tokens.weight"],
              "embed = the (tied) embedding only")
        attn = S.unit_tensors(model, "attn_qkv", None)
        check(len(attn) == 3 and all(".layers.3.self_attn." in n for n in attn), f"attn_qkv: {attn}")
        down = S.unit_tensors(model, "mlp_down", (1, 3))
        check(down == [f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in (1, 2)],
              f"layer band [1, 3): {down}")
        allt = {n for f in S.FAMILIES for n in S.unit_tensors(model, f, None)}
        check(not any(k in n for n in allt for k in ("in_proj_a", "in_proj_b", "conv1d", "norm",
                                                       "A_log", "dt_bias", "visual")),
              "never a pinned DeltaNet control tensor, a norm, or the vision tower")

        print("\nformats")
        w = torch.randn(64, 256)
        t = S.ternary_qdq(w, 128)
        ok = True
        for r in range(64):
            for g in range(2):
                vals = set(t[r, g * 128:(g + 1) * 128].abs().unique().tolist())
                ok &= len(vals - {0.0}) <= 1
                s = max(vals)
                ok &= float(torch.tensor(s).half().float()) == s
        check(ok, "ternary: per group the values are {-s, 0, +s} with s fp16-representable")
        check(torch.equal(S.qdq(w, S.SCHEMES["int3"], rtn_qdq), rtn_qdq(w, 3, 128)),
              "int3 path is exactly the codec-equivalent rtn_qdq")
        e = {k: (S.qdq(w, s, rtn_qdq) - w).norm().item() / w.norm().item()
             for k, s in S.SCHEMES.items()}
        check(e["int4"] < e["int3"] < e["int2"] and e["tern"] > e["int3"],
              f"weight error orders the formats: {({k: round(v, 3) for k, v in e.items()})}")

        print("\nconfigs: no-op, restore, ordering")
        snap = {n: p.detach().clone() for n, p in model.named_parameters()}
        none = S.run_config(model, {"name": "none", "units": []}, prep, cache, "cpu", rtn_qdq)
        check(abs(none["summary"]["kl"]) < 1e-5 and none["tensors"] == 0, "no-op config: KL ~ 0")
        res = {}
        for sname in ("int4", "int2", "tern"):
            cfg = {"name": f"{sname}/ALL", "units": [[f, None, S.SCHEMES[sname]] for f in S.FAMILIES]}
            res[sname] = S.run_config(model, cfg, prep, cache, "cpu", rtn_qdq)
        same = all(torch.equal(p, snap[n]) for n, p in model.named_parameters())
        check(same, "every weight restored bit-exactly after the configs")
        kl = {k: v["summary"]["kl"] for k, v in res.items()}
        check(0 < kl["int4"] < kl["int2"] and kl["int4"] < kl["tern"], f"whole-model KL: {kl}")
        check(res["int2"]["tensors"] == len(allt), f"ALL touches every quantisable tensor "
              f"({res['int2']['tensors']})")
        unit = S.run_config(model, {"name": "u", "units": [["mlp_down", [0, 2], S.SCHEMES["int2"]]]},
                            prep, cache, "cpu", rtn_qdq)
        check(unit["tensors"] == 2 and 0 < unit["summary"]["kl"] < kl["int2"],
              f"a unit alone costs less than the whole model ({unit['summary']['kl']:.4f})")
        check(set(unit["per_trace"]) == {s["key"] for s in prep["seqs"]}, "per-trace values kept")

        plan = S.default_plan(4, 2)
        names = [c["name"] for c in plan]
        check(len(names) == len(set(names)) == 1 + 4 * (8 * 2 + 1) + 4,
              f"default plan: {len(names)} unique configs")

        print("\nCLI: plan file, shard, resume")
        torch.save(cache, Path(d) / "cache.pt")
        pl = Path(d) / "plan.json"
        pl.write_text(json.dumps(plan[:3]), encoding="utf-8")
        out = Path(d) / "sweep.json"
        cmd = [sys.executable, str(ROOT / "evaluation" / "sensitivity_sweep.py"), "--cache",
               str(Path(d) / "cache.pt"), "--model", str(path), "--code", str(CODE),
               "--traces", "3", "--plan", str(pl), "--out", str(out), "--device", "cpu"]
        r1 = subprocess.run(cmd + ["--shard", "0/2"], capture_output=True, text=True)
        got = json.loads(out.read_text())
        check(r1.returncode == 0 and set(got["configs"]) == {plan[0]["name"], plan[2]["name"]}
              and got["meta"]["traces"] == 3, f"shard 0/2 runs configs 0 and 2 on 3 traces "
              f"({sorted(got['configs'])}) {r1.stderr[-300:]}")
        r2 = subprocess.run(cmd + ["--resume"], capture_output=True, text=True)
        got = json.loads(out.read_text())
        check(r2.returncode == 0 and len(got["configs"]) == 3 and r2.stdout.count("skipped") == 2,
              "resume runs only the missing config")


if __name__ == "__main__":
    test_all()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
