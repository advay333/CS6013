"""tools/allocate_bits.py: the knapsack is optimal, and its recipes price under target.

    python tests/test_allocate_bits.py
"""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import allocate_bits as A  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def test_knapsack_optimal() -> None:
    print("knapsack vs exhaustive search on random instances:")
    rng = random.Random(0)
    ok = True
    for trial in range(30):
        n = rng.randint(2, 6)
        units = [{"loss": {o: rng.random() * (4 - b) for b, o in enumerate(("i2", "i3", "i4"))}}
                 for _ in range(n)]
        costs = [{"i2": rng.randint(1, 4) * A.MIB, "i3": rng.randint(4, 7) * A.MIB,
                  "i4": rng.randint(7, 10) * A.MIB} for _ in range(n)]
        budget = rng.randint(n * 2, n * 9) * A.MIB
        best = None
        for combo in itertools.product(("i2", "i3", "i4"), repeat=n):
            c = sum(costs[i][o] for i, o in enumerate(combo))
            if c <= budget:
                v = sum(units[i]["loss"][o] for i, o in enumerate(combo))
                best = v if best is None or v < best else best
        try:
            got = A.knapsack(units, costs, budget)
            v = sum(units[i]["loss"][o] for i, o in enumerate(got))
            c = sum(costs[i][o] for i, o in enumerate(got))
            ok &= best is not None and abs(v - best) < 1e-12 and c <= budget
        except SystemExit:
            ok &= best is None
    check(ok, "30 random instances: DP loss == exhaustive optimum, never over budget")


def fake_sweep(path: Path, sensitive: str) -> None:
    cfgs = {}
    for o, base in (("int2", 0.02), ("int3", 0.004), ("int4", 0.0008)):
        for fam in A.LAYER_FAMILIES:
            for lo in range(0, 32, 8):
                kl = base * (8 if fam == sensitive else 1)
                cfgs[f"{o}/{fam}/L{lo}-{lo + 7}"] = {"summary": {"kl": kl}}
    path.write_text(json.dumps({"configs": cfgs}), encoding="utf-8")


def test_end_to_end() -> None:
    print("\nallocation on the real 4B tensor manifest:")
    with tempfile.TemporaryDirectory() as d:
        sweep = Path(d) / "sweep.json"
        fake_sweep(sweep, "mlp_down")
        out = Path(d) / "a20.json"
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "allocate_bits.py"), "--sweep",
                            str(sweep), "--target_pct", "20", "--keep_rows",
                            str(ROOT / "data" / "vocab" / "keep_ids_usage.json"), "--out", str(out)],
                           capture_output=True, text=True)
        check(r.returncode == 0 and out.exists(), "recipe written" + ("" if r.returncode == 0
                                                                      else f": {r.stderr[-500:]}"))
        if r.returncode:
            return
        print("\n".join("        " + l for l in r.stdout.splitlines()[-14:]))
        rec = json.loads(out.read_text())
        down = [x["scheme"]["bits"] for x in rec["rules"] if x["match"].endswith("mlp.down_proj.weight")]
        other = [x["scheme"]["bits"] for x in rec["rules"] if x["match"].endswith("mlp.gate_proj.weight")]
        check(len(down) == 32 and min(down) >= max(other),
              f"the 8x more sensitive family gets at least as many bits everywhere "
              f"(down {sorted(set(down))}, gate {sorted(set(other))})")
        check(rec["rules"][0]["scheme"]["kind"] == "keep" and
              any(x["match"] == "*linear_attn.A_log" for x in rec["rules"][:8]),
              "pinned DeltaNet control rules come first")
        emb = [x for x in rec["rules"] if x["match"] == "*embed_tokens.weight"][0]["scheme"]
        check(emb.get("keep_rows", "").endswith("keep_ids_usage.json") and emb["group_size"] == 64,
              "embedding: pruned rows, int3 g64")
        pb = A.load_pb()
        mod = pb._import_from(A.CODE)
        frac = pb.price(mod["load_recipe"](out), pb.shapes_from_manifest(A.MANIFEST), mod)["size_frac"]
        check(frac * 100 <= 19.75 and frac * 100 > 18.5,
              f"re-priced independently: {100 * frac:.3f}% (limit 19.75, budget used)")


if __name__ == "__main__":
    test_knapsack_optimal()
    test_end_to_end()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
