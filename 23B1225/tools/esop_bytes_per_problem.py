"""ESOP dump, section H4: batch-1 decode bytes moved per problem, from SAVED generations.

Per record with prompt P and completion T tokens, decode steps t = 1..T read
    weights W + recurrent DeltaNet state S + KV of (P + t - 1) context tokens.
    bytes = T*(W + S) + KV * (T*P + T*(T-1)/2)
Prefill, activations, the state WRITE and sampling are excluded. W is the served dense bf16 checkpoint
(identical for every config, since decompress.py restores bf16) and, separately, a hypothetical
"read in compressed form" W = size_frac x 8,652,709,376 B (graders' denominator).
Usage: python tools/esop_bytes_per_problem.py > results/esop/bytes_per_problem.json
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
pt = json.load(open(R / "esop" / "param_traffic.json"))
W = pt["served_weight_bytes_per_decode_token"]
S = pt["deltanet_recurrent_state_bytes_total"] + pt["deltanet_conv_state_bytes_total"]
KV = pt["kv_bytes_per_context_token"]
DEN = 8.0585 * 2**30  # graders: size_frac = text_bytes / 1024**3 / 8.0585 (size_check.py, eval.sh ORIGINAL_TEXT_GB)
SIZE = {  # size_frac from the log (EXPERIMENT_LOG.md) / t11 / t10
    "base": 1.0, "W06_S01_20": 0.19356, "W06_S02_20": 0.19368, "C1_alloc": 0.19519, "W07_S01_20": 0.19519,
    "W07_S02_20": 0.19200, "T1_twin": 0.19200, "W06_S01_40": 0.36801, "W06_S02_40": 0.36813, "W05_gptq40": 0.36801,
}
W6 = lambda p: [f"{p}_aime24.json", f"{p}_aime25.json", f"{p}_math500hard.json"]
groups = {
    "dev": {"base": (["w07t_base_dev_s0of2.json", "w07t_base_dev_s1of2.json"], {42, 43}),
            **{m: ([f"w07t_{m}_dev.json"], None) for m in ["W06_S01_20", "W06_S02_20", "C1_alloc", "W07_S01_20",
                                                          "W07_S02_20", "T1_twin", "W06_S01_40", "W06_S02_40"]}},
    "w06set": {"base": ([f"w05t_base_{s}_seed42.json" for s in ("aime24", "aime25", "math500hard")], None),
               "W05_gptq40": (W6("w05e_gptq40"), None), "W06_S01_40": (W6("w06e_gptqv240"), None),
               "W06_S02_40": (W6("w06e_s02awq40"), None), "W06_S01_20": (W6("w06e_gptqv220"), None),
               "W06_S02_20": (W6("w06e_s02awq20"), None)},
    "hmmt_base": {"base": (["fint_base_hmmt.json"], None)},
}
out = {"W_served": W, "S_state": S, "KV_per_token": KV, "groups": {}}
for g, ms in groups.items():
    out["groups"][g] = {}
    for m, (files, seeds) in ms.items():
        recs = []
        for f in files:
            for r in json.load(open(R / f, encoding="utf-8"))["records"]:
                if r.get("text") is None or (seeds and int(r["seed"]) not in seeds):
                    continue
                recs.append(r)
        wb = kvb = 0
        for r in recs:
            T, P = int(r["completion_tokens"]), int(r["prompt_tokens"])
            wb += T
            kvb += KV * (T * P + T * (T - 1) / 2)
        n = len(recs)
        nc = sum(str(r["correct"]) == "True" for r in recs)
        w_hyp = W if m.startswith("base") else SIZE[m] * DEN  # base: uncompressed = served
        tot_served = wb * (W + S) + kvb
        tot_hyp = wb * (w_hyp + S) + kvb
        out["groups"][g][m] = {
            "records": n, "correct": nc, "decode_tokens": wb,
            "weight_share_of_served_bytes": round(wb * W / tot_served, 4),
            "kv_share_of_served_bytes": round(kvb / tot_served, 4),
            "served_GB_per_problem_sample": round(tot_served / n / 1e9, 1),
            "served_GB_per_correct": round(tot_served / nc / 1e9, 1) if nc else None,
            "kv_GB_per_problem_sample": round(kvb / n / 1e9, 1),
            "hypothetical_compressed_read_GB_per_problem_sample": round(tot_hyp / n / 1e9, 1),
            "hypothetical_compressed_read_GB_per_correct": round(tot_hyp / nc / 1e9, 1) if nc else None,
        }
json.dump(out, sys.stdout, indent=1)
