"""compress.py's training pipeline (compression/training/) in both Final submissions.

Checks:
  * the DEFAULTS match the submitted artifacts' metadata (tests/fixtures/shipped_final_{10,20}.json):
    technique config, recipe rules, head-penalty tokens / bias / calibration, and the 10% recovery
    and A2 train arguments as train.py parses them;
  * the training package is identical in both folders and its copies match the repo's code
    (training/train.py, training/merge.py, tools/apply_recovery.py, evaluation/proxy_kl.py) apart
    from import paths and usage text;
  * inputs: hf:// specs must be pinned; the SFT JSONL round-trips; recovery_subset reproduces the
    shipped 10%'s recovery data (results/fin_q3_train_seqs.pt) when the local files exist;
  * end to end on a tiny Qwen3.5 on CPU: compress.py with a tiny recipe runs every stage (A2 trained
    here, merge, compress, restore, teacher, recover, apply, penalty), the output restores with the
    folder's decompress.py and carries the recovery and the penalty; a rerun skips every stage;
    --train_a2 off fetches the adapter (a local spec) instead.

    python tests/test_compress_training.py
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBS = {t: ROOT / "Final" / f"Compression_{t}" / "Submission01" for t in (10, 20)}
FIX = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SUBS[10]))

from compression.training import inputs as I  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def strip_keep_rows(recipe: dict) -> dict:
    r = json.loads(json.dumps(recipe))
    for rule in r.get("rules", []):
        kr = rule.get("scheme", {}).get("keep_rows")
        if kr:
            rule["scheme"]["keep_rows"] = Path(kr).name
    return r


def train_parse(argv: list) -> object:
    sys.path.insert(0, str(SUBS[10] / "compression" / "training"))
    import train as T

    return T.parse(["--model", "x", *argv])


# ------------------------------------------------------------------ defaults
def test_defaults() -> None:
    print("defaults vs the submitted artifacts:")
    for t, sub in SUBS.items():
        shipped = load(FIX / f"shipped_final_{t}.json")
        sc = shipped["technique"]["config"]
        rec = load(sub / "compression" / "recipe.json")
        tc = load(sub / rec["compress"]["technique_config"])
        check(rec["compress"]["technique"] == shipped["technique"]["name"] == "gptqv2", f"{t}%: technique gptqv2")
        for k in ("calibration", "use_awq", "alpha", "percdamp", "blocksize", "awq_grid", "awq_exclude"):
            check(tc[k] == sc[k], f"{t}%: technique config {k} = {sc[k]!r}")
        check(tc["calib_samples"] == sc["calib_batches"], f"{t}%: calib_samples = shipped calib_batches")
        recipe = load(sub / "compression" / "techniques" / "gptqv2" / tc["recipe"])
        check(strip_keep_rows(recipe) == strip_keep_rows(sc["recipe"]),
              f"{t}%: {tc['recipe']} equals the shipped recipe ({len(recipe['rules'])} rules)")
        hp = load(sub / rec.get("penalty", {}).get("config", "compression/head_penalty.json"))
        sh = shipped["head_penalty"]
        check(sorted(int(k) for k in hp["tokens"]) == sorted(sh["tokens"])
              and set(hp["tokens"].values()) == set(sh["bias"]),
              f"{t}%: penalty tokens at b = {sh['bias'][0]}")
        for k, v in sh["config"].items():
            check(hp[k] == v, f"{t}%: head_penalty.json {k} = {v!r}")
        check(rec["compress"]["head_penalty"] == ("recovery" not in shipped or not shipped["recovery"]),
              f"{t}%: penalty {'in the compress pass' if t == 20 else 'after recovery'}")
        a2 = train_parse(rec["a2"]["train_args"])
        check((a2.mode, a2.lora_rank, a2.lr, a2.loss, a2.close_window, a2.close_weight, a2.max_steps) ==
              ("lora", 32, 2e-4, "sft", 256, 2.0, 0) and rec["a2"]["run"] == "a2f153_c24k_r32_lr2e-04_cw256x2_s0",
              f"{t}%: A2 train args match the run name a2f153_c24k_r32_lr2e-04_cw256x2_s0")
        check(rec["a2"]["source"] == "fetch", f"{t}%: A2 adapter fetched by default")
    rec10 = load(SUBS[10] / "compression" / "recipe.json")
    sr = load(FIX / "shipped_final_10.json")["recovery"]["train_config"]
    a = train_parse(rec10["recover"]["train_args"])
    got = {"mode": a.mode, "families": a.families, "recover_lora_rank": a.recover_lora_rank,
           "recover_norms": a.recover_norms, "recover_extra": a.recover_extra, "loss": a.loss,
           "qat_bits": a.qat_bits, "lora_rank": a.lora_rank, "run": rec10["recover"]["run"]}
    check(all(got[k] == sr[k] for k in got), f"10%: recovery train_config matches the shipped one {got}")
    check((a.lr, a.tokens_per_step, a.warmup, a.max_len, rec10["recover"]["teacher_k"], rec10["recover"]["tokens"])
          == (3e-4, 65536, 10, 20001, 32, 12_000_000), "10%: Q3 recovery knobs (lr, tokens/step, warmup, K, 12M)")


def test_copies() -> None:
    print("training package copies:")
    t10, t20 = (SUBS[t] / "compression" / "training" for t in (10, 20))
    files = sorted(p.name for p in t10.glob("*.py"))
    check(files == sorted(p.name for p in t20.glob("*.py"))
          and all((t10 / f).read_bytes() == (t20 / f).read_bytes() for f in files),
          f"identical in both folders ({', '.join(files)})")

    def lines(p):
        return p.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()

    import difflib

    # train.py: the usage line without the private hub repo, and the import of load_model/text_model;
    # recovery.py: its usage text only
    for mine, theirs, allowed in (("train.py", ROOT / "training" / "train.py", 9),
                                  ("merge.py", ROOT / "training" / "merge.py", 0),
                                  ("recovery.py", ROOT / "tools" / "apply_recovery.py", 11)):
        d = [x for x in difflib.unified_diff(lines(theirs), lines(t10 / mine), n=0)
             if x[:1] in "+-" and not x.startswith(("+++", "---"))]
        check(len(d) <= allowed, f"{mine}: {len(d)} changed lines vs {theirs.relative_to(ROOT)} (<= {allowed})")
    src = (ROOT / "evaluation" / "proxy_kl.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    block = src[src.index("# ------------------------------------------------------------------ model"):
                src.index("# ------------------------------------------------------------------ candidate")]
    check(block.rstrip() in (t10 / "teacher.py").read_text(encoding="utf-8"),
          "teacher.py carries proxy_kl's model + base-pass code verbatim")
    for t, sub in SUBS.items():
        dec = (sub / "decompress.py").read_text(encoding="utf-8") + "".join(
            p.read_text(encoding="utf-8") for p in (sub / "decompression").rglob("*.py"))
        check("training" not in dec.replace("training-free", ""), f"{t}%: decompress never imports the training code")


def test_inputs() -> None:
    print("inputs:")
    for spec in ("hf://advay333/23B1225-cs6013-traces@PIN/final_compress/a2_sft.jsonl",
                 "hf://advay333/23B1225-cs6013-traces@main/x", "hf://repo-without-owner@" + "a" * 40 + "/x"):
        try:
            I.parse_spec(spec)
            check(False, f"{spec} rejected")
        except ValueError:
            check(True, f"unpinned / malformed spec rejected: {spec[:60]}")
    check(I.parse_spec("hf://o/r@" + "b" * 40 + "/d/") == ("o/r", "b" * 40, "d/"), "pinned folder spec parses")
    for t, sub in SUBS.items():
        r = load(sub / "compression" / "recipe.json")
        pinned = all("@PIN/" not in v for v in r["inputs"].values()) and r["inputs"]["sft_sha256"] != "PIN"
        print(f"  NOTE  {t}%: inputs {'pinned' if pinned else 'NOT pinned yet (tools/publish_compress_inputs.py)'}")
    with tempfile.TemporaryDirectory() as d:
        prep = {"special": {"think_end": 7, "im_end": 8},
                "seqs": [{"key": f"q{i}#0", "qid": f"q{i}", "ids": list(range(i + 3)), "start": 1} for i in range(5)]}
        p = Path(d) / "s.jsonl"
        I.write_sft(prep, p)
        check(I.load_sft(p, I.sha256(p)) == prep, "SFT JSONL round-trips (checksum verified)")
        try:
            I.load_sft(p, "0" * 64)
            check(False, "a wrong checksum is refused")
        except SystemExit:
            check(True, "a wrong checksum is refused")
    sft, q3 = ROOT / "results" / "fin_a2_data_f153_c24k_sft.pt", ROOT / "results" / "fin_q3_train_seqs.pt"
    p1 = ROOT / "results" / "fin_p1_proxy_seqs.pt"
    if sft.exists() and q3.exists() and p1.exists():
        import torch

        prep = torch.load(sft, weights_only=False)
        excl = {s["qid"] for s in torch.load(p1, weights_only=False)["seqs"]}
        sub = I.recovery_subset(prep, excl, 20000, 12_000_000, 0)
        ref = torch.load(q3, weights_only=False)["seqs"]
        check([s["key"] for s in sub["seqs"]] == [s["key"] for s in ref],
              f"recovery_subset reproduces the shipped 10%'s recovery data ({len(ref)} traces, {sub['tokens']:,} tokens)")
    else:
        print("  SKIP  recovery_subset vs results/fin_q3_train_seqs.pt (local files absent)")


# ------------------------------------------------------------------ end to end (tiny, CPU)
def install_tokenizer(d: Path) -> None:
    """A real character-level tokenizer for the tiny checkpoint (the penalty fit tokenises)."""
    from tokenizers import Tokenizer, models

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, **{c: i + 3 for i, c in enumerate(chars)}}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tk.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    tk.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "chat_template": "{{ messages }}"}),
        encoding="utf-8")


def tiny_inputs(d: Path) -> dict:
    from tiny_qwen import TINY_RECIPE, build_tiny_checkpoint

    base = d / "base"
    build_tiny_checkpoint(base)
    install_tokenizer(base)
    rng = random.Random(0)
    seqs = []
    for i in range(10):
        start = rng.randint(5, 12)
        body = [rng.randint(3, 497) for _ in range(rng.randint(40, 90))]
        seqs.append({"key": f"q{i}#0", "qid": f"q{i}", "ids": [rng.randint(3, 497) for _ in range(start)]
                     + body + [498] + [rng.randint(3, 497) for _ in range(5)] + [499], "start": start})
    I.write_sft({"special": {"think_end": 498, "im_end": 499}, "seqs": seqs}, d / "sft.jsonl")
    (d / "proxy.json").write_text(json.dumps({"qids": ["q0", "q1"]}), encoding="utf-8")
    calib = d / "calib.jsonl"
    with open(calib, "w", encoding="utf-8") as f:
        for i in range(8):
            text = "<|im_start|>user\nfind x<|im_start|>assistant\n" + "".join(
                rng.choice("abcdefgh ijk Wait 0123456789") for _ in range(200))
            f.write(json.dumps({"text": text}) + "\n")
    (d / "tiny_recipe.json").write_text(json.dumps(TINY_RECIPE), encoding="utf-8")
    (d / "rtn.json").write_text(json.dumps({"name": "rtn", "recipe": str(d / "tiny_recipe.json")}), encoding="utf-8")
    (d / "hp.json").write_text(json.dumps({"tokens": {"17": -5.0, "99": -5.0}, "calibration": str(calib),
                                           "n_seqs": 4, "seq_len": 128, "seed": 42, "max_std": 50.0}),
                               encoding="utf-8")
    return {"base": base, "recipe": {
        "name": "tiny", "inputs": {"a2_adapter": "", "sft": str(d / "sft.jsonl"),
                                   "sft_sha256": I.sha256(d / "sft.jsonl"), "proxy_qids": str(d / "proxy.json")},
        "a2": {"source": "fetch", "run": "a2tiny",
               "train_args": ["--mode", "lora", "--lora_rank", "4", "--lr", "1e-3", "--loss", "sft", "--epochs", "1",
                              "--max_len", "200", "--tokens_per_step", "250", "--save_every", "1",
                              "--close_window", "8", "--close_weight", "2.0"]},
        "compress": {"technique": "rtn", "technique_config": str(d / "rtn.json"), "head_penalty": False},
        "recover": {"run": "rectiny", "tokens": 300, "max_len": 200, "seed": 0, "teacher_k": 8,
                    "train_args": ["--loss", "kl", "--mode", "recover", "--recover_extra", "--lr", "1e-3",
                                   "--epochs", "1", "--max_len", "201", "--tokens_per_step", "150", "--warmup", "1",
                                   "--save_every", "1"]},
        "penalty": {"config": str(d / "hp.json")}}}


def compress(sub: Path, recipe: Path, base: Path, out: Path, *extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(sub / "compress.py"), "--model_name", "tiny",
                           "--checkpoint_path", str(base), "--output_path", str(out), "--recipe", str(recipe),
                           "--target_pct", "0", "--device", "cpu", *extra],
                          cwd=str(sub), capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_end_to_end() -> None:
    print("end to end on a tiny Qwen3.5 (CPU):")
    sub = SUBS[10]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        t = tiny_inputs(d)
        rp = d / "recipe.json"
        rp.write_text(json.dumps(t["recipe"]), encoding="utf-8")
        out = d / "out"
        r = compress(sub, rp, t["base"], out, "--train_a2")
        if r.returncode != 0:
            print(r.stdout[-4000:], r.stderr[-4000:])
        check(r.returncode == 0, "compress.py --train_a2 runs every stage")
        work = Path(f"{out.resolve()}.work")
        stages = ["sft", "a2_train", "merge", "compress", "restore_base", "recover_data", "teacher",
                  "recover_train", "apply", "restore_recovered", "penalty"]
        check(all((work / s / "DONE.json").exists() for s in stages), f"DONE.json for {len(stages)} stages")
        meta = load(out / "compression_config.json") if (out / "compression_config.json").exists() else {}
        check(meta.get("recovery", {}).get("train_config", {}).get("recover_extra") is True,
              "output carries the recovery (recover_extra)")
        check(meta.get("head_penalty", {}).get("bias") == [-5.0, -5.0], "output carries the penalty at b = -5")
        rd = load(work / "recover_data" / "DONE.json")
        check(rd["excluded_qids"] == 2 and rd["tokens"] >= 300, f"recovery data: {rd['traces']} traces, P1 qids out")
        res = d / "restored"
        r2 = subprocess.run([sys.executable, str(sub / "decompress.py"), "--model_name", "tiny",
                             "--checkpoint_path", str(out), "--output_path", str(res)],
                            cwd=str(sub), capture_output=True, text=True)
        cfg = load(res / "config.json") if (res / "config.json").exists() else {}
        check(r2.returncode == 0 and cfg.get("tie_word_embeddings") is False,
              "the folder's decompress.py restores it with an untied, penalised head")
        r3 = compress(sub, rp, t["base"], out, "--train_a2")
        check(r3.returncode == 0 and r3.stdout.count("[stages] $") == 0, "a rerun skips every finished stage")
        # fetch mode: the adapter from the first run as a local spec, fresh work dir
        t["recipe"]["inputs"]["a2_adapter"] = str(work / "a2_train" / "final")
        rp.write_text(json.dumps(t["recipe"]), encoding="utf-8")
        out2 = d / "out2"
        r4 = compress(sub, rp, t["base"], out2)
        check(r4.returncode == 0 and "fetched adapter" in r4.stdout
              and not (Path(f"{out2.resolve()}.work") / "a2_train").exists(),
              "default (no --train_a2) fetches the adapter and trains nothing for A2")
        m1, m2 = (load(o / "compression_config.json") for o in (out, out2)) if r4.returncode == 0 else ({}, {})
        check(m1.get("size") == m2.get("size"), "same adapter -> same artifact size")
        # the 20% shape, in the 20% folder: no recovery, the penalty fitted inside the compress pass
        r20 = {k: v for k, v in t["recipe"].items() if k not in ("recover", "penalty")}
        r20["compress"] = {**r20["compress"], "head_penalty": True, "head_penalty_config": str(d / "hp.json")}
        rp20 = d / "recipe20.json"
        rp20.write_text(json.dumps(r20), encoding="utf-8")
        out3 = d / "out20"
        r6 = compress(SUBS[20], rp20, t["base"], out3)
        if r6.returncode != 0:
            print(r6.stdout[-3000:], r6.stderr[-3000:])
        m3 = load(out3 / "compression_config.json") if r6.returncode == 0 else {}
        w3 = Path(f"{out3.resolve()}.work")
        check(r6.returncode == 0 and m3.get("head_penalty", {}).get("bias") == [-5.0, -5.0]
              and "recovery" not in m3 and not (w3 / "teacher").exists(),
              "20% shape: A2 -> merge -> compress with the penalty in the same pass, no recovery stages")
        r5 = subprocess.run([sys.executable, str(sub / "compress.py"), "--model_name", "tiny", "--checkpoint_path",
                             str(t["base"]), "--output_path", str(d / "x"), "--no_head_penalty"],
                            cwd=str(sub), capture_output=True, text=True)
        check(r5.returncode != 0 and "only apply with --no_training" in r5.stderr,
              "single-pass flags without --no_training are refused")


def main() -> None:
    test_defaults()
    test_copies()
    test_inputs()
    test_end_to_end()
    print(f"\n{'ALL PASS' if not FAIL else f'{FAIL} FAILED'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
