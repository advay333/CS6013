"""The training pipeline behind compress.py: base model -> A2 -> compressed artifact.

compress.py (no flags) runs the stages listed in compression/recipe.json:

  a2        the A2 LoRA adapter: fetched from our public HF dataset (default), or trained here
            from the published SFT set (--train_a2; hours on one GPU)
  merge     A2 merged into the base checkpoint (bf16)
  compress  the compression pipeline on the merged model (compress.py --no_training)
  and, when the recipe has a `recover` section (the 10% build):
  restore   the base build decompressed with this folder's own decompress.py
  teacher   A2's top-K log-probs on the recovery subset of the SFT set
  recover   zero-byte recovery (train.py --mode recover): row scales, norms, raw DeltaNet tensors
  apply     the recovery written back into the artifact (same bytes), then restored
  penalty   the hesitation penalty fitted on the recovered model -> --output_path

Every step is a subprocess with the exact command line the shipped build used, so GPU memory is
released between steps. Each stage writes into <work_dir>/<stage>/ and finishes with a DONE.json;
a rerun skips finished stages (training also resumes from its last checkpoint inside a stage).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import inputs as I

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1]                     # the submission folder (compress.py, decompress.py)


class Runner:
    def __init__(self, work: Path, env: dict | None = None):
        self.work = work
        self.work.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUTF8="1",
                        **(env or {}))

    def done(self, stage: str) -> dict | None:
        p = self.work / stage / "DONE.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def finish(self, stage: str, info: dict, t0: float) -> dict:
        d = {"stage": stage, "minutes": round((time.time() - t0) / 60, 2), **info}
        (self.work / stage / "DONE.json").write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
        print(f"[stages] {stage}: done in {d['minutes']} min", flush=True)
        return d

    def begin(self, stage: str) -> tuple[Path, float]:
        d = self.work / stage
        d.mkdir(parents=True, exist_ok=True)
        print(f"[stages] {stage}: start", flush=True)
        return d, time.time()

    def sh(self, args: list, log: Path) -> None:
        """Run one step; its output goes to the console and to `log`."""
        args = [str(a) for a in args]
        print("[stages] $ " + " ".join(args), flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write("$ " + " ".join(args) + "\n")
            p = subprocess.Popen(args, cwd=str(SUB), env=self.env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            enc = sys.stdout.encoding or "utf-8"
            for line in p.stdout:
                f.write(line)
                sys.stdout.write(line.encode(enc, "replace").decode(enc))   # a console that is not UTF-8
                sys.stdout.flush()
            rc = p.wait()
        if rc != 0:
            raise SystemExit(f"[stages] step failed (exit {rc}); log: {log}")


def py(script: Path) -> list:
    return [sys.executable, str(script)]


def warn_no_fla() -> None:
    if importlib.util.find_spec("fla") is None:
        print("[stages] WARNING: flash-linear-attention is not installed, so training uses the slow "
              "torch path for Gated DeltaNet (~9x slower; the shipped runs had it). Install it into "
              "this venv with:  uv pip install --no-deps fla-core flash-linear-attention einops",
              flush=True)


def base_checkpoint(path: str) -> Path:
    """The base model is --checkpoint_path, a local checkpoint. The course rules say --model_name
    is only a placeholder and must never be used to locate the model, so nothing is downloaded."""
    p = Path(path)
    if not (p / "config.json").exists():
        raise SystemExit(f"--checkpoint_path {path}: not a local checkpoint (no config.json)")
    return p


def sft_prep(R: Runner, recipe: dict) -> Path:
    """The published SFT set as train.py's --seqs file (work/sft/sft.pt), checksum-verified."""
    import torch

    out = R.work / "sft" / "sft.pt"
    if R.done("sft"):
        return out
    d, t0 = R.begin("sft")
    inp = recipe["inputs"]
    prep = I.load_sft(I.fetch(inp["sft"]), inp.get("sft_sha256"))
    torch.save(prep, out)
    R.finish("sft", {"traces": len(prep["seqs"]),
                     "tokens": sum(len(s["ids"]) for s in prep["seqs"]), "source": inp["sft"]}, t0)
    return out


def stage_a2(R: Runner, recipe: dict, base: Path, train: bool, device: str) -> Path:
    a2 = recipe["a2"]
    if not train:
        adapter = I.fetch(recipe["inputs"]["a2_adapter"])
        print(f"[stages] a2: fetched adapter {recipe['inputs']['a2_adapter']} -> {adapter}", flush=True)
        return adapter
    out = R.work / "a2_train"
    if R.done("a2_train"):
        return out / "final"
    seqs = sft_prep(R, recipe)
    d, t0 = R.begin("a2_train")
    warn_no_fla()
    R.sh(py(HERE / "train.py") + ["--model", base, "--seqs", seqs, *a2["train_args"], "--device", device,
                                  "--out_dir", out, "--run", a2["run"], "--resume"], d / "train.log")
    R.finish("a2_train", {"adapter": str(out / "final"), "args": a2["train_args"]}, t0)
    return out / "final"


def stage_merge(R: Runner, base: Path, adapter: Path) -> Path:
    out = R.work / "merge" / "merged"
    if R.done("merge"):
        return out
    d, t0 = R.begin("merge")
    R.sh(py(HERE / "merge.py") + ["--base", base, "--trained", adapter, "--out", out,
                                  "--manifest", d / "manifest.json"], d / "merge.log")
    R.finish("merge", {"base": str(base), "adapter": str(adapter)}, t0)
    return out


def stage_compress(R: Runner, recipe: dict, merged: Path, out: Path, passthrough: list) -> Path:
    if R.done("compress") and (out / "compression_config.json").exists():
        return out
    d, t0 = R.begin("compress")
    c = recipe["compress"]
    shutil.rmtree(out, ignore_errors=True)
    args = py(SUB / "compress.py") + ["--no_training", "--model_name", recipe["model_name"],
                                      "--checkpoint_path", merged, "--output_path", out,
                                      "--technique", c["technique"],
                                      "--technique_config", SUB / c["technique_config"], *passthrough]
    if c.get("head_penalty"):
        args += ["--head_penalty", SUB / c["head_penalty_config"]] if c.get("head_penalty_config") else []
    else:
        args += ["--no_head_penalty"]
    R.sh(args, d / "compress.log")
    R.finish("compress", {"artifact": str(out)}, t0)
    return out


def restore(R: Runner, stage: str, ck: Path) -> Path:
    out = R.work / stage / "restored"
    if R.done(stage):
        return out
    d, t0 = R.begin(stage)
    shutil.rmtree(out, ignore_errors=True)
    R.sh(py(SUB / "decompress.py") + ["--model_name", "Qwen-3.5-4B", "--checkpoint_path", ck,
                                      "--output_path", out], d / "decompress.log")
    R.finish(stage, {"artifact": str(ck), "restored": str(out)}, t0)
    return out


def stage_recover(R: Runner, recipe: dict, merged: Path, base_ck: Path, out: Path, device: str) -> Path:
    import torch

    rc = recipe["recover"]
    base_r = restore(R, "restore_base", base_ck)

    seqs = R.work / "recover_data" / "seqs.pt"
    if not R.done("recover_data"):
        d, t0 = R.begin("recover_data")
        prep = torch.load(sft_prep(R, recipe), weights_only=False)
        excl = set(json.loads(I.fetch(recipe["inputs"]["proxy_qids"]).read_text(encoding="utf-8"))["qids"])
        sub = I.recovery_subset(prep, excl, rc["max_len"], rc["tokens"], rc["seed"])
        torch.save({"seqs": sub["seqs"], "special": sub["special"]}, seqs)
        R.finish("recover_data", {"traces": len(sub["seqs"]), "tokens": sub["tokens"],
                                  "available": sub["available"], "excluded_qids": len(excl)}, t0)

    teacher = R.work / "teacher" / "teacher.pt"
    if not R.done("teacher"):
        d, t0 = R.begin("teacher")
        R.sh(py(HERE / "teacher.py") + ["--model", merged, "--seqs", seqs, "--k", rc["teacher_k"],
                                        "--device", device, "--out", teacher], d / "teacher.log")
        R.finish("teacher", {"k": rc["teacher_k"]}, t0)

    tr = R.work / "recover_train"
    if not R.done("recover_train"):
        d, t0 = R.begin("recover_train")
        warn_no_fla()
        R.sh(py(HERE / "train.py") + ["--model", base_r, "--teacher", teacher, *rc["train_args"],
                                      "--device", device, "--out_dir", tr, "--run", rc["run"], "--resume"],
             d / "train.log")
        R.finish("recover_train", {"trained": str(tr / "final"), "args": rc["train_args"]}, t0)

    rec_ck = R.work / "apply" / "compressed"
    if not R.done("apply"):
        d, t0 = R.begin("apply")
        R.sh(py(HERE / "recovery.py") + ["artifact", "--artifact", base_ck, "--trained", tr / "final",
                                         "--out", rec_ck], d / "apply.log")
        R.finish("apply", {"artifact": str(rec_ck)}, t0)
    rec_r = restore(R, "restore_recovered", rec_ck)

    if not (R.done("penalty") and (out / "compression_config.json").exists()):
        d, t0 = R.begin("penalty")
        shutil.rmtree(out, ignore_errors=True)
        R.sh(py(HERE / "recovery.py") + ["penalty", "--artifact", rec_ck, "--restored", rec_r,
                                         "--config", SUB / recipe["penalty"]["config"], "--code", SUB,
                                         "--device", device, "--out", out], d / "penalty.log")
        R.finish("penalty", {"artifact": str(out)}, t0)
    return out


def build(recipe: dict, model_name: str, checkpoint_path: str, output_path: str, work_dir: str,
          train_a2: bool, device: str, passthrough: list) -> Path:
    """Run the recipe; returns the final artifact directory (= output_path)."""
    recipe = {**recipe, "model_name": model_name}
    R = Runner(Path(work_dir))
    (R.work / "recipe.json").write_text(json.dumps(recipe, indent=1) + "\n", encoding="utf-8")
    out = Path(output_path)
    base = base_checkpoint(checkpoint_path)
    adapter = stage_a2(R, recipe, base, train_a2 or recipe["a2"].get("source") == "train", device)
    merged = stage_merge(R, base, adapter)
    if "recover" not in recipe:
        return stage_compress(R, recipe, merged, out, passthrough)
    base_ck = stage_compress(R, recipe, merged, R.work / "compress" / "compressed", passthrough)
    return stage_recover(R, recipe, merged, base_ck, out, device)
