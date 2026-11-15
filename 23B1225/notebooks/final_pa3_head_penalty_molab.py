# MoLab runbook - CS6013 final phase, Phase 2 step 1 (M-A3): the hesitation penalty IN THE WEIGHTS.
#
# WHY: E2 showed a request-side logit penalty on Wait / " Wait" / " wait" / Actually /
# " Actually" / Maybe (-3, "hes_m3") lifts BASE from 0.477 to 0.536 on hmmt_eval (+5.9, p 0.037)
# by cutting truncation 0.487 -> 0.350. The graders send their own request, so the shippable
# form is a weight edit; the TAs ALLOW changing the head weights for this (2026-11-15).
# E5 showed ALL of our 20% model's loss is termination, so it may gain more than base.
# This run answers, under the PLAIN graders' request (no logit_bias anywhere):
#   * W08 S02 20% + head penalty  vs  W08 S02 (E5 traces, same seeds)  and vs base;
#   * base + head penalty         vs  base (P0.2)  and vs E2's request-side hes_m3
#     (does the weight edit reproduce the request-side effect at scale?).
#
# Mechanism (tools/head_bias.py, tested in tests/test_head_bias.py): untie the head
# (config tie_word_embeddings=false, lm_head.weight = the model's own embedding) and add
# b * u to the rows of the penalised tokens; u is refitted ON EACH MODEL's hidden states
# (least squares H u = 1 on the P1 proxy traces), so h.u ~ 1 and the edit acts as a
# constant logit bias b. E2 measured h.u = 0.999 +/- 0.029 on base; the per-model fit is
# reported again here. The input embedding is untouched. In a submission, decompress.py
# would write exactly this head (u + biases are a few KB of side data).
#
# Stages (skip / resume as before; HF dataset dir final_a3/<stage>/, DONE.json):
#   a3_w08s02_hes_m3   restore W08 S02, fit u, build, serve, hmmt_eval x 2   ~1.7 h
#   a3_base_hes_m3     fit u on base, build, serve, hmmt_eval x 2           ~1.5 h
# W08 S02 first: it is the question that matters for the submission.
#
#   1   helpers + stages        2   repo + HF        3   graders' venv + vLLM
#   4   training venv + base + reference traces
#   5   stage runner            6   the two stages
#   7   summary                                  <- SEND BACK the printed report
#   8   what to commit
#
# Needs HF_TOKEN (write) in a scratch cell, never in this file.
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers + stages
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

FORCE = set()                     # stage names to redo even if DONE on HF
PENALTY = {"13784": -3.0, "13428": -3.0, "3655": -3.0,      # Wait, " Wait", " wait"
           "50821": -3.0, "32645": -3.0, "20734": -3.0}     # Actually, " Actually", Maybe  (= E2 hes_m3)
PEN_NAME = "hes_m3"


def sh(cmd, cwd=None, check=False, quiet=False, env=None, timeout=None):
    """Run a shell command; print output. marimo has no ! magic."""
    print(f"$ {cmd}")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, env=env, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) \
            else (e.stdout or ""), -9
    if not quiet:
        print(out)
    print(f"(exit {rc}, {time.time() - t0:.0f}s)")
    if check and rc != 0:
        raise RuntimeError(f"exit {rc}: {cmd}")
    return out


def run_logged(cmd, log, cwd=None, env=None):
    print(f"$ {cmd}\n  (log: {log})")
    t0 = time.time()
    with open(log, "a") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    print(f"(exit {p.returncode}, {mins:.1f} min)")
    return {"rc": p.returncode, "minutes": round(mins, 2)}


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo + HF
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git fetch -q origin && git checkout -q main && git pull -q", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}", check=True)
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
sh("git log -1 --oneline", cwd=REPO)
for _f in ("tools/head_bias.py", "notebooks/final_pa3_head_penalty_molab.py"):
    assert (WORK / _f).exists(), f"{_f} missing - push the Phase 2 step 1 commit first"

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"
HF = HfApi(token=os.environ["HF_TOKEN"])
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRAIN_REPO = "advay333/23B1225-cs6013-train"
STAGE_DIR = "final_a3"


def stage_done(name):
    if name in FORCE:
        return False
    return HF.file_exists(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json", repo_type="dataset")


def stage_push(name, files, info):
    """Files + DONE.json in ONE commit (no DONE without its files)."""
    ops = [CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{name}/{Path(f).name}", path_or_fileobj=str(f))
           for f in files if Path(f).exists()]
    missing = [str(f) for f in files if not Path(f).exists()]
    done = {"stage": name, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "files": [Path(f).name for f in files if Path(f).exists()], "missing": missing, **info}
    ops.append(CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{name}/DONE.json",
                                  path_or_fileobj=json.dumps(done, indent=1).encode()))
    HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final A3 stage {name}")
    print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
    """A file from HF to a local path (skipped if already there)."""
    dest = Path(dest)
    if not dest.exists():
        dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
    return dest


STAGES = [f"a3_w08s02_{PEN_NAME}", f"a3_base_{PEN_NAME}"]
print({s: ("DONE" if stage_done(s) else "todo") for s in STAGES})

# ---------------------------------------------------------------- cell 3: graders' venv + vLLM
import requests

UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not GRADER_REPO.exists():
    sh(f"{sys.executable} -m pip install -q -U uv")
    sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)


def _cu13():
    return sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})


if not (GRADER_REPO / ".venv" / "bin" / "python").exists() or not _cu13():
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = _cu13()
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}


def kill_stale():
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)
    time.sleep(5)


def serve(model, log, port=8000, gpu_util=0.90, max_num_seqs=96, wait_s=1800):
    """The graders' launch line (only memory knobs differ)."""
    kill_stale()
    cmd = [GPY, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
           "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
           "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
    env["PATH"] = str(Path(GPY).parent) + os.pathsep + env.get("PATH", "")
    env.update(SERVER_ENV)
    print(" ".join(cmd))
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for i in range(wait_s // 10):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"server up after ~{i * 10}s")
                return p
        except Exception:
            pass
        if p.poll() is not None:
            print("SERVER DIED")
            tail(log, 80)
            return None
        time.sleep(10)
    print("timed out; inspect", log)
    return None


# ---------------------------------------------------------------- cell 4: training venv + base + references
TV = Path.home() / "venv_train"
TPY = str(TV / "bin" / "python")
if not Path(TPY).exists():
    sh(f"{UV_ENV} uv venv --python 3.12 {TV}", check=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --index-strategy unsafe-best-match "
       "--extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0 "
       "transformers==5.16.1 accelerate==1.14.0 safetensors==0.8.0 huggingface-hub==1.29.0 "
       "tokenizers==0.23.1 numpy==2.2.6 pyyaml einops", check=True, quiet=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --no-deps fla-core flash-linear-attention", quiet=True)
TENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
BASE = snapshot_download("Qwen/Qwen3.5-4B")
SEQS = fetch("p1_artifacts/fin_p1_proxy_seqs.pt", "results/fin_p1_proxy_seqs.pt", TRAIN_REPO, "model")
REF = {   # reference traces, all hmmt_eval with the graders' request, seeds 42-43 used
    "base": fetch("final_p02/fint_base_hmmt.json", "results/fint_base_hmmt.json"),
    "w08s02": fetch("final_p1/e5_w08s02_hmmt/fint_e5_w08s02_hmmt.json", "results/fint_e5_w08s02_hmmt.json"),
    "base_req_hes_m3": fetch("final_e2/e2_hes_m3/fint_e2_hes_m3.json", "results/fint_e2_hes_m3.json"),
}
print("references:", {k: str(v) for k, v in REF.items()})


# ---------------------------------------------------------------- cell 5: stage runner
def restore_w08s02():
    """W08 S02 restored exactly as the graders would (its own uv venv, offline decompress)."""
    root = WORK / "artifacts" / "a3_w08s02"
    gh = "23B1225/Week08/Compression_20/Submission02"
    restored = root / "restored"
    if (restored / "config.json").exists():
        return restored
    sh(f"rm -rf {root}")
    root.mkdir(parents=True)
    sh(f"git archive origin/main {gh} | tar -x -C {root}", cwd=REPO, check=True)
    sub = root / gh
    ck = snapshot_download("advay333/23B1225-Week08-Compression20-Submission02", local_dir=str(root / "compressed"))
    assert run_logged(f"{UV_ENV} bash -lc 'cd \"{sub}\" && uv sync'", "logs/fin_a3_uv_sync.log")["rc"] == 0
    r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 "
                   f"{sub / '.venv' / 'bin' / 'python'} decompress.py --model_name Qwen-3.5-4B "
                   f"--checkpoint_path {ck} --output_path {restored}", "logs/fin_a3_decompress.log", cwd=sub)
    tail("logs/fin_a3_decompress.log", 5)
    assert r["rc"] == 0, "decompress failed; read logs/fin_a3_decompress.log"
    return restored


def run_stage(label, model_dir, refs, size=None):
    """Fit u on model_dir, build the untied penalised head, serve, generate, compare, push."""
    stage = f"a3_{label}_{PEN_NAME}"
    tag = f"{label}_{PEN_NAME}"
    log = f"logs/fin_a3_{tag}.log"
    dfile = f"results/fin_a3_{tag}_direction"
    r = run_logged(f"{TPY} tools/head_bias.py direction --model {model_dir} --seqs {SEQS} "
                   f"--tokens {','.join(PENALTY)} --out {dfile}", log, env=TENV)
    assert r["rc"] == 0, f"direction fit failed; read {log}"
    d = json.loads(Path(dfile + ".json").read_text())
    print("h.u per unit bias:", json.dumps(d["all_positions"]))
    built = WORK / "artifacts" / f"a3_{tag}"
    shutil.rmtree(built, ignore_errors=True)
    r = run_logged(f"{TPY} tools/head_bias.py build --src {model_dir} --out {built} "
                   f"--bias '{json.dumps(PENALTY)}' --u {dfile}.pt --mode untied", log, env=TENV)
    assert r["rc"] == 0, f"build failed; read {log}"
    cfg = json.loads((built / "config.json").read_text())
    assert cfg.get("tie_word_embeddings") is False, "build did not untie the head"
    assert serve(built, f"logs/fin_a3_vllm_{tag}.log") is not None, "vLLM failed on the untied model"
    out = f"results/fint_a3_{tag}.json"
    g = run_logged(f"{GPY} tools/generate_traces.py --dataset data/pools/final/hmmt_eval.jsonl --samples 2 "
                   f"--concurrency 96 --label {tag} --output {out}", log)    # plain graders' request
    kill_stale()
    tail(log, 8)
    assert g["rc"] == 0 and json.loads(Path(out).read_text())["summary"]["complete"], \
        "generation incomplete; rerun this cell in the same session (it resumes)"
    models = " ".join(f"--model {k}={v}" for k, v in refs.items())
    sizes = f"--size {tag}={size} --size {label}={size}" if size else ""
    for ref in refs:
        sh(f"{sys.executable} evaluation/analyze_runs.py {models} --model {tag}={out} {sizes} "
           f"--ref {ref} --samples 0,1 --out results/fin_a3_{tag}_vs_{ref}")
    sh(f"{sys.executable} tools/hmmt_report.py --traces {out} --out results/fin_a3_{tag}_hmmt "
       f"--title 'A3 {label} + head penalty {PEN_NAME} (weights), plain graders request, 2 seeds'")
    files = [out, f"{dfile}.json", f"{dfile}.pt", log, f"results/fin_a3_{tag}_hmmt.json", f"results/fin_a3_{tag}_hmmt.md"]
    files += [f"results/fin_a3_{tag}_vs_{ref}.{e}" for ref in refs for e in ("json", "md")]
    stage_push(stage, files, {"penalty": PENALTY, "minutes": g["minutes"], "h_dot_u": d["all_positions"]})
    shutil.rmtree(built, ignore_errors=True)


# ---------------------------------------------------------------- cell 6: the two stages
if not stage_done(f"a3_w08s02_{PEN_NAME}"):
    run_stage("w08s02", restore_w08s02(), {"w08s02": REF["w08s02"], "base": REF["base"]}, size=0.191997)
else:
    print(f"a3_w08s02_{PEN_NAME}: done on HF, skipped")
if not stage_done(f"a3_base_{PEN_NAME}"):
    run_stage("base", BASE, {"base": REF["base"], "base_req_hes_m3": REF["base_req_hes_m3"]})
else:
    print(f"a3_base_{PEN_NAME}: done on HF, skipped")
kill_stale()

# ---------------------------------------------------------------- cell 7: summary (SEND BACK)
for _label, _refs in (("w08s02", ("w08s02", "base")), ("base", ("base", "base_req_hes_m3"))):
    _stage, _tag = f"a3_{_label}_{PEN_NAME}", f"{_label}_{PEN_NAME}"
    print(f"\n================ {_stage} ================")
    if not stage_done(_stage):
        print("NOT DONE")
        continue
    _d = json.loads(fetch(f"{STAGE_DIR}/{_stage}/fin_a3_{_tag}_direction.json",
                          f"results/fin_a3_{_tag}_direction.json").read_text())
    print("h.u per unit bias:", json.dumps(_d["all_positions"]))
    for _ref in _refs:
        print(f"\n--- vs {_ref} ---")
        print(fetch(f"{STAGE_DIR}/{_stage}/fin_a3_{_tag}_vs_{_ref}.md",
                    f"results/fin_a3_{_tag}_vs_{_ref}.md").read_text(encoding="utf-8"))
    print(fetch(f"{STAGE_DIR}/{_stage}/fin_a3_{_tag}_hmmt.md",
                f"results/fin_a3_{_tag}_hmmt.md").read_text(encoding="utf-8")[:1800])

# ---------------------------------------------------------------- cell 8: what to commit
# Everything is on HF (final_a3/<stage>/). For git, the small reports only:
#   git add 23B1225/results/fin_a3_*.md 23B1225/results/fin_a3_*.json 23B1225/logs/fin_a3_*.log
# NOT results/fint_* (gitignored), NOT artifacts/, NOT results/*.pt.
sh("git status --short", cwd=REPO)
