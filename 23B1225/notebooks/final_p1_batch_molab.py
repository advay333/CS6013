# MoLab runbook - CS6013 final phase, Phase 1 batch: E8, E5, E6, E7, E3 in one notebook.
#
# WHY (FINAL_PLAN.md Phase 1): five cheap experiments that decide where Phase 2 effort
# goes. Each needs the GPU; none needs training.
#   E8  thinking budget: base forced to answer after C thinking tokens - the ceiling for
#       "be concise" methods (M-A). Replays the P0.2 base traces; no new reasoning.
#   E5  where does our 20% model (W08 S02) lose on HMMT: termination vs reasoning,
#       hmmt_eval x 2 seeds paired with base. Decides M-A vs M-B priority.
#   E6  embedding layouts (tiers / low rank vs our drop + fill): head-only proxy KL vs bytes.
#   E7  bit allocation: Fisher per 256-row tile vs our per-band KL sweep, equal bytes, proxy.
#   E3  rate-distortion of weight codes (GPTQ uniform, Hadamard, NF, Lloyd, ECSQ, VQ, RVQ)
#       on 16 real tensors: which code to build for which family.
#
# SKIP / RESUME: every experiment is a STAGE. When a stage finishes, its results and logs
# go to the HF dataset advay333/23B1225-cs6013-traces under final_p1/<stage>/ in ONE commit
# that ends with DONE.json. A stage whose DONE.json exists is skipped. MoLab's disk is
# wiped between sessions, so HF is the only state: rerun the whole notebook top to bottom
# in a new session and it continues where it stopped. Large intermediates (the proxy
# cache) go to the PRIVATE model repo advay333/23B1225-cs6013-train under p1_artifacts/.
# Set FORCE = {"e6_embedding"} (etc.) in cell 1 to redo a stage.
#
#   1   helpers + stage bookkeeping
#   2   repo + HF
#   3   graders' venv + vLLM helpers
#   4   training venv (torch 2.11 cu129 + transformers 5.16.1 + fla) + base model
#   5   P0.2 base traces (HF)
#   6   E8 thinking budget                        vLLM, ~40 min
#   7   E5 W08 S02 on hmmt_eval x 2               decompress + vLLM, ~1.5 h
#   8   proxy cache on HMMT base traces           ~15 min (or download)
#   9   E6 embedding layouts                      ~45 min
#   10  E7 Fisher allocation                      ~30 min
#   11  E3 rate-distortion                        ~1-1.5 h
#   12  summary                                   <- SEND BACK the printed report
#   13  what to commit
#
# Needs HF_TOKEN (write) in a scratch cell, never in this file.
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers + stages
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FORCE = set()                     # stage names to redo even if DONE on HF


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
    """Long command, output to a log file (appended, so a resumed stage keeps history)."""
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


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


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
for _f in ("tools/think_budget.py", "tools/rd_codes.py", "evaluation/rate_distortion.py",
           "evaluation/embed_tiers.py", "evaluation/fisher_alloc.py", "tests/test_phase1_tools.py",
           "data/pools/final/hmmt_eval.jsonl"):
    assert (WORK / _f).exists(), f"{_f} missing - push the Phase 1 batch commit first"

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"
HF = HfApi(token=os.environ["HF_TOKEN"])
TRACES_REPO = "advay333/23B1225-cs6013-traces"     # public dataset: results, logs, traces
TRAIN_REPO = "advay333/23B1225-cs6013-train"       # PRIVATE model repo: large intermediates
STAGE_DIR = "final_p1"
HF.create_repo(TRAIN_REPO, private=True, exist_ok=True)


def stage_done(name):
    """True if final_p1/<name>/DONE.json is on HF (and the stage is not in FORCE)."""
    if name in FORCE:
        return False
    return HF.file_exists(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json", repo_type="dataset")


def stage_push(name, files, info):
    """Upload a finished stage's files + DONE.json in ONE commit (atomic: no DONE without files)."""
    ops = [CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{name}/{Path(f).name}", path_or_fileobj=str(f))
           for f in files if Path(f).exists()]
    missing = [str(f) for f in files if not Path(f).exists()]
    done = {"stage": name, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "files": [Path(f).name for f in files
            if Path(f).exists()], "missing": missing, **info}
    ops.append(CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{name}/DONE.json",
                                  path_or_fileobj=json.dumps(done, indent=1).encode()))
    HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final P1 stage {name}")
    print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


def stage_fetch(name, filename, dest="results"):
    """Bring a finished stage's file back to local disk (for the summary)."""
    p = Path(dest) / filename
    if not p.exists():
        src = hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{filename}", repo_type="dataset")
        p.write_bytes(Path(src).read_bytes())
    return p


STAGES = ["e8_think_budget", "e5_w08s02_hmmt", "p1_proxy_cache", "e6_embedding", "e7_fisher_alloc",
          "e3_rate_distortion"]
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
    gpu_free()


def serve_like_graders(model, log, port=8000, gpu_util=0.90, max_num_seqs=96, wait_s=1800):
    """The graders' launch line; only the memory knobs differ (as P0.2)."""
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
    return p


def stop_server(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    kill_stale()


# ---------------------------------------------------------------- cell 4: training venv + base
# Same venv as E4 (torch 2.11 cu129, transformers 5.16.1) for the proxy / Fisher / E3 work.
# fla: since 0.3 the `fla` module lives in `fla-core`; E4 installed only the meta package
# and ran on the torch fallback. Installed explicitly here; if the GPU smoke fails it is
# removed and everything still runs (slower).
from huggingface_hub import snapshot_download

TV = Path.home() / "venv_train"
TPY = str(TV / "bin" / "python")
if not Path(TPY).exists():
    sh(f"{UV_ENV} uv venv --python 3.12 {TV}", check=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --index-strategy unsafe-best-match "
       "--extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0 "
       "transformers==5.16.1 accelerate==1.14.0 safetensors==0.8.0 huggingface-hub==1.29.0 "
       "tokenizers==0.23.1 numpy==2.2.6 pyyaml einops", check=True, quiet=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --no-deps fla-core flash-linear-attention", quiet=True)
_fla = sh(f"{TPY} - <<'EOF'\n"
          "import torch\n"
          "from fla.ops.gated_delta_rule import chunk_gated_delta_rule as f\n"
          "B,T,H,K,V=1,1024,4,128,128\n"
          "q,k=[torch.randn(B,T,H,K,device='cuda',dtype=torch.bfloat16,requires_grad=True) for _ in range(2)]\n"
          "v=torch.randn(B,T,H,V,device='cuda',dtype=torch.bfloat16,requires_grad=True)\n"
          "g=(-torch.rand(B,T,H,device='cuda')).requires_grad_()\n"
          "b=torch.rand(B,T,H,device='cuda',dtype=torch.bfloat16).requires_grad_()\n"
          "o,_=f(q,k,v,g,b,use_qk_l2norm_in_kernel=True)\n"
          "o.float().sum().backward(); print('FLA_OK', o.shape)\n"
          "EOF", quiet=True)
FLA_OK = "FLA_OK" in _fla
if not FLA_OK:
    print("fla smoke failed (last lines):\n", "\n".join(_fla.splitlines()[-12:]))
    sh(f"{UV_ENV} uv pip uninstall --python {TPY} flash-linear-attention fla-core")
print("fla kernels:", FLA_OK)
TENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
BASE = snapshot_download("Qwen/Qwen3.5-4B")
print("base:", BASE)

# ---------------------------------------------------------------- cell 5: P0.2 base traces
BASE_TRACES = Path("results/fint_base_hmmt.json")
if not BASE_TRACES.exists():
    BASE_TRACES.write_bytes(Path(hf_hub_download(TRACES_REPO, "final_p02/fint_base_hmmt.json",
                                                 repo_type="dataset")).read_bytes())
_d = json.loads(BASE_TRACES.read_text(encoding="utf-8"))
print("base traces:", _d["summary"]["n"], "records, accuracy", round(_d["summary"]["accuracy"], 3))
assert _d["summary"]["samples_per_problem"] == 8 and _d["summary"]["complete"]

# ---------------------------------------------------------------- cell 6: E8 thinking budget
# Base model forced to answer after C thinking tokens (C = 4K/8K/12K/16K/24K), seeds 42-45
# (P0.2 samples 0-3). Only samples still thinking at C need a continuation.
if not stage_done("e8_think_budget"):
    kill_stale()
    _srv = serve_like_graders(BASE, "logs/fin_e8_vllm.log")
    assert _srv is not None, "vLLM failed; read logs/fin_e8_vllm.log"
    _r = run_logged(f"{GPY} tools/think_budget.py --traces {BASE_TRACES} --tokenizer {BASE} "
                    f"--caps 4096,8192,12288,16384,24576 --samples 0,1,2,3 --concurrency 96 "
                    f"--output results/fint_e8_think_budget.json --report results/fin_e8_think_budget",
                    "logs/fin_e8_think_budget.log")
    stop_server(_srv)
    tail("logs/fin_e8_think_budget.log", 20)
    assert _r["rc"] == 0, "E8 failed; rerun this cell (it resumes from the partial file only " \
                          "within this session)"
    stage_push("e8_think_budget", ["results/fint_e8_think_budget.json", "results/fin_e8_think_budget.json",
                                   "results/fin_e8_think_budget.md", "logs/fin_e8_think_budget.log",
                                   "logs/fin_e8_vllm.log"], {"minutes": _r["minutes"]})
else:
    print("E8: done on HF, skipped")

# ---------------------------------------------------------------- cell 7: E5 W08 S02 on hmmt_eval
# Restore the submitted Week08 20% S02 exactly as the graders would (its own uv venv,
# decompress offline), serve it, run hmmt_eval x 2 seeds (42, 43), compare with base
# samples 0-1 (same seeds): accuracy, termination vs reasoning split, length.
if not stage_done("e5_w08s02_hmmt"):
    _root = WORK / "artifacts" / "e5_w08s02"
    _gh = "23B1225/Week08/Compression_20/Submission02"
    _hf = "advay333/23B1225-Week08-Compression20-Submission02"
    _restored = _root / "restored"
    if not (_restored / "config.json").exists():
        sh(f"rm -rf {_root}")
        _root.mkdir(parents=True)
        sh(f"git archive origin/main {_gh} | tar -x -C {_root}", cwd=REPO, check=True)
        _sub = _root / _gh
        _ck = snapshot_download(_hf, local_dir=str(_root / "compressed"))
        assert run_logged(f"{UV_ENV} bash -lc 'cd \"{_sub}\" && uv sync'", "logs/fin_e5_uv_sync.log")["rc"] == 0
        _spy = _sub / ".venv" / "bin" / "python"
        _r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 {_spy} "
                        f"decompress.py --model_name Qwen-3.5-4B --checkpoint_path {_ck} "
                        f"--output_path {_restored}", "logs/fin_e5_decompress.log", cwd=_sub)
        tail("logs/fin_e5_decompress.log", 5)
        assert _r["rc"] == 0, "decompress failed; read logs/fin_e5_decompress.log"
    kill_stale()
    _srv = serve_like_graders(_restored, "logs/fin_e5_vllm.log")
    assert _srv is not None, "vLLM failed; read logs/fin_e5_vllm.log"
    _out = "results/fint_e5_w08s02_hmmt.json"
    _r = run_logged(f"{GPY} tools/generate_traces.py --dataset data/pools/final/hmmt_eval.jsonl "
                    f"--samples 2 --concurrency 96 --label w08s02 --output {_out}", "logs/fin_e5_traces.log")
    stop_server(_srv)
    tail("logs/fin_e5_traces.log", 12)
    assert _r["rc"] == 0 and json.loads(Path(_out).read_text())["summary"]["complete"], \
        "generation incomplete; rerun this cell in the same session (it resumes)"
    sh(f"{sys.executable} evaluation/analyze_runs.py --model base={BASE_TRACES} --model w08s02={_out} "
       f"--size w08s02=0.191997 --ref base --samples 0,1 --out results/fin_e5_w08s02_vs_base")
    sh(f"{sys.executable} tools/hmmt_report.py --traces {_out} --out results/fin_e5_w08s02_hmmt "
       f"--title 'E5 W08 S02 20% on the HMMT pool (2 seeds)'")
    stage_push("e5_w08s02_hmmt", [_out, "results/fin_e5_w08s02_vs_base.json", "results/fin_e5_w08s02_vs_base.md",
                                  "results/fin_e5_w08s02_hmmt.json", "results/fin_e5_w08s02_hmmt.md",
                                  "logs/fin_e5_traces.log", "logs/fin_e5_decompress.log"],
               {"minutes": _r["minutes"]})
else:
    print("E5: done on HF, skipped")

# ---------------------------------------------------------------- cell 8: proxy cache (HMMT)
# Teacher-forced proxy on base HMMT traces (finished ones, one per problem, ~700K tokens):
# shared by E6, E7 (scoring) and E3 (Hessian inputs). Built once; kept in the private repo.
SEQS = Path("results/fin_p1_proxy_seqs.pt")
CACHE = Path("artifacts/fin_p1_proxy_base.pt")
if stage_done("p1_proxy_cache") and not CACHE.exists():
    for _f, _dst in ((f"p1_artifacts/{SEQS.name}", SEQS), (f"p1_artifacts/{CACHE.name}", CACHE)):
        _dst.write_bytes(Path(hf_hub_download(TRAIN_REPO, _f)).read_bytes())
    print("proxy cache downloaded")
elif not stage_done("p1_proxy_cache"):
    kill_stale()
    _r1 = run_logged(f"{TPY} evaluation/proxy_kl.py prepare --results {BASE_TRACES} "
                     f"--pools data/pools/final/hmmt_eval.jsonl --tokenizer {BASE} --per_problem 1 "
                     f"--token_budget 700000 --out {SEQS}", "logs/fin_p1_proxy.log", env=TENV)
    _r2 = run_logged(f"{TPY} evaluation/proxy_kl.py base --model {BASE} --seqs {SEQS} --out {CACHE}",
                     "logs/fin_p1_proxy.log", env=TENV)
    tail("logs/fin_p1_proxy.log", 4)
    assert _r1["rc"] == 0 and _r2["rc"] == 0, "proxy cache failed; read logs/fin_p1_proxy.log"
    for _p in (SEQS, CACHE):
        HF.upload_file(path_or_fileobj=str(_p), path_in_repo=f"p1_artifacts/{_p.name}", repo_id=TRAIN_REPO,
                       commit_message=f"P1 proxy cache: {_p.name}")
    stage_push("p1_proxy_cache", ["logs/fin_p1_proxy.log"],
               {"seqs_mib": round(SEQS.stat().st_size / 2 ** 20, 1),
                "cache_mib": round(CACHE.stat().st_size / 2 ** 20, 1), "in_repo": f"{TRAIN_REPO}/p1_artifacts"})
else:
    print("proxy cache: present")

# ---------------------------------------------------------------- cell 9: E6 embedding layouts
if not stage_done("e6_embedding"):
    _rank = []
    for _n in ("w07t_base_train_t1_s0of2.json", "w07t_base_train_t1_s1of2.json"):
        _p = Path("results") / _n
        if not _p.exists():
            _p.write_bytes(Path(hf_hub_download(TRACES_REPO, f"week07_run1/{_n}", repo_type="dataset")).read_bytes())
        _rank.append(str(_p))
    _r = run_logged(f"{TPY} evaluation/embed_tiers.py --model {BASE} --cache {CACHE} "
                    f"--code Final/Compression_20/Submission01 "
                    f"--keep_ids Final/Compression_20/Submission01/compression/techniques/gptqv2/recipes/keep_ids_usage_v2.json "
                    f"--rank_from {' '.join(_rank)} --traces 24 --out results/fin_e6_embedding.json --resume",
                    "logs/fin_e6_embedding.log", env=TENV)
    tail("logs/fin_e6_embedding.log", 40)
    assert _r["rc"] == 0, "E6 failed; read logs/fin_e6_embedding.log (rerun resumes within the session)"
    stage_push("e6_embedding", ["results/fin_e6_embedding.json", "results/fin_e6_embedding.md",
                                "logs/fin_e6_embedding.log"], {"minutes": _r["minutes"]})
else:
    print("E6: done on HF, skipped")

# ---------------------------------------------------------------- cell 10: E7 Fisher allocation
if not stage_done("e7_fisher_alloc"):
    _r = run_logged(f"{TPY} evaluation/fisher_alloc.py --model {BASE} --cache {CACHE} "
                    f"--code Final/Compression_20/Submission01 "
                    f"--recipe Final/Compression_20/Submission01/compression/techniques/gptqv2/recipes/a20_sweep.json "
                    f"--fisher_seqs 32 --fisher_len 4096 --traces 24 --out results/fin_e7_fisher_alloc.json --resume",
                    "logs/fin_e7_fisher_alloc.log", env=TENV)
    tail("logs/fin_e7_fisher_alloc.log", 25)
    assert _r["rc"] == 0, "E7 failed; read logs/fin_e7_fisher_alloc.log"
    stage_push("e7_fisher_alloc", ["results/fin_e7_fisher_alloc.json", "results/fin_e7_fisher_alloc.md",
                                   "logs/fin_e7_fisher_alloc.log"], {"minutes": _r["minutes"]})
else:
    print("E7: done on HF, skipped")

# ---------------------------------------------------------------- cell 11: E3 rate-distortion
if not stage_done("e3_rate_distortion"):
    _r = run_logged(f"{TPY} evaluation/rate_distortion.py --model {BASE} --seqs {SEQS} "
                    f"--n_seqs 32 --seq_len 4096 --out results/fin_e3_rate_distortion.json --resume",
                    "logs/fin_e3_rate_distortion.log", env=TENV)
    tail("logs/fin_e3_rate_distortion.log", 25)
    assert _r["rc"] == 0, "E3 failed; read logs/fin_e3_rate_distortion.log"
    stage_push("e3_rate_distortion", ["results/fin_e3_rate_distortion.json", "results/fin_e3_rate_distortion.md",
                                      "logs/fin_e3_rate_distortion.log"], {"minutes": _r["minutes"]})
else:
    print("E3: done on HF, skipped")

# ---------------------------------------------------------------- cell 12: summary (SEND BACK)
# Pulls each finished stage's report from HF (works in a fresh session too) and prints it.
for _stage, _md in (("e8_think_budget", "fin_e8_think_budget.md"), ("e5_w08s02_hmmt", "fin_e5_w08s02_vs_base.md"),
                    ("e6_embedding", "fin_e6_embedding.md"), ("e7_fisher_alloc", "fin_e7_fisher_alloc.md"),
                    ("e3_rate_distortion", "fin_e3_rate_distortion.md")):
    print(f"\n======== {_stage} ========")
    if not stage_done(_stage):
        print("NOT DONE")
        continue
    _txt = stage_fetch(_stage, _md).read_text(encoding="utf-8")
    if _stage == "e3_rate_distortion":
        _txt = _txt.split("## raw points")[0]          # the per-tensor table stays in the file
    print(_txt)
print("\nfla kernels used:", FLA_OK)

# ---------------------------------------------------------------- cell 13: what to commit
# Everything is on HF already (final_p1/<stage>/). For git, the small reports only:
#   git add 23B1225/results/fin_e8_think_budget.* 23B1225/results/fin_e5_w08s02_* \
#           23B1225/results/fin_e6_embedding.* 23B1225/results/fin_e7_fisher_alloc.* \
#           23B1225/results/fin_e3_rate_distortion.* 23B1225/logs/fin_e*.log
# NOT results/fint_* (gitignored), NOT artifacts/, NOT the .scores.pt file.
sh("git status --short", cwd=REPO)
