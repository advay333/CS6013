# MoLab runbook - CS6013 final phase, E2: hesitation / stop penalties on the BASE model.
#
# WHY (FINAL_PLAN.md E2, M-A3): E5 showed ALL of our 20% model's HMMT loss is termination
# (+0.113 termination vs -0.031 reasoning) and E8 showed base forced to answer at 24K
# thinking tokens scores +7.7 points over letting it run to 32K. A leader reported a
# hesitation penalty "costs no space". Two questions, each a STAGE:
#   (a) does a logit bias help base on HMMT at the graders' decoding? 4 configs, each
#       hmmt_eval x 2 seeds (42, 43) at 32K, paired with base's P0.2 samples 0-1:
#         wait_m2  "Wait" / " Wait" / " wait"  -2      (39 vs 24 per 10K tokens in
#         end_p3   "</think>"                  +3       truncated vs correct traces)
#         wait_m5  the wait set                -5
#         hes_m3   wait set + "Actually" / " Actually" / "Maybe"  -3
#       ("Hmm", "Alternatively", "Hold" are ~0 per 10K in this model's traces: not worth it.)
#   (b) can it live in the WEIGHTS? The graders send their own sampling arguments, so a
#       request-side logit_bias is impossible; tools/head_bias.py moves the head row of a
#       token by b*u (u: least squares H u = 1 over real hidden states, so the shift is ~b).
#       Tests: how constant h.u is; does the graders' vLLM load an UNTIED Qwen3.5
#       (identical outputs with no edit); does the edited model reproduce base +
#       logit_bias (greedy token agreement); and the tied variant (input side moves too).
#   Shipping needs a TA answer (MIDTERM.md section 7 Q4) - this only measures.
#
# Stages, skip / resume exactly as notebooks/final_p1_batch_molab.py: results + logs to HF
# dataset advay333/23B1225-cs6013-traces under final_e2/<stage>/ with DONE.json; done
# stages are skipped; rerun top to bottom after a wiped session. FORCE = {...} to redo.
#
#   1   helpers + stage bookkeeping
#   2   repo + HF
#   3   graders' venv + vLLM helpers
#   4   base model + P0.2 base traces
#   5   e2_check: logit_bias reaches the sampler (smoke, 2 min)
#   6   e2_<config> x 4: generation, ~1.5 h each (priority order; stop any time)
#   7   training venv (only for the mechanism stage)
#   8   e2_mechanism: direction fit, untied load test, edited-head fidelity (~30 min)
#   9   summary                                    <- SEND BACK the printed report
#   10  what to commit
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
CONFIGS = {                       # priority order; token ids checked against the tokenizer in cell 4
    "wait_m2": {"13784": -2.0, "13428": -2.0, "3655": -2.0},
    "end_p3": {"248069": 3.0},
    "wait_m5": {"13784": -5.0, "13428": -5.0, "3655": -5.0},
    "hes_m3": {"13784": -3.0, "13428": -3.0, "3655": -3.0, "50821": -3.0, "32645": -3.0, "20734": -3.0},
}
MECH_BIAS = CONFIGS["end_p3"]     # the bias the mechanism stage tries to put into the weights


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
for _f in ("tools/head_bias.py", "tests/test_head_bias.py", "tools/generate_traces.py"):
    assert (WORK / _f).exists(), f"{_f} missing - push the E2 commit first"
assert "--logit_bias" in (WORK / "tools/generate_traces.py").read_text(), "push the generate_traces --logit_bias change"

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (write access) in a scratch cell first"
HF = HfApi(token=os.environ["HF_TOKEN"])
TRACES_REPO = "advay333/23B1225-cs6013-traces"
TRAIN_REPO = "advay333/23B1225-cs6013-train"
STAGE_DIR = "final_e2"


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
    HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final E2 stage {name}")
    print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


def stage_fetch(name, filename, dest="results"):
    p = Path(dest) / filename
    if not p.exists():
        p.write_bytes(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{filename}",
                                           repo_type="dataset")).read_bytes())
    return p


STAGES = ["e2_check"] + [f"e2_{c}" for c in CONFIGS] + ["e2_mechanism"]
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
SERVING = {"model": None, "proc": None}


def kill_stale():
    sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)
    time.sleep(5)
    SERVING.update(model=None, proc=None)


def serve(model, log, port=8000, gpu_util=0.90, max_num_seqs=96, wait_s=1800):
    """The graders' launch line (only memory knobs differ). Reuses a server already
    serving the same model."""
    if SERVING["model"] == str(model) and SERVING["proc"] and SERVING["proc"].poll() is None:
        return SERVING["proc"]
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
                SERVING.update(model=str(model), proc=p)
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


def chat(prompt, max_tokens=256, temperature=0.0, logit_bias=None, seed=42):
    """One request; returns (text, [token strings], [chosen-token logprobs])."""
    body = {"model": "qwen-3.5-4b", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "seed": seed, "logprobs": True,
            "chat_template_kwargs": {"enable_thinking": True}}
    if logit_bias:
        body["logit_bias"] = logit_bias
    r = requests.post("http://localhost:8000/v1/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    ch = r.json()["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content") or []
    return ch["message"]["content"] or "", [t["token"] for t in lp], [t["logprob"] for t in lp]


# ---------------------------------------------------------------- cell 4: base + P0.2 traces
BASE = snapshot_download("Qwen/Qwen3.5-4B")
from transformers import AutoTokenizer

_tok = AutoTokenizer.from_pretrained(BASE)
for _w, _id in (("Wait", 13784), (" Wait", 13428), (" wait", 3655), ("</think>", 248069),
                ("Actually", 50821), (" Actually", 32645), ("Maybe", 20734)):
    assert _tok.convert_tokens_to_ids(_tok.tokenize(_w))[0] == _id or _tok.convert_tokens_to_ids(_w) == _id, _w
BASE_TRACES = Path("results/fint_base_hmmt.json")
if not BASE_TRACES.exists():
    BASE_TRACES.write_bytes(Path(hf_hub_download(TRACES_REPO, "final_p02/fint_base_hmmt.json",
                                                 repo_type="dataset")).read_bytes())
print("base traces ok; token ids ok")

# ---------------------------------------------------------------- cell 5: e2_check
# Does a request-side logit_bias reach vLLM 0.22's sampler under the graders' settings?
# +100 on "Wait" must force it; -100 must remove it from a greedy answer that has it.
if not stage_done("e2_check"):
    assert serve(BASE, "logs/fin_e2_vllm_base.log") is not None
    _p = "Is 91 prime? Think briefly."
    _plain, _, _ = chat(_p, 64)
    _forced, _ftok, _ = chat(_p, 8, logit_bias={"13784": 100})
    _banned, _btok, _ = chat(_p, 256, logit_bias={"13784": -100, "13428": -100})
    _chk = {"plain_head": _plain[:200], "forced_tokens": _ftok,
            "forced_ok": bool(_ftok) and all(t == "Wait" for t in _ftok[:4]),
            "banned_has_wait": any(t in ("Wait", " Wait") for t in _btok)}
    print(json.dumps(_chk, indent=1))
    assert _chk["forced_ok"] and not _chk["banned_has_wait"], "logit_bias does not reach the sampler"
    Path("results/fin_e2_check.json").write_text(json.dumps(_chk, indent=1))
    stage_push("e2_check", ["results/fin_e2_check.json"], {})
else:
    print("e2_check: done on HF, skipped")

# ---------------------------------------------------------------- cell 6: the configs
# hmmt_eval x 2 seeds at 32K, the graders' request + logit_bias. ~1.5 h each.
for _name, _bias in CONFIGS.items():
    _stage = f"e2_{_name}"
    if stage_done(_stage):
        print(f"{_stage}: done on HF, skipped")
        continue
    assert serve(BASE, "logs/fin_e2_vllm_base.log") is not None
    _out = f"results/fint_e2_{_name}.json"
    _r = run_logged(f"{GPY} tools/generate_traces.py --dataset data/pools/final/hmmt_eval.jsonl --samples 2 "
                    f"--concurrency 96 --label {_name} --logit_bias '{json.dumps(_bias)}' --output {_out}",
                    f"logs/fin_e2_{_name}.log")
    tail(f"logs/fin_e2_{_name}.log", 8)
    assert _r["rc"] == 0 and json.loads(Path(_out).read_text())["summary"]["complete"], \
        f"{_name} incomplete; rerun this cell in the same session (it resumes)"
    sh(f"{sys.executable} evaluation/analyze_runs.py --model base={BASE_TRACES} --model {_name}={_out} "
       f"--ref base --samples 0,1 --out results/fin_e2_{_name}_vs_base")
    sh(f"{sys.executable} tools/hmmt_report.py --traces {_out} --out results/fin_e2_{_name}_hmmt "
       f"--title 'E2 {_name} {json.dumps(_bias)} on the HMMT pool (2 seeds)'")
    stage_push(_stage, [_out, f"results/fin_e2_{_name}_vs_base.json", f"results/fin_e2_{_name}_vs_base.md",
                        f"results/fin_e2_{_name}_hmmt.json", f"results/fin_e2_{_name}_hmmt.md",
                        f"logs/fin_e2_{_name}.log"], {"bias": _bias, "minutes": _r["minutes"]})
kill_stale()

# ---------------------------------------------------------------- cell 7: training venv (mechanism only)
TV = Path.home() / "venv_train"
TPY = str(TV / "bin" / "python")
if not stage_done("e2_mechanism") and not Path(TPY).exists():
    sh(f"{UV_ENV} uv venv --python 3.12 {TV}", check=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --index-strategy unsafe-best-match "
       "--extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0 "
       "transformers==5.16.1 accelerate==1.14.0 safetensors==0.8.0 huggingface-hub==1.29.0 "
       "tokenizers==0.23.1 numpy==2.2.6 pyyaml einops", check=True, quiet=True)
    sh(f"{UV_ENV} uv pip install --python {TPY} --no-deps fla-core flash-linear-attention", quiet=True)
print("training python:", TPY, Path(TPY).exists())

# ---------------------------------------------------------------- cell 8: e2_mechanism
# 1. direction u from base hidden states on the P1 proxy traces; how constant is h.u?
# 2. untied, no edit: does the graders' vLLM load it, and are greedy outputs identical?
# 3. untied + MECH_BIAS in the head  vs  base + logit_bias MECH_BIAS: greedy agreement.
# 4. tied + MECH_BIAS (input rows move too) vs the same reference.
PROMPTS = ["Find the number of positive divisors of 2024.",
           "Let x + 1/x = 3. Compute x^5 + 1/x^5.",
           "How many ways can 6 people sit around a round table if two of them refuse to sit together?",
           "Find the remainder when 3^100 is divided by 13."]
if not stage_done("e2_mechanism"):
    _seqs = Path("results/fin_p1_proxy_seqs.pt")
    if not _seqs.exists():
        _seqs.write_bytes(Path(hf_hub_download(TRAIN_REPO, f"p1_artifacts/{_seqs.name}")).read_bytes())
    _toks = ",".join(sorted({k for c in CONFIGS.values() for k in c}))
    _r = run_logged(f"{TPY} tools/head_bias.py direction --model {BASE} --seqs {_seqs} --tokens {_toks} "
                    f"--out results/fin_e2_direction", "logs/fin_e2_mechanism.log")
    assert _r["rc"] == 0, "direction failed; read logs/fin_e2_mechanism.log"
    _MECH = {"bias": MECH_BIAS, "direction": json.loads(Path("results/fin_e2_direction.json").read_text())}

    def _greedy_all(bias=None):
        return [chat(p, 256, 0.0, bias) for p in PROMPTS]

    def _agree(a, b):
        """Per prompt: tokens identical up to the first divergence, and its position."""
        out = []
        for (ta, sa, la), (tb, sb, lb) in zip(a, b):
            n = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb)))
            dl = [abs(x - y) for x, y in zip(la[:n], lb[:n])]
            out.append({"first_divergence": n, "len": min(len(sa), len(sb)),
                        "max_abs_dlogprob_before": max(dl) if dl else 0.0})
        return out

    assert serve(BASE, "logs/fin_e2_vllm_base.log") is not None
    _ref = _greedy_all()
    _ref_b = _greedy_all(MECH_BIAS)
    kill_stale()
    _u = "results/fin_e2_direction.pt"
    for _variant, _bias, _mode, _against in (("untied_noedit", {}, "untied", _ref),
                                              ("untied_bias", MECH_BIAS, "untied", _ref_b),
                                              ("tied_bias", MECH_BIAS, "tied", _ref_b)):
        _dir = WORK / "artifacts" / f"e2_{_variant}"
        shutil.rmtree(_dir, ignore_errors=True)
        _r = run_logged(f"{TPY} tools/head_bias.py build --src {BASE} --out {_dir} "
                        f"--bias '{json.dumps(_bias)}' --u {_u} --mode {_mode}", "logs/fin_e2_mechanism.log")
        if _r["rc"] != 0 or serve(_dir, f"logs/fin_e2_vllm_{_variant}.log") is None:
            _MECH[_variant] = {"error": "build or vLLM load failed; see logs"}
            tail(f"logs/fin_e2_vllm_{_variant}.log", 30)
        else:
            _MECH[_variant] = {"agreement": _agree(_greedy_all(), _against)}
        kill_stale()
        shutil.rmtree(_dir, ignore_errors=True)
        print(_variant, json.dumps(_MECH[_variant]))
    Path("results/fin_e2_mechanism.json").write_text(json.dumps(_MECH, indent=1))
    stage_push("e2_mechanism", ["results/fin_e2_mechanism.json", "results/fin_e2_direction.json",
                                "results/fin_e2_direction.pt", "logs/fin_e2_mechanism.log",
                                "logs/fin_e2_vllm_untied_noedit.log"], {"bias": MECH_BIAS})
else:
    print("e2_mechanism: done on HF, skipped")

# ---------------------------------------------------------------- cell 9: summary (SEND BACK)
print(json.dumps(json.loads(stage_fetch("e2_check", "fin_e2_check.json").read_text()), indent=1)
      if stage_done("e2_check") else "e2_check NOT DONE")
_files = []
for _name in CONFIGS:
    if stage_done(f"e2_{_name}"):
        _files.append(f"--model {_name}={stage_fetch(f'e2_{_name}', f'fint_e2_{_name}.json')}")
        print(f"\n======== {_name} {CONFIGS[_name]} ========")
        print(stage_fetch(f"e2_{_name}", f"fin_e2_{_name}_hmmt.md").read_text(encoding="utf-8")[:1500])
    else:
        print(f"\n======== {_name}: NOT DONE")
if _files:
    print("\n======== all configs, paired with base (seeds 42-43) ========")
    sh(f"{sys.executable} evaluation/analyze_runs.py --model base={BASE_TRACES} {' '.join(_files)} "
       f"--ref base --samples 0,1 --out results/fin_e2_all_vs_base")
if stage_done("e2_mechanism"):
    _m = json.loads(stage_fetch("e2_mechanism", "fin_e2_mechanism.json").read_text())
    print("\n======== mechanism ========")
    print(json.dumps({k: v for k, v in _m.items() if k != "direction"}, indent=1))
    print("direction (h.u per unit bias):", json.dumps(_m["direction"]["all_positions"]))
    for _t, _v in _m["direction"]["tokens"].items():
        print(f"  token {_t}: candidate {_v['candidate_share']:.3f}, shift where candidate "
              f"{json.dumps(_v['shift_where_candidate'])}, row change/unit bias {_v['row_change_per_unit_bias']:.3f}")

# ---------------------------------------------------------------- cell 10: what to commit
# Everything is on HF (final_e2/<stage>/). For git, the small reports only:
#   git add 23B1225/results/fin_e2_*.md 23B1225/results/fin_e2_*.json 23B1225/logs/fin_e2_*.log
# NOT results/fint_* (gitignored), NOT artifacts/, NOT results/fin_e2_direction.pt.
sh("git status --short", cwd=REPO)
