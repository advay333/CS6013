import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Final phase, last evaluation (Q4): base vs our 20% vs our 10% on HMMT-level problems we never saw

    **Why:** the final set is "HMMT level", not necessarily HMMT, and every HMMT problem has been
    in our training or calibration somewhere. This scores the **two submitted checkpoints as the
    graders will get them** (downloaded from the public submission repos at the submitted commits,
    restored by each folder's own `decompress.py` in its own `uv sync` venv, which is now cu126) next
    to the uncompressed base, on `data/pools/final/unseen_level.jsonl` (258 problems, built by
    `tools/build_unseen_pool.py`, near-duplicates of anything we trained on removed):

    | source | problems | level |
    |---|---|---|
    | AIME 2025 | 30 | AIME |
    | AIME 2026 | 30 | AIME |
    | BeyondAIME (ByteDance-Seed) | 98 | harder than AIME, integer answers |
    | OlymMATH EN-easy (RUC-AIBOX) | 100 | AIME level, LaTeX answers |

    Graders' request (prompt, sampling, 32K budget, seed 42 = sample 0), 1 sample per problem.
    Nothing here changes a submission; it measures them.

    | stage | what | time (est.) |
    |---|---|---|
    | setup | graders' venv + vLLM, both submission venvs (cu126), base | ~20 min |
    | `q4_gen_base` | base -> vLLM -> 258 problems | ~45 min |
    | `q4_gen_s20` | 20% submission (HF @ 3a1d0ca) -> restore -> 258 problems | ~50 min |
    | `q4_gen_s10` | 10% submission (HF @ 388c84b) -> restore -> 258 problems | ~55 min |
    | `q4_decl` | paired table vs base + per-source table | 1 min |

    **Total ~3 h.** **Restarts:** rerun everything; finished stages (`final_q4/<stage>/DONE.json`) are
    skipped, generation resumes from its HF progress file. **Before running:** a cell
    `HF_TOKEN = "..."`. **Send back** what the summary cell prints.
    """)
    return


@app.cell
def _():
    # helpers + knobs
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    FORCE = set()
    EVAL_POOL, EVAL_SAMPLE = "data/pools/final/unseen_level.jsonl", 0
    STAGE_DIR = "final_q4"
    # the submitted checkpoints, pinned to the commits the rehearsals passed
    SUBMITTED = {"s20": ("advay333/23B1225-Final-Compression20-Submission01", "3a1d0ca2ec659f9c26a60927ace9453844b27a10", "Compression_20"),
                 "s10": ("advay333/23B1225-Final-Compression10-Submission01", "388c84bc6acb9072abd9a3dfa1ceb1bf39b7e437", "Compression_10")}


    def sh(cmd, cwd=None, check=False, quiet=False, env=None):
        print(f"$ {cmd}")
        t0 = time.time()
        p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if not quiet:
            print(p.stdout)
        print(f"(exit {p.returncode}, {time.time() - t0:.0f}s)")
        if check and p.returncode != 0:
            raise RuntimeError(f"exit {p.returncode}: {cmd}")
        return p.stdout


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
    return (
        EVAL_POOL,
        EVAL_SAMPLE,
        FORCE,
        Path,
        STAGE_DIR,
        SUBMITTED,
        json,
        os,
        run_logged,
        sh,
        shutil,
        subprocess,
        sys,
        tail,
        time,
    )


@app.cell
def _(EVAL_POOL, FORCE, HF_TOKEN, Path, STAGE_DIR, json, os, sh, sys, time):
    # repo + HF + stage bookkeeping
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
    assert (WORK / EVAL_POOL).exists(), f"{EVAL_POOL}: push the Q4 commit first"
    for _t in ("10", "20"):
        _pp = (WORK / "Final" / f"Compression_{_t}" / "Submission01" / "pyproject.toml").read_text()
        assert "whl/cu126" in _pp, f"Compression_{_t}: push the cu126 pyproject first"
    sys.path.insert(0, str(WORK / "tools"))
    import partial_sync

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"


    def stage_done(name):
        if name in FORCE:
            return False
        return HF.file_exists(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json", repo_type="dataset")


    def stage_push(name, files, info):
        ops = [CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{name}/{Path(f).name}", path_or_fileobj=str(f))
               for f in files if Path(f).exists()]
        missing = [str(f) for f in files if not Path(f).exists()]
        done = {"stage": name, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "files": [Path(f).name for f in files if Path(f).exists()], "missing": missing, **info}
        ops.append(CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{name}/DONE.json",
                                      path_or_fileobj=json.dumps(done, indent=1).encode()))
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final Q4 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_fetch(name, fname, dest):
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{fname}",
                                                  repo_type="dataset")).read_bytes())
        return dest


    def hf_partial_upload(local):
        def up(snap):
            HF.upload_file(path_or_fileobj=str(snap), path_in_repo=f"{STAGE_DIR}/_partial/{Path(local).name}",
                           repo_id=TRACES_REPO, repo_type="dataset", commit_message=f"Q4 progress {Path(local).name}")
        return up


    def hf_partial_download(local):
        def down():
            rp = f"{STAGE_DIR}/_partial/{Path(local).name}"
            if not HF.file_exists(TRACES_REPO, rp, repo_type="dataset"):
                return None
            return Path(hf_hub_download(TRACES_REPO, rp, repo_type="dataset", force_download=True))
        return down

    return (
        WORK,
        hf_partial_download,
        hf_partial_upload,
        partial_sync,
        snapshot_download,
        stage_done,
        stage_fetch,
        stage_push,
    )


@app.cell
def _(SUBMITTED, WORK, sh, shutil, snapshot_download, sys):
    # base + each submission folder's own venv (a bare `uv sync`, as the graders run it: now cu126)
    UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
              "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q -U uv")
    BASE = snapshot_download("Qwen/Qwen3.5-4B")
    SUB = {}
    VENV_CUDA = {}
    for _arm, (_repo, _rev, _folder) in SUBMITTED.items():
        _d = WORK / "Final" / _folder / "Submission01"
        _py = _d / ".venv" / "bin" / "python"
        if not _py.exists():
            _had = (_d / "uv.lock").exists()
            sh(f"{UV_ENV} uv sync --python 3.12", cwd=_d, check=True, quiet=True)
            if not _had and (_d / "uv.lock").exists():
                (_d / "uv.lock").unlink()
        VENV_CUDA[_arm] = sh(f"{_py} -c \"import torch; print(torch.__version__, torch.version.cuda)\"",
                             quiet=True).strip().splitlines()[-1]
        print(f"{_arm} venv torch: {VENV_CUDA[_arm]}")
        SUB[_arm] = (_d, _py)
    return BASE, SUB, UV_ENV, VENV_CUDA


@app.cell
def _():
    import requests as requests_mod

    return (requests_mod,)


@app.cell
def _(Path, UV_ENV, os, requests_mod, sh, subprocess, tail, time):
    # graders' venv + vLLM (one server at a time)
    GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)


    def cu13_dirs():
        return sorted({str(p.parent) for p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})


    if not (GRADER_REPO / ".venv" / "bin" / "python").exists() or not cu13_dirs():
        sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
    GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
    _cu = cu13_dirs()
    assert _cu, "libcudart.so.13 not found in the graders' venv"
    SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(_cu + [os.environ.get("LD_LIBRARY_PATH", "")])}
    SERVER = {"model": None, "proc": None}


    def server_up(port=8000):
        try:
            return requests_mod.get(f"http://localhost:{port}/health", timeout=2).status_code == 200
        except Exception:
            return False


    def kill_stale():
        sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)
        time.sleep(5)
        SERVER.update(model=None, proc=None)


    def serve(model, log, port=8000, gpu_util=0.90, max_num_seqs=96, wait_s=1800):
        key = (str(model), max_num_seqs)
        if SERVER["model"] == key and server_up(port):
            return SERVER["proc"]
        kill_stale()
        cmd = [GPY, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
               "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
               "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
               "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
               "--max-num-seqs", str(max_num_seqs)]
        env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
        env["PATH"] = str(Path(GPY).parent) + os.pathsep + env.get("PATH", "")
        env.update(SERVER_ENV)
        p = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env)
        for i in range(wait_s // 10):
            if server_up(port):
                print(f"server up after ~{i * 10}s")
                SERVER.update(model=key, proc=p)
                return p
            if p.poll() is not None:
                print("SERVER DIED")
                tail(log, 80)
                return None
            time.sleep(10)
        print("timed out; inspect", log)
        return None

    return GPY, kill_stale, serve, server_up


@app.cell
def _(
    GPY,
    Path,
    hf_partial_download,
    hf_partial_upload,
    json,
    kill_stale,
    partial_sync,
    run_logged,
    serve,
    server_up,
    tail,
):
    # generation with restarts (HF-mirrored progress)
    def gen_traces(model, dataset, out, log, vlog, samples, first_sample=0, label="m", max_seqs=96,
                   tries=3, sync_s=600):
        out = Path(out)
        part = out.with_suffix(".partial.jsonl")
        n0 = partial_sync.restore(part, hf_partial_download(part))
        print(f"[gen] {out.name}: {n0} completions already done")
        mins = 0.0
        for attempt in range(1, tries + 1):
            assert serve(model, vlog, max_num_seqs=max_seqs) is not None, f"vLLM failed to start; read {vlog}"
            cmd = (f"{GPY} tools/generate_traces.py --dataset {dataset} --samples {samples} "
                   f"--first_sample {first_sample} --concurrency {max_seqs} --label {label} --output {out}")
            with partial_sync.PartialSync(part, hf_partial_upload(part), every_s=sync_s):
                r = run_logged(cmd, log)
            mins += r["minutes"]
            tail(log, 3)
            if r["rc"] == 0 and out.exists() and json.loads(out.read_text())["summary"]["complete"]:
                return {"minutes": round(mins, 2), "attempts": attempt}
            print(f"[gen] attempt {attempt}: incomplete (rc {r['rc']}, server up: {server_up()}); restarting")
            kill_stale()
        raise RuntimeError(f"{out.name} still incomplete after {tries} attempts; rerun the notebook (it resumes)")

    return (gen_traces,)


@app.cell
def _(
    BASE,
    EVAL_POOL,
    EVAL_SAMPLE,
    SUB,
    SUBMITTED,
    VENV_CUDA,
    WORK,
    gen_traces,
    json,
    kill_stale,
    run_logged,
    shutil,
    snapshot_download,
    stage_done,
    stage_fetch,
    stage_push,
    tail,
):
    # stages q4_gen_<arm>: base served as is; each submission downloaded at its submitted commit and
    # restored by its own decompress.py (offline, as the graders run it)
    GEN = {}
    for _arm in ("base", "s20", "s10"):
        _st = f"q4_gen_{_arm}"
        _out = f"results/fint_{_st}.json"
        GEN[_arm] = _out
        if stage_done(_st):
            stage_fetch(_st, f"fint_{_st}.json", _out)
            print(f"{_st}: done on HF, skipped")
            continue
        _info = {}
        if _arm == "base":
            _model = BASE
        else:
            _repo, _rev, _ = SUBMITTED[_arm]
            _d, _py = SUB[_arm]
            _ck = WORK / "artifacts" / f"q4_{_arm}" / "compressed"
            _model = WORK / "artifacts" / f"q4_{_arm}" / "restored"
            if not (_ck / "compression_config.json").exists():
                snapshot_download(_repo, revision=_rev, local_dir=str(_ck))
            _cfg = json.loads((_ck / "compression_config.json").read_text())
            _info = {"repo": _repo, "revision": _rev, "size": _cfg.get("size"), "venv_torch": VENV_CUDA[_arm]}
            if not (_model / "config.json").exists():
                shutil.rmtree(_model, ignore_errors=True)
                _log = f"logs/fin_{_st}_restore.log"
                _r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {_py} decompress.py "
                                f"--model_name Qwen-3.5-4B --checkpoint_path {_ck} --output_path {_model}",
                                _log, cwd=_d)
                tail(_log, 3)
                assert _r["rc"] == 0, f"decompress failed; read {_log}"
                _info["decompress_min"] = _r["minutes"]
        _g = gen_traces(_model, EVAL_POOL, _out, f"logs/fin_{_st}.log", f"logs/fin_{_st}_vllm.log", samples=1,
                        first_sample=EVAL_SAMPLE, label=_arm)
        kill_stale()
        if _arm != "base":
            shutil.rmtree(_model, ignore_errors=True)
        stage_push(_st, [_out, f"logs/fin_{_st}.log"], {**_info, **_g})
    return (GEN,)


@app.cell
def _(GEN, Path, STAGE_DIR, json, sh, stage_done, stage_push, sys):
    # stage q4_decl: paired vs base (all 258) + per-source accuracy / parse / truncation
    _models = " ".join(f"--model {k}={v}" for k, v in GEN.items())
    sh(f"{sys.executable} evaluation/analyze_runs.py {_models} --ref base --out results/fin_q4_decl")
    _md = Path("results/fin_q4_decl.md").read_text()
    _rows, _per = [], {}
    for _arm, _f in GEN.items():
        _recs = [r for r in json.loads(Path(_f).read_text())["records"] if not r.get("skipped")]
        for _src in sorted({r["qid"].split("/")[0] for r in _recs}) + ["ALL"]:
            _rs = [r for r in _recs if _src == "ALL" or r["qid"].split("/")[0] == _src]
            _n = len(_rs)
            _c = sum(r["correct"] for r in _rs)
            _p = sum(r.get("pred") is not None for r in _rs) / _n
            _t = sum(r["truncated"] for r in _rs) / _n
            _per.setdefault(_src, {})[_arm] = {"n": _n, "correct": _c, "acc": round(_c / _n, 3),
                                               "parse": round(_p, 3), "trunc": round(_t, 3)}
    _arms = list(GEN)
    _tab = ["| source | n | " + " | ".join(f"{a} acc (parse, trunc)" for a in _arms) + " |",
            "|---|---|" + "---|" * len(_arms)]
    for _src, _v in _per.items():
        _n = next(iter(_v.values()))["n"]
        _tab.append(f"| {_src} | {_n} | " + " | ".join(
            f"{_v[a]['correct']}/{_v[a]['n']} = {_v[a]['acc']:.3f} ({_v[a]['parse']:.2f}, {_v[a]['trunc']:.2f})"
            if a in _v else "-" for a in _arms) + " |")
    _out = _md + "\n\n## Per source (1 sample, graders' request)\n\n" + "\n".join(_tab) + "\n"
    Path("results/fin_q4_decl.md").write_text(_out)
    Path("results/fin_q4_per_source.json").write_text(json.dumps(_per, indent=1))
    if not stage_done("q4_decl"):
        stage_push("q4_decl", ["results/fin_q4_decl.md", "results/fin_q4_decl.json",
                               "results/fin_q4_per_source.json"], {"per_source": _per})
    print(_out)
    print(f"({STAGE_DIR})")
    return


if __name__ == "__main__":
    app.run()
