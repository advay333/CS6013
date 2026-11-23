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
    # Final phase, 10% step 4 (Q5): a second recovery round on top of Q3

    **Why:** Q3 (12M tokens, row scales + norms + raw DeltaNet) took proxy KL 0.182 -> 0.144 and
    hmmt_eval 0.039 -> 0.098, and its loss was still falling when the cosine schedule ended (lr at
    10% of peak). Q5 starts from Q3's recovered model (`q3_artifacts/rec_deep`, no penalty) and runs
    **one more pass over the whole A2 SFT pool** (every trace <= 20K tokens, P1-proxy problems out,
    ~16M tokens, new shuffle) at a lower peak lr (1.5e-4). The row scales compose
    (steps x g3 x g5), the norms and raw DeltaNet tensors are replaced: **still zero extra bytes**.
    Then u is refitted at b = -5 (Q3's pick; b = -3/-4/-5 were within noise).

    **Decision on 2 samples:** hmmt_eval (153) x samples 0 and 1 for Q5 and for the shipped Q3
    (its sample 0 is reused from `final_q3`, so only sample 1 is new) = 306 paired problem-samples
    each. **Ship only if** Q5 is above Q3 on that AND its proxy KL is lower.

    | stage | what | time (est.) |
    |---|---|---|
    | setup | venvs, A2 merged, P1 teacher, full-pool A2 top-32 teacher cache | ~45 min |
    | `q5_rec` | restore Q3 rec -> recover again, KL to A2, ~16M tokens -> artifact -> restore -> proxy | ~85 min |
    | `q5_pen_b5` | penalty refitted on the round-2 model, b = -5 -> artifact (stored) | ~5 min |
    | `q5_gen_*` | Q5 x samples 0, 1; Q3 x sample 1 (hmmt_eval, graders' request) | ~25 min each |
    | `q5_decl` | paired table vs Q3; the pick | 1 min |

    **Total ~3.5-4 h**, then (if it ships) `final_p08` (~45 min). Nothing is pushed to the submission
    repo here: ship by setting `WINNER` in `final_p08_sub10_rehearsal_molab.py` and rerunning it.
    **Restarts:** rerun everything; finished stages (`final_q5/<stage>/DONE.json`) are skipped,
    training resumes from its HF checkpoint, generation from its HF progress file.
    **Before running:** a cell `HF_TOKEN = "..."`. **Send back** what the summary cell prints.
    """)
    return


@app.cell
def _():
    # helpers + knobs
    import json
    import os
    import random
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    FORCE = set()
    A2_RUN = "a2f153_c24k_r32_lr2e-04_cw256x2_s0"
    CALIB_SPEC = ("hf://advay333/23B1225-cs6013-traces@2b876efb90772b41ad46f7fb075296252ebc14f2/"
                  "final_a2/calib/a2_calib_f153_c24k.jsonl")
    BASE_ART = "q3_artifacts/rec_deep"                 # Q3's recovered build (no penalty): round 2 starts here
    CONTROL_ART = "q3_artifacts/rec_deep_pen_b5"        # the shipped 10% (Q3 b5)
    TRAIN_TOKENS, TRAIN_MAXLEN, TEACHER_K = 18_000_000, 20000, 32   # cap; the pool <= 20K is ~16M
    TOKENS_PER_STEP, LR = 65536, 1.5e-4
    BIASES = (-5.0,)
    EVAL_POOL, EVAL_SAMPLES = "data/pools/final/hmmt_eval.jsonl", (0, 1)
    SIZE_LIMIT = 0.0975
    STAGE_DIR = "final_q5"


    def btag(b):
        return f"b{abs(b):g}".replace(".", "p")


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
        A2_RUN,
        BASE_ART,
        BIASES,
        CALIB_SPEC,
        CONTROL_ART,
        EVAL_POOL,
        EVAL_SAMPLES,
        FORCE,
        LR,
        Path,
        SIZE_LIMIT,
        STAGE_DIR,
        TEACHER_K,
        TOKENS_PER_STEP,
        TRAIN_MAXLEN,
        TRAIN_TOKENS,
        btag,
        json,
        os,
        random,
        run_logged,
        sh,
        shutil,
        subprocess,
        sys,
        tail,
        time,
    )


@app.cell
def _(FORCE, HF_TOKEN, Path, STAGE_DIR, json, os, sh, shutil, sys, time):
    # repo + HF + stage bookkeeping + artifact store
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
    SUB10 = WORK / "Final" / "Compression_10" / "Submission01"
    for _f, _needle in ((WORK / "training/train.py", "recover_extra"),
                        (WORK / "tools/apply_recovery.py", "override every token"),
                        (WORK / "tools/partial_sync.py", "PartialSync")):
        assert _f.exists() and _needle in _f.read_text(), f"{_f.name}: push the Q3 commit first (Q5 reuses its tools)"
    sys.path.insert(0, str(WORK / "tools"))
    import partial_sync

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    TRAIN_REPO = "advay333/23B1225-cs6013-train"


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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final Q5 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_info(name):
        return json.loads(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json",
                                               repo_type="dataset")).read_text())


    def stage_fetch(name, fname, dest):
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{fname}",
                                                  repo_type="dataset")).read_bytes())
        return dest


    def q3_fetch(name, fname, dest):
        """A file of Q3's (final_q3/<name>/<fname>): its stored control run and proxy summary."""
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(TRACES_REPO, f"final_q3/{name}/{fname}",
                                                  repo_type="dataset")).read_bytes())
        return str(dest)


    def store_artifact(local, path_in_repo, msg):
        try:
            if not HF.file_exists(TRAIN_REPO, f"{path_in_repo}/compression_config.json"):
                HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(local), path_in_repo=path_in_repo,
                                 commit_message=msg)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"artifact upload FAILED ({type(e).__name__}: {e}); continuing")
            return False


    def get_artifact(path_in_repo, local):
        local = Path(local)
        if (local / "compression_config.json").exists():
            return True
        if not HF.file_exists(TRAIN_REPO, f"{path_in_repo}/compression_config.json"):
            return False
        dl = WORK / "artifacts" / "_q5_dl"
        shutil.rmtree(dl, ignore_errors=True)
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{path_in_repo}/*"], local_dir=str(dl))
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(local, ignore_errors=True)
        shutil.move(str(dl / path_in_repo), str(local))
        shutil.rmtree(dl, ignore_errors=True)
        return True


    def hf_partial_upload(local):
        def up(snap):
            HF.upload_file(path_or_fileobj=str(snap), path_in_repo=f"{STAGE_DIR}/_partial/{Path(local).name}",
                           repo_id=TRACES_REPO, repo_type="dataset", commit_message=f"Q5 progress {Path(local).name}")
        return up


    def hf_partial_download(local):
        def down():
            rp = f"{STAGE_DIR}/_partial/{Path(local).name}"
            if not HF.file_exists(TRACES_REPO, rp, repo_type="dataset"):
                return None
            return Path(hf_hub_download(TRACES_REPO, rp, repo_type="dataset", force_download=True))
        return down

    return (
        SUB10,
        TRAIN_REPO,
        WORK,
        get_artifact,
        hf_partial_download,
        hf_partial_upload,
        partial_sync,
        q3_fetch,
        snapshot_download,
        stage_done,
        stage_fetch,
        stage_info,
        stage_push,
        store_artifact,
    )


@app.cell
def _(Path, SUB10, os, sh, shutil, snapshot_download, sys):
    # training venv, base, the 10% submission's own venv
    UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
              "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q -U uv")
    _tv = Path.home() / "venv_train"
    TPY = str(_tv / "bin" / "python")
    if not Path(TPY).exists():
        sh(f"{UV_ENV} uv venv --python 3.12 {_tv}", check=True)
        sh(f"{UV_ENV} uv pip install --python {TPY} --index-strategy unsafe-best-match "
           "--extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0 "
           "transformers==5.16.1 accelerate==1.14.0 safetensors==0.8.0 huggingface-hub==1.29.0 "
           "tokenizers==0.23.1 numpy==2.2.6 pyyaml einops", check=True, quiet=True)
        sh(f"{UV_ENV} uv pip install --python {TPY} --no-deps fla-core flash-linear-attention", quiet=True)
    sh(f"{TPY} -c \"import torch, fla; print(torch.__version__, torch.cuda.is_available(), 'fla', fla.__version__)\"")
    TENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    BASE = snapshot_download("Qwen/Qwen3.5-4B")
    SPY10 = SUB10 / ".venv" / "bin" / "python"
    if not SPY10.exists():
        _had = (SUB10 / "uv.lock").exists()
        sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB10, check=True, quiet=True)
        if not _had and (SUB10 / "uv.lock").exists():
            (SUB10 / "uv.lock").unlink()
    return BASE, SPY10, TENV, TPY, UV_ENV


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
    A2_RUN,
    BASE,
    Path,
    TEACHER_K,
    TENV,
    TPY,
    TRAIN_MAXLEN,
    TRAIN_REPO,
    TRAIN_TOKENS,
    WORK,
    kill_stale,
    random,
    run_logged,
    snapshot_download,
    tail,
):
    # A2 merged; A2 teachers: the P1 proxy (top-64, evaluation) and the 12M-token training subset (top-32)
    import torch as _torch

    kill_stale()
    MERGED = WORK / "artifacts" / f"merged_{A2_RUN}"
    if not (MERGED / "config.json").exists():
        _dl = WORK / "artifacts" / "train" / "_dl"
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{A2_RUN}/final/*"], local_dir=str(_dl))
        _r = run_logged(f"{TPY} training/merge.py --base {BASE} --trained {_dl / A2_RUN / 'final'} "
                        f"--out {MERGED} --manifest results/fin_q5_merge_a2.json", "logs/fin_q5_merge_a2.log", env=TENV)
        assert _r["rc"] == 0, "merge failed"
    P1_SEQS = Path("results/fin_p1_proxy_seqs.pt")
    TEACHER_P1 = WORK / "artifacts" / "fin_q5_teacher_p1.pt"
    if not TEACHER_P1.exists():
        _r = run_logged(f"{TPY} evaluation/proxy_kl.py base --model {MERGED} --seqs {P1_SEQS} --out {TEACHER_P1}",
                        "logs/fin_q5_teacher_p1.log", env=TENV)
        assert _r["rc"] == 0, "P1 teacher failed"
    TRAIN_SEQS = Path("results/fin_q5_train_seqs.pt")
    if not TRAIN_SEQS.exists():
        _p1q = {s["qid"] for s in _torch.load(P1_SEQS, weights_only=False)["seqs"]}
        _sft = _torch.load("results/fin_a2_data_f153_c24k_sft.pt", weights_only=False)
        _pool = [s for s in _sft["seqs"] if s["qid"] not in _p1q and len(s["ids"]) <= TRAIN_MAXLEN]
        random.Random(1).shuffle(_pool)          # a new order for round 2
        _pick, _n = [], 0
        for _s in _pool:
            if _n >= TRAIN_TOKENS:
                break
            _pick.append(_s)
            _n += len(_s["ids"])
        _torch.save({"seqs": _pick, "special": _sft["special"]}, TRAIN_SEQS)
        print(f"recovery data: {len(_pick)} traces, {_n:,} tokens of {sum(len(s['ids']) for s in _pool):,} available")
    TEACHER_TRAIN = WORK / "artifacts" / "fin_q5_teacher_train.pt"
    if not TEACHER_TRAIN.exists():
        _r = run_logged(f"{TPY} evaluation/proxy_kl.py base --model {MERGED} --seqs {TRAIN_SEQS} --k {TEACHER_K} "
                        f"--out {TEACHER_TRAIN}", "logs/fin_q5_teacher_train.log", env=TENV)
        tail("logs/fin_q5_teacher_train.log", 2)
        assert _r["rc"] == 0, "training teacher failed; read logs/fin_q5_teacher_train.log"
    print(f"teacher caches: P1 {TEACHER_P1.stat().st_size / 2 ** 20:.0f} MiB, "
          f"train {TEACHER_TRAIN.stat().st_size / 2 ** 20:.0f} MiB")
    return TEACHER_P1, TEACHER_TRAIN


@app.cell
def _(SPY10, SUB10, TEACHER_P1, TENV, TPY, json, run_logged, shutil, tail):
    def proxy(name, model_dir, out, log):
        r = run_logged(f"{TPY} evaluation/proxy_kl.py cand --cache {TEACHER_P1} --model {name}={model_dir} "
                       f"--out {out}", log, env=TENV)
        tail(log, 2)
        assert r["rc"] == 0, f"proxy failed; read {log}"
        return json.loads(open(out).read())["models"][name]["summary"]


    def restore(ck, out, log):
        if (out / "config.json").exists():
            return None
        shutil.rmtree(out, ignore_errors=True)
        r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {SPY10} decompress.py "
                       f"--model_name Qwen-3.5-4B --checkpoint_path {ck} --output_path {out}", log, cwd=SUB10)
        tail(log, 3)
        assert r["rc"] == 0, f"decompress failed; read {log}"
        return r["minutes"]

    return proxy, restore


@app.cell
def _(
    BASE_ART,
    LR,
    SIZE_LIMIT,
    TEACHER_TRAIN,
    TENV,
    TOKENS_PER_STEP,
    TPY,
    TRAIN_REPO,
    WORK,
    get_artifact,
    json,
    kill_stale,
    proxy,
    restore,
    run_logged,
    sh,
    shutil,
    stage_done,
    stage_push,
    store_artifact,
    tail,
):
    # stage q5_rec: round-2 recovery from Q3's recovered build (row scales compose, norms/raw replaced)
    REC_CK = WORK / "artifacts" / "q5_rec" / "compressed"
    REC_R = WORK / "artifacts" / "q5_rec" / "restored"
    REC_ART = "q5_artifacts/rec_round2"
    _base_ck = WORK / "artifacts" / "q5_base" / "compressed"
    _base_r = WORK / "artifacts" / "q5_base" / "restored"
    if not get_artifact(REC_ART, REC_CK):
        kill_stale()
        assert get_artifact(BASE_ART, _base_ck), f"{BASE_ART} not in the train repo"
        assert "recovery" in json.loads((_base_ck / "compression_config.json").read_text()), \
            f"{BASE_ART} is not Q3's recovered build"
        restore(_base_ck, _base_r, "logs/fin_q5_base.log")
        _run = "q5_rec_round2"
        _out = WORK / "artifacts" / "train" / _run
        if not (_out / "final" / "trainable.safetensors").exists():
            _log = f"logs/fin_q5_train_{_run}.log"
            _r = run_logged(f"{TPY} training/train.py --model {_base_r} --teacher {TEACHER_TRAIN} --loss kl "
                            f"--mode recover --recover_extra --lr {LR} --epochs 1 --max_len 20001 "
                            f"--tokens_per_step {TOKENS_PER_STEP} --warmup 10 --save_every 20 --out_dir {_out} "
                            f"--run {_run} --hub_repo {TRAIN_REPO} --resume", _log, env=TENV)
            tail(_log, 4)
            assert _r["rc"] == 0, f"train failed; read {_log} (rerun resumes from the HF checkpoint)"
        sh(f"{TPY} tools/apply_recovery.py artifact --artifact {_base_ck} --trained {_out / 'final'} "
           f"--out {REC_CK}", check=True)
        store_artifact(REC_CK, REC_ART, "Q5 10% round-2 recovery on top of Q3 rec_deep, no penalty")
        shutil.rmtree(_base_r, ignore_errors=True)
    REC_META = json.loads((REC_CK / "compression_config.json").read_text())
    assert REC_META["size"]["size_frac"] < SIZE_LIMIT and "recovery" in REC_META
    restore(REC_CK, REC_R, "logs/fin_q5_rec.log")
    if not stage_done("q5_rec"):
        _s = proxy("rec_round2", REC_R, "results/fin_q5_proxy_rec_round2.json", "logs/fin_q5_rec.log")
        stage_push("q5_rec", ["results/fin_q5_proxy_rec_round2.json", "logs/fin_q5_rec.log",
                              "logs/fin_q5_train_q5_rec_round2.log"],
                   {"size": REC_META["size"], "summary": _s, "recovery": REC_META["recovery"], "artifact": REC_ART})
    else:
        print("q5_rec: done on HF, skipped")
    return REC_CK, REC_R


@app.cell
def _(
    BIASES,
    CALIB_SPEC,
    REC_CK,
    REC_R,
    SIZE_LIMIT,
    SUB10,
    TPY,
    WORK,
    btag,
    get_artifact,
    json,
    sh,
    stage_done,
    stage_push,
    store_artifact,
):
    # stage q5_pen_b5: u refitted on the round-2 model, every penalised token at b
    PEN = {}
    for _b in BIASES:
        _t = btag(_b)
        _ck = WORK / "artifacts" / f"q5_pen_{_t}" / "compressed"
        _art = f"q5_artifacts/rec_round2_pen_{_t}"
        if not get_artifact(_art, _ck):
            sh(f"{TPY} tools/apply_recovery.py penalty --artifact {REC_CK} --restored {REC_R} "
               f"--config {SUB10 / 'compression/head_penalty.json'} --calibration '{CALIB_SPEC}' "
               f"--code {SUB10} --bias {_b} --out {_ck}", check=True)
            store_artifact(_ck, _art, f"Q5 10% round-2 recovery + penalty b={_b}")
        _m = json.loads((_ck / "compression_config.json").read_text())
        assert all(x == _b for x in _m["head_penalty"]["bias"]) and _m["size"]["size_frac"] < SIZE_LIMIT
        PEN[_t] = {"ck": _ck, "art": _art}
        if not stage_done(f"q5_pen_{_t}"):
            stage_push(f"q5_pen_{_t}", [], {"bias": _b, "artifact": _art, "size": _m["size"],
                                            "h_u": _m["head_penalty"]["fit"]["all_positions"]})
    return (PEN,)


@app.cell
def _(
    CONTROL_ART,
    EVAL_POOL,
    EVAL_SAMPLES,
    PEN,
    REC_R,
    WORK,
    gen_traces,
    get_artifact,
    kill_stale,
    q3_fetch,
    restore,
    shutil,
    stage_done,
    stage_fetch,
    stage_push,
):
    # stages q5_gen_<arm>_s<k>: hmmt_eval with the graders' request, samples 0 and 1.
    # The control (shipped Q3 b5) sample 0 is Q3's own run (final_q3/q3_gen_b5): same artifact, same seed.
    shutil.rmtree(REC_R, ignore_errors=True)            # ~9 GB; the penalty arm restores its own
    ARMS = {"control": (CONTROL_ART, WORK / "artifacts" / "q5_control" / "compressed"),
            **{t: (v["art"], v["ck"]) for t, v in PEN.items()}}
    GEN = {a: [] for a in ARMS}
    GEN["control"].append(q3_fetch("q3_gen_b5", "fint_q3_gen_b5.json", "results/fint_q3_gen_b5.json"))
    for _arm, (_art, _ck) in ARMS.items():
        _r = _ck.parent / "restored"
        for _k in EVAL_SAMPLES:
            if _arm == "control" and _k == 0:
                continue
            _st = f"q5_gen_{_arm}_s{_k}"
            _out = f"results/fint_{_st}.json"
            GEN[_arm].append(_out)
            if stage_done(_st):
                stage_fetch(_st, f"fint_{_st}.json", _out)
                print(f"{_st}: done on HF, skipped")
                continue
            assert get_artifact(_art, _ck), f"{_art} not in the train repo"
            restore(_ck, _r, f"logs/fin_{_st}_restore.log")
            _g = gen_traces(_r, EVAL_POOL, _out, f"logs/fin_{_st}.log", f"logs/fin_{_st}_vllm.log", samples=1,
                            first_sample=_k, label=_arm)
            stage_push(_st, [_out, f"logs/fin_{_st}.log"], {"artifact": _art, "sample": _k, **_g})
        kill_stale()
        shutil.rmtree(_r, ignore_errors=True)
    return (GEN,)


@app.cell
def _(
    GEN,
    Path,
    STAGE_DIR,
    json,
    q3_fetch,
    sh,
    stage_done,
    stage_info,
    stage_push,
    sys,
):
    # stage q5_decl: paired vs the shipped Q3 on 2 samples; ship only if more accurate AND lower proxy KL
    _models = " ".join(f"--model {k}={f}" for k, fs in GEN.items() for f in fs)
    sh(f"{sys.executable} evaluation/analyze_runs.py {_models} --ref control --out results/fin_q5_decl")
    _j = json.loads(Path("results/fin_q5_decl.json").read_text())
    _md = Path("results/fin_q5_decl.md").read_text()
    _acc = {k: v["accuracy"] for k, v in _j["metrics"].items()}
    _kl5 = stage_info("q5_rec")["summary"]["kl"]
    _kl3 = json.loads(Path(q3_fetch("q3_rec", "DONE.json", "results/fin_q3_rec_DONE.json")).read_text())[
        "summary"]["kl"]
    _best = max((k for k in _acc if k != "control"), key=lambda k: _acc[k]) if _acc else None
    _ship = _best is not None and _acc[_best] > _acc.get("control", 1.0) and _kl5 < _kl3
    _pick = stage_info(f"q5_pen_{_best}")["artifact"] if _ship else None
    _line = (f"\n**PICK: {_best}** (acc {_acc[_best]:.3f} vs Q3 {_acc['control']:.3f}, 2 samples; proxy kl "
             f"{_kl5:.4f} vs {_kl3:.4f}) -> set WINNER = '{_pick}' (EXPECT_BIAS -5) in "
             "final_p08_sub10_rehearsal_molab.py and rerun it" if _ship else
             f"\n**KEEP the shipped Q3 10%**: acc {_acc} (2 samples), proxy kl {_kl5:.4f} vs Q3 {_kl3:.4f}")
    Path("results/fin_q5_decl.md").write_text(_md + _line + "\n")
    if not stage_done("q5_decl"):
        stage_push("q5_decl", ["results/fin_q5_decl.md", "results/fin_q5_decl.json"],
                   {"acc": _acc, "kl_q5": _kl5, "kl_q3": _kl3, "pick": _pick, "best_arm": _best})
    print(_md + _line)
    print(f"\nproxy (P1, vs A2): Q5 round 2 {stage_info('q5_rec')['summary']}  [Q3: kl {_kl3:.4f}]  ({STAGE_DIR})")
    return


if __name__ == "__main__":
    app.run()
