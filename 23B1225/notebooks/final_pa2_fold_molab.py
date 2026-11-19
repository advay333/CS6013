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
    # Final phase, A2: fold HMMT into the concise SFT, then pick the 20% submission

    **Why:** A1 (concise self-distillation, 19.181%) is the best 20% build so far (hmmt_eval 0.518,
    +3.9 vs base). It trained on only 21 HMMT problems (midterm-50 problems with a usable base trace).
    A2 retrains with every HMMT problem that has a usable trace (correct, finished, <= 24K tokens)
    from base (8 seeds), A1 bf16 (2) or the A1 20% build (4): ~92 HMMT traces. Then A1 and A2 are each
    built at two head-penalty strengths with GPTQ calibration drawn from the SFT traces, and the
    declaration cell picks the submission.

    | stage | what | time (est.) |
    |---|---|---|
    | `a2_data_<tag>` | A1's training traces + HMMT traces (shortest correct per problem, `training/build_sft.py`); the UNSEEN set = hmmt_eval problems with no trace in it; GPTQ calibration (128 SFT traces >= 12K tokens) to HF, pinned | ~10 min |
    | `a2_base_unseen_<tag>` | base on the unseen problems, FRESH samples 8-9 (0-7 chose the traces) | ~45 min |
    | `a2_train_<RUN>` | LoRA r32, one epoch (A1's recipe) | ~2 h |
    | `a2_v_<variant>` x 4 | compress (calibration + `b` overrides) -> offline restore -> checks (b and calibration in the artifact; projection ~ 1; h.u ~ 1) -> hmmt_eval x 2, FRESH samples 4-5 | ~1.6 h each |
    | declaration | b per model on all 153; A1 vs A2 and both vs base on the UNSEEN problems; the pick | 1 min |

    Variants: A2 at b = -3 and -1.5; A1 at -1.5 (new calibration); the EXISTING A1 artifact (b = -3, old
    calibration) re-evaluated on fresh samples. `A1_M3_REBUILD` adds A1 at -3 with the new calibration
    (isolates the calibration change; +1.6 h).

    **Fresh samples.** The unseen set is DEFINED by base / A1 failing on their old samples, so scoring
    those samples would favour any newcomer (regression to the mean). Every number on the unseen set
    uses samples drawn after the selection: candidates 4-5, base 8-9.

    **Restarts:** rerun everything after any stop; finished stages (`final_a2/<stage>/DONE.json`) are
    skipped, generation resumes from its HF progress file, training from its HF checkpoint, artifacts
    are reused from HF. **Before running:** a cell `HF_TOKEN = "..."` (write). **Send back** what the
    declaration cell prints.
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

    FORCE = set()                     # stage names to redo even if DONE on HF
    # A1 (finished; final_a1/ on HF): its adapter, training traces and HMMT evaluations
    A1_RUN = "a1H24kr1_c24k_m50_r32_lr0.0002_cw256x2_s160"
    A1_KEY = f"{A1_RUN}_final"
    A1_GEN = ["a1_genH24k_0of8", "a1_genH24k_1of8", "a1_genH24k_rest_0of3", "a1_genH24k_rest_1of3",
              "a1_genH24k_rest_2of3"]
    GEN_POOL = "data/pools/final/a1_gen_H.jsonl"
    MAX_COMPLETION, MAX_LEN = 24000, 25000
    # HMMT problems WITH a usable trace kept out of A2's training (seeded), so the unseen set also has
    # problems of normal difficulty. 0 = every usable HMMT trace is trained on (the plan, 2026-11-18).
    HOLD_SLICE = 0
    LORA_RANK, LR, CLOSE_WINDOW, CLOSE_WEIGHT = 32, 2e-4, 256, 2.0
    # SAVE_EVERY = CHUNK_STEPS: every hub checkpoint push keeps its old copy in the repo's history
    # (4 filled the 100 GB private quota, 2026-11-18); not a --resume key, so safe to change mid-run
    TOKENS_PER_STEP, SAVE_EVERY, CHUNK_STEPS, MAX_STEPS = 131072, 25, 25, 0   # 0 = one epoch
    CALIB_N, CALIB_MIN = 128, 12000   # calibration: traces drawn from the SFT set, completion >= 12K
    EVAL_FIRST, EVAL_SAMPLES = 4, 2   # candidates' fresh samples (0-3 chose A2's traces)
    BASE_FIRST = 8                    # base's fresh samples on the unseen set (0-7 chose them)
    A1_M3_REBUILD = False             # also A1 at b=-3 with the NEW calibration (+1.6 h)
    UNSEEN_TOL = 0.02                 # A2 may trail A1 on the unseen set by at most this (point estimate)
    PEN_TOKENS = "13784,13428,3655,50821,32645,20734"
    # Names carry every setting that produced them (no dots), so nothing is reused by mistake.
    DATA_TAG = f"f153_c{MAX_COMPLETION // 1000}k" + (f"_h{HOLD_SLICE}" if HOLD_SLICE else "")
    A2_RUN = (f"a2{DATA_TAG}_r{LORA_RANK}_lr{LR:.0e}_cw{CLOSE_WINDOW}x{CLOSE_WEIGHT:g}"
              f"_s{MAX_STEPS}").replace(".", "p")
    A2_KEY = f"{A2_RUN}_final"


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
    return (
        A1_GEN,
        A1_KEY,
        A1_M3_REBUILD,
        A1_RUN,
        A2_RUN,
        BASE_FIRST,
        CALIB_MIN,
        CALIB_N,
        CHUNK_STEPS,
        CLOSE_WEIGHT,
        CLOSE_WINDOW,
        DATA_TAG,
        EVAL_FIRST,
        EVAL_SAMPLES,
        FORCE,
        GEN_POOL,
        HOLD_SLICE,
        LORA_RANK,
        LR,
        MAX_COMPLETION,
        MAX_LEN,
        MAX_STEPS,
        PEN_TOKENS,
        Path,
        SAVE_EVERY,
        TOKENS_PER_STEP,
        UNSEEN_TOL,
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
def _(FORCE, HF_TOKEN, Path, json, os, sh, sys, time):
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
    SUB = WORK / "Final" / "Compression_20" / "Submission01"
    for _f, _needle in ((WORK / "training/build_sft.py", "calib_out"),
                        (WORK / "evaluation/analyze_runs.py", "out_json"),
                        (WORK / "tools/head_bias.py", "never with_suffix"),
                        (WORK / "tools/trained_projection.py", "coef"),
                        (WORK / "tools/partial_sync.py", "PartialSync")):
        assert _f.exists() and _needle in _f.read_text(), f"{_f.name} is not the A2 version - push the A2 commit first"
    sys.path.insert(0, str(WORK / "tools"))
    sys.path.insert(0, str(WORK / "training"))
    import partial_sync

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    TRAIN_REPO = "advay333/23B1225-cs6013-train"
    STAGE_DIR = "final_a2"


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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final A2 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_info(name):
        return json.loads(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json",
                                               repo_type="dataset")).read_text())


    def stage_fetch(name, fname, dest):
        """A file of a final_a2 stage to `dest` (skipped if already there)."""
        return fetch(f"{STAGE_DIR}/{name}/{fname}", dest)


    def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
        """A file from HF to a local path (skipped if already there)."""
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
        return dest


    def hf_partial_upload(local):
        """Mirror a progress file to final_a2/_partial/ (tools/partial_sync.py)."""
        def up(snap):
            HF.upload_file(path_or_fileobj=str(snap), path_in_repo=f"{STAGE_DIR}/_partial/{Path(local).name}",
                           repo_id=TRACES_REPO, repo_type="dataset",
                           commit_message=f"A2 progress {Path(local).name}")
        return up


    def hf_partial_download(local):
        def down():
            rp = f"{STAGE_DIR}/_partial/{Path(local).name}"
            if not HF.file_exists(TRACES_REPO, rp, repo_type="dataset"):
                return None
            return Path(hf_hub_download(TRACES_REPO, rp, repo_type="dataset", force_download=True))
        return down

    return (
        HF,
        STAGE_DIR,
        SUB,
        TRACES_REPO,
        TRAIN_REPO,
        WORK,
        fetch,
        hf_partial_download,
        hf_partial_upload,
        partial_sync,
        snapshot_download,
        stage_done,
        stage_fetch,
        stage_info,
        stage_push,
    )


@app.cell
def _(Path, TRAIN_REPO, fetch, os, sh, shutil, snapshot_download, sys):
    # training venv (build_sft, train, merge, projection, h.u) + base + proxy sequences (h.u check)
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
    sh(f"{TPY} -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"")
    # fla = the fast Gated DeltaNet kernels: A1 trained at ~3.9K tok/s with them
    sh(f"{TPY} -c \"import fla; print('fla', fla.__version__)\" || echo 'fla NOT importable: training will be slow'")
    TENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    BASE = snapshot_download("Qwen/Qwen3.5-4B")
    SEQS = fetch("p1_artifacts/fin_p1_proxy_seqs.pt", "results/fin_p1_proxy_seqs.pt", TRAIN_REPO, "model")
    print("base", BASE, "| proxy seqs", SEQS)
    return BASE, SEQS, TENV, TPY, UV_ENV


@app.cell
def _():
    import requests as requests_mod

    return (requests_mod,)


@app.cell
def _(Path, UV_ENV, os, requests_mod, sh, subprocess, tail, time):
    # graders' venv + vLLM (one server at a time, tracked in SERVER)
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
    assert _cu, "libcudart.so.13 not found in the graders' venv; the server will not start"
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
        """The graders' launch line (only memory/batch knobs differ). Reuses a healthy server
        already serving `model` with the same batch size."""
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
        print(" ".join(cmd))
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
    # generation with restarts: HF-mirrored progress, server restarts, retries
    def gen_traces(model, dataset, out, log, vlog, samples, first_sample=0, cap=None, label="m",
                   max_seqs=96, extra="", tries=3, sync_s=600):
        """tools/generate_traces.py until the output is complete. Progress
        (<out>.partial.jsonl) is restored from HF first and mirrored to HF every
        `sync_s` seconds, so a wiped session resumes where it stopped. A failed
        attempt (dead server, dropped requests) restarts the server and resumes."""
        out = Path(out)
        part = out.with_suffix(".partial.jsonl")
        n0 = partial_sync.restore(part, hf_partial_download(part))
        print(f"[gen] {out.name}: {n0} completions already done")
        mins = 0.0
        for attempt in range(1, tries + 1):
            assert serve(model, vlog, max_num_seqs=max_seqs) is not None, f"vLLM failed to start; read {vlog}"
            cmd = (f"{GPY} tools/generate_traces.py --dataset {dataset} --samples {samples} "
                   f"--first_sample {first_sample} --concurrency {max_seqs} --label {label} "
                   f"--output {out}" + (f" --max_new_tokens {cap}" if cap else "") + (f" {extra}" if extra else ""))
            with partial_sync.PartialSync(part, hf_partial_upload(part), every_s=sync_s) as sync:
                r = run_logged(cmd, log)
            mins += r["minutes"]
            tail(log, 4)
            print(f"[gen] progress uploads to HF this attempt: {sync.uploads} "
                  f"(~1 per {sync_s // 60:.0f} min expected; 0 on a long run = restart protection NOT working)")
            if r["rc"] == 0 and out.exists() and json.loads(out.read_text())["summary"]["complete"]:
                return {"minutes": round(mins, 2), "attempts": attempt}
            print(f"[gen] attempt {attempt}: incomplete (rc {r['rc']}, server up: {server_up()}); restarting")
            kill_stale()
        raise RuntimeError(f"{out.name} still incomplete after {tries} attempts; rerun the notebook (it resumes)")

    return (gen_traces,)


@app.cell
def _(A1_GEN, A1_KEY, HOLD_SLICE, MAX_COMPLETION, Path, fetch, json):
    # inputs: every trace file A2's data draws on, and which HMMT problems A1 trained on
    import hashlib

    import build_sft as BSFT

    HMMT_POOL = "data/pools/final/hmmt_eval.jsonl"
    HMMT_ROWS = [json.loads(l) for l in open(HMMT_POOL, encoding="utf-8") if l.strip()]
    HMMT_QIDS = [r["qid"] for r in HMMT_ROWS]
    MID50 = {r["qid"] for r in HMMT_ROWS if r.get("in_mid50")}
    assert len(HMMT_ROWS) == 153 and len(MID50) == 50, (len(HMMT_ROWS), len(MID50))
    TRACE_FILES = {
        "a1_gen": [fetch(f"final_a1/{s}/fint_{s}.json", f"results/fint_{s}.json") for s in A1_GEN],
        "w07": [fetch(f"week07_run1/w07t_base_train_{s}.json", f"results/w07t_base_train_{s}.json")
                for s in ("t1_s0of2", "t1_s1of2", "t2_s0of4", "t2_s1of4")],
        "base_hmmt": [fetch("final_p02/fint_base_hmmt.json", "results/fint_base_hmmt.json")],
        "a1bf16_hmmt": [fetch(f"final_a1/a1_bf16_{A1_KEY}/fint_a1_bf16_{A1_KEY}.json",
                              f"results/fint_a1_bf16_{A1_KEY}.json")],
        "a1sub20_hmmt": [fetch(f"final_a1/a1_hmmt_{A1_KEY}/fint_a1_hmmt_{A1_KEY}.json",
                               f"results/fint_a1_hmmt_{A1_KEY}.json")],
    }


    def records(paths):
        out = []
        for p in paths:
            for r in json.loads(Path(p).read_text())["records"]:
                r["_file"] = Path(p).name
                out.append(r)
        return out


    def usable_qids(paths, qids):
        """Problems among `qids` with a usable trace (build_sft's own rule) in `paths`."""
        probs = {r["qid"]: r["problem"] for r in HMMT_ROWS if r["qid"] in qids}
        got, _ = BSFT.select_traces(records(paths), probs, "shortest", 1, MAX_COMPLETION, set(), set())
        return {r["qid"] for r in got}


    # A1 trained on the midterm-50 problems with a usable BASE trace (its build_sft flags)
    A1_HMMT = usable_qids(TRACE_FILES["base_hmmt"], MID50)
    _hmmt_files = TRACE_FILES["base_hmmt"] + TRACE_FILES["a1bf16_hmmt"] + TRACE_FILES["a1sub20_hmmt"]
    _coverable = usable_qids(_hmmt_files, set(HMMT_QIDS))
    # optional held-out slice: coverable problems A1 never trained on, chosen by a fixed hash
    SLICE = set(sorted(_coverable - A1_HMMT - MID50,
                       key=lambda q: hashlib.sha1(f"a2slice:{q}".encode()).hexdigest())[:HOLD_SLICE])
    SLICE_POOL = Path(f"results/a2_slice_h{HOLD_SLICE}.jsonl")
    if SLICE:
        SLICE_POOL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in HMMT_ROWS
                                      if r["qid"] in SLICE), encoding="utf-8", newline="\n")
    print(f"HMMT: A1 trained on {len(A1_HMMT)}; usable traces exist for {len(_coverable)} "
          f"(base + A1 bf16 + A1 20%); held-out slice {len(SLICE)}")
    return (
        A1_HMMT,
        HMMT_POOL,
        HMMT_QIDS,
        HMMT_ROWS,
        MID50,
        SLICE,
        SLICE_POOL,
        TRACE_FILES,
    )


@app.cell
def _(
    BASE,
    CALIB_MIN,
    CALIB_N,
    DATA_TAG,
    GEN_POOL,
    HF,
    HMMT_POOL,
    HMMT_QIDS,
    HMMT_ROWS,
    MAX_COMPLETION,
    Path,
    SLICE,
    SLICE_POOL,
    STAGE_DIR,
    TENV,
    TPY,
    TRACES_REPO,
    TRACE_FILES,
    TRAIN_REPO,
    fetch,
    json,
    kill_stale,
    run_logged,
    stage_done,
    stage_fetch,
    stage_info,
    stage_push,
    tail,
):
    # stage a2_data_<tag>: SFT set (A1's traces + HMMT), the UNSEEN set, eval seqs, GPTQ calibration
    import re

    DATA_STAGE = f"a2_data_{DATA_TAG}"
    SFT = Path(f"results/fin_{DATA_STAGE}_sft.pt")
    SFT_MAN = Path(f"results/fin_{DATA_STAGE}_sft.manifest.json")
    EVALSEQS = Path(f"results/fin_{DATA_STAGE}_eval.pt")
    UNSEEN_POOL = Path(f"results/a2_unseen_{DATA_TAG}.jsonl")
    CALIB = Path(f"results/a2_calib_{DATA_TAG}.jsonl")
    if not stage_done(DATA_STAGE):
        kill_stale()
        _log = f"logs/fin_{DATA_STAGE}.log"
        _all = [str(p) for k in TRACE_FILES for p in TRACE_FILES[k]]
        # Problem texts come only from the HMMT-level pool and hmmt_eval (Week07's easy problems drop
        # out as "problem not in --pools"); every hmmt_eval problem may be trained on.
        _r = run_logged(f"{TPY} training/build_sft.py --results {' '.join(_all)} "
                        f"--pools {GEN_POOL} {HMMT_POOL} --tokenizer {BASE} --policy shortest --per_problem 1 "
                        f"--max_completion {MAX_COMPLETION} --include_holdout"
                        + (f" --exclude_pool {SLICE_POOL}" if SLICE else "")
                        + f" --calib_out {CALIB} --calib_n {CALIB_N} --calib_min_completion {CALIB_MIN}"
                        f" --out {SFT}", _log, env=TENV)
        tail(_log, 40)
        assert _r["rc"] == 0, f"build_sft failed; read {_log}"
    else:
        print(f"{DATA_STAGE}: done on HF, skipped")
        stage_fetch(DATA_STAGE, SFT_MAN.name, SFT_MAN)
        fetch(f"a2_artifacts/{SFT.name}", SFT, TRAIN_REPO, "model")
    _m = json.loads(SFT_MAN.read_text())
    A2_TRAINED = set(_m["qids"])
    A2_HMMT = A2_TRAINED & set(HMMT_QIDS)
    UNSEEN = set(HMMT_QIDS) - A2_TRAINED            # never contributed a trace to A2 (nor to A1)
    UNSEEN_POOL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in HMMT_ROWS
                                   if r["qid"] in UNSEEN), encoding="utf-8", newline="\n")
    assert not (UNSEEN & A2_TRAINED) and not (SLICE & A2_TRAINED)
    print(f"A2 SFT: {_m['traces']} traces, {_m['completion_tokens']:,} completion tokens; HMMT trained "
          f"{len(A2_HMMT)}, UNSEEN {len(UNSEEN)} (held-out slice {len(SLICE & UNSEEN)})")
    print("chosen traces by file:", json.dumps(_m.get("by_file"), indent=1))
    if not stage_done(DATA_STAGE):
        # eval CE during training: base's correct solutions (<= 32K) of the UNSEEN problems
        _r2 = run_logged(f"{TPY} training/build_sft.py --results {TRACE_FILES['base_hmmt'][0]} "
                         f"--pools {UNSEEN_POOL} --tokenizer {BASE} --include_holdout --max_completion 32768 "
                         f"--out {EVALSEQS}", _log, env=TENV)
        assert _r2["rc"] == 0, f"eval set failed; read {_log}"
        assert _m["traces"] >= 1300 and len(A2_HMMT) >= 60, "fewer traces than planned - stop and report"
        for _f in (SFT, EVALSEQS):
            HF.upload_file(path_or_fileobj=str(_f), path_in_repo=f"a2_artifacts/{_f.name}", repo_id=TRAIN_REPO,
                           commit_message=f"A2 {_f.name}")
        # calibration: its own commit, pinned by id (hf://repo@<commit>/path, as compress.py requires)
        _ci = HF.upload_file(path_or_fileobj=str(CALIB), path_in_repo=f"{STAGE_DIR}/calib/{CALIB.name}",
                             repo_id=TRACES_REPO, repo_type="dataset", commit_message=f"A2 calibration {CALIB.name}")
        _oid = getattr(_ci, "oid", None)
        if not (_oid and re.fullmatch(r"[0-9a-f]{40}", str(_oid))):     # older hub clients: the head commit
            _oid = HF.list_repo_commits(TRACES_REPO, repo_type="dataset")[0].commit_id
        assert re.fullmatch(r"[0-9a-f]{40}", str(_oid)), f"no commit id for the calibration upload: {_ci!r}"
        assert HF.file_exists(TRACES_REPO, f"{STAGE_DIR}/calib/{CALIB.name}", repo_type="dataset", revision=_oid)
        _spec = f"hf://{TRACES_REPO}@{_oid}/{STAGE_DIR}/calib/{CALIB.name}"
        _em = json.loads(Path(f"results/fin_{DATA_STAGE}_eval.manifest.json").read_text())
        stage_push(DATA_STAGE, [SFT_MAN, Path(f"results/fin_{DATA_STAGE}_eval.manifest.json"), UNSEEN_POOL, _log],
                   {"traces": _m["traces"], "completion_tokens": _m["completion_tokens"],
                    "total_tokens": _m["total_tokens"], "by_source": _m["by_source"], "by_file": _m.get("by_file"),
                    "hmmt_trained": len(A2_HMMT), "unseen": len(UNSEEN), "slice": sorted(SLICE),
                    "eval_traces": _em["traces"], "calibration": _spec, "calibration_info": _m.get("calibration")})
    CALIB_SPEC = stage_info(DATA_STAGE)["calibration"]
    if not EVALSEQS.exists():
        fetch(f"a2_artifacts/{EVALSEQS.name}", EVALSEQS, TRAIN_REPO, "model")
    EVAL_TRACES = stage_info(DATA_STAGE)["eval_traces"]
    print("calibration:", CALIB_SPEC, "| eval traces:", EVAL_TRACES)
    data_done = True
    return (
        A2_HMMT,
        CALIB_SPEC,
        EVALSEQS,
        EVAL_TRACES,
        SFT,
        UNSEEN,
        UNSEEN_POOL,
        data_done,
    )


@app.cell
def _(
    BASE,
    BASE_FIRST,
    DATA_TAG,
    EVAL_SAMPLES,
    UNSEEN,
    UNSEEN_POOL,
    data_done,
    gen_traces,
    json,
    kill_stale,
    stage_done,
    stage_fetch,
    stage_push,
):
    # stage a2_base_unseen_<tag>: base on the unseen problems, FRESH samples (0-7 chose the set)
    assert data_done
    BASE_UNSEEN_STAGE = f"a2_base_unseen_{DATA_TAG}"
    BASE_UNSEEN_OUT = f"results/fint_{BASE_UNSEEN_STAGE}.json"
    if not stage_done(BASE_UNSEEN_STAGE):
        _log = f"logs/fin_{BASE_UNSEEN_STAGE}.log"
        _r = gen_traces(BASE, UNSEEN_POOL, BASE_UNSEEN_OUT, _log, "logs/fin_a2_vllm_base.log",
                        samples=EVAL_SAMPLES, first_sample=BASE_FIRST, label="base")
        kill_stale()
        _s = json.loads(open(BASE_UNSEEN_OUT).read())["summary"]
        print(BASE_UNSEEN_STAGE, {k: _s[k] for k in ("n", "accuracy", "truncation_rate")})
        stage_push(BASE_UNSEEN_STAGE, [BASE_UNSEEN_OUT, _log],
                   {**_r, "problems": len(UNSEEN), "samples": EVAL_SAMPLES, "first_sample": BASE_FIRST,
                    "accuracy": _s["accuracy"], "truncation_rate": _s["truncation_rate"]})
    else:
        print(f"{BASE_UNSEEN_STAGE}: done on HF, skipped")
        stage_fetch(BASE_UNSEEN_STAGE, f"fint_{BASE_UNSEEN_STAGE}.json", BASE_UNSEEN_OUT)
    base_unseen_done = True
    return BASE_UNSEEN_OUT, base_unseen_done


@app.cell
def _(
    A2_RUN,
    BASE,
    CHUNK_STEPS,
    CLOSE_WEIGHT,
    CLOSE_WINDOW,
    EVALSEQS,
    EVAL_TRACES,
    HF,
    LORA_RANK,
    LR,
    MAX_LEN,
    MAX_STEPS,
    SAVE_EVERY,
    SFT,
    TENV,
    TOKENS_PER_STEP,
    TPY,
    TRAIN_REPO,
    WORK,
    base_unseen_done,
    json,
    kill_stale,
    run_logged,
    shutil,
    stage_done,
    stage_push,
    tail,
):
    # stage a2_train_<RUN>: LoRA SFT (A1's recipe) in chunks; checkpoint every SAVE_EVERY steps
    assert base_unseen_done
    TRAIN_STAGE = f"a2_train_{A2_RUN}"
    TRAIN_OUT = WORK / "artifacts" / "train" / A2_RUN
    if not stage_done(TRAIN_STAGE):
        kill_stale()                       # the GPU must be free of vLLM
        _log = f"logs/fin_{TRAIN_STAGE}.log"
        _ev = f"--eval_seqs {EVALSEQS} --eval_every 20 " if EVAL_TRACES else ""
        _cmd = (f"{TPY} training/train.py --model {BASE} --seqs {SFT} {_ev}"
                f"--mode lora --lora_rank {LORA_RANK} --lr {LR} --loss sft --epochs 1 --max_len {MAX_LEN} "
                f"--max_steps {MAX_STEPS} "
                f"--close_window {CLOSE_WINDOW} --close_weight {CLOSE_WEIGHT} --tokens_per_step {TOKENS_PER_STEP} "
                f"--save_every {SAVE_EVERY} --out_dir {TRAIN_OUT} --run {A2_RUN} --hub_repo {TRAIN_REPO} "
                f"--resume --stop_after {CHUNK_STEPS}")
        _last, _mins = -1, 0.0
        while not (TRAIN_OUT / "final" / "trainable.safetensors").exists():
            if HF.file_exists(TRAIN_REPO, f"{A2_RUN}/final/trainable.safetensors"):   # finished before a wipe
                break
            _r = run_logged(_cmd, _log, env=TENV)
            _mins += _r["minutes"]
            tail(_log, 6)
            assert _r["rc"] == 0, f"train.py failed; read {_log} (rerun resumes from the HF checkpoint)"
            _st = json.loads((TRAIN_OUT / "ckpt" / "state.json").read_text())["step"]
            assert _st > _last, f"no progress (step {_st}); read {_log}"
            _last = _st
            if not HF.file_exists(TRAIN_REPO, f"{A2_RUN}/snap_step{_st}/trainable.safetensors"):
                _snap = TRAIN_OUT / f"snap_step{_st}"
                _snap.mkdir(exist_ok=True)
                for _f in ("trainable.safetensors", "state.json"):
                    shutil.copy(TRAIN_OUT / "ckpt" / _f, _snap / _f)
                HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(_snap), path_in_repo=f"{A2_RUN}/snap_step{_st}",
                                 commit_message=f"A2 snapshot step {_st}")
            if (TRAIN_OUT / "log.jsonl").exists():
                HF.upload_file(path_or_fileobj=str(TRAIN_OUT / "log.jsonl"), repo_id=TRAIN_REPO,
                               path_in_repo=f"{A2_RUN}/logs/log_to_step{_st}.jsonl", commit_message="A2 train log")
            print(f"[a2_train] at step {_st}; {_mins:.0f} min this session")
        _hist = [json.loads(l) for l in (TRAIN_OUT / "log.jsonl").read_text().splitlines() if l.strip()] \
            if (TRAIN_OUT / "log.jsonl").exists() else []
        _evce = [(h["step"], h["eval_ce"]) for h in _hist if "eval_ce" in h]
        _tok = [h["tok_s"] for h in _hist if "tok_s" in h]
        print("eval CE (base's solutions of UNSEEN problems):", _evce)
        _tlog = f"results/fin_{TRAIN_STAGE}_log.jsonl"
        if (TRAIN_OUT / "log.jsonl").exists():
            shutil.copy(TRAIN_OUT / "log.jsonl", _tlog)
        stage_push(TRAIN_STAGE, [_tlog, _log],
                   {"run": f"{TRAIN_REPO}/{A2_RUN}", "minutes_last_session": round(_mins, 1), "eval_ce": _evce,
                    "steps": _hist[-1]["step"] if _hist else None,
                    "median_tok_s": sorted(_tok)[len(_tok) // 2] if _tok else None})
    else:
        print(f"{TRAIN_STAGE}: done on HF, skipped")
    train_done = True
    return (train_done,)


@app.cell
def _(
    A1_RUN,
    A2_RUN,
    BASE,
    Path,
    TENV,
    TPY,
    TRAIN_REPO,
    WORK,
    run_logged,
    shutil,
    snapshot_download,
    tail,
    train_done,
):
    # merged bf16 models of A1 and A2 (rebuilt from their HF adapters after a wipe)
    assert train_done
    RUNS = {"a1": A1_RUN, "a2": A2_RUN}


    def adapter_dir(which):
        """The `final` adapter of RUNS[which]: local, else downloaded from TRAIN_REPO/<run>/final/."""
        run = RUNS[which]
        local = WORK / "artifacts" / "train" / run / "final"
        if (local / "trainable.safetensors").exists():
            return local
        dl = WORK / "artifacts" / "train" / "_dl"
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{run}/final/*"], local_dir=str(dl))
        got = dl / run / "final"
        assert (got / "trainable.safetensors").exists(), f"adapter {run}/final not on HF"
        return got


    def ensure_merged(which):
        merged = WORK / "artifacts" / f"merged_{RUNS[which]}"
        if (merged / "config.json").exists():
            return merged
        shutil.rmtree(merged, ignore_errors=True)
        log = f"logs/fin_a2_merge_{which}.log"
        r = run_logged(f"{TPY} training/merge.py --base {BASE} --trained {adapter_dir(which)} "
                       f"--out {merged} --manifest results/fin_a2_merge_{RUNS[which]}.json", log, env=TENV)
        tail(log, 12)
        assert r["rc"] == 0, f"merge failed; read {log}"
        return merged


    def trained_keys(which):
        """Checkpoint keys the adapter changes (`<module>.weight`)."""
        from safetensors import safe_open

        with safe_open(str(Path(adapter_dir(which)) / "trainable.safetensors"), "pt") as h:
            return sorted({k.rsplit(".", 1)[0] + ".weight" for k in h.keys()})

    return ensure_merged, trained_keys


@app.cell
def _(
    A1_KEY,
    A1_M3_REBUILD,
    A2_RUN,
    CALIB_SPEC,
    DATA_TAG,
    HF,
    Path,
    SUB,
    TENV,
    TRAIN_REPO,
    UV_ENV,
    WORK,
    ensure_merged,
    json,
    kill_stale,
    run_logged,
    sh,
    shutil,
    snapshot_download,
    tail,
):
    # the candidate 20% builds. Every name carries the model, the calibration and b.
    def variant(name, which, b, calib, art=None):
        tag = A2_RUN if which == "a2" else ("a1final" if calib == "new" else "a1old")
        key = f"{name}_{tag}" + (f"_cal{DATA_TAG}" if calib == "new" else "")
        return {"name": name, "which": which, "b": b, "calib": calib, "key": key,
                "art": art or f"a2_artifacts/sub20_{key}"}


    VARIANTS = [variant("a2_b30", "a2", -3.0, "new"), variant("a2_b15", "a2", -1.5, "new"),
                # the EXISTING A1 submission build (b = -3, old calibration), re-evaluated on fresh samples
                variant("a1old_b30", "a1", -3.0, "old", art=f"a1_artifacts/sub20_{A1_KEY}"),
                variant("a1_b15", "a1", -1.5, "new")]
    if A1_M3_REBUILD:
        VARIANTS.append(variant("a1_b30", "a1", -3.0, "new"))


    def vpaths(v):
        root = WORK / "artifacts" / f"sub20_{v['key']}"
        return {"root": root, "ck": root / "compressed", "restored": root / "restored",
                "clog": f"logs/fin_a2_{v['key']}_compress.log", "dlog": f"logs/fin_a2_{v['key']}_decompress.log"}


    def submission_python():
        """The submission's own venv: a bare `uv sync`, as eval.sh runs it (drop the uv.lock it writes)."""
        spy = SUB / ".venv" / "bin" / "python"
        if not spy.exists():
            had_lock = (SUB / "uv.lock").exists()
            sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True, quiet=True)
            if not had_lock and (SUB / "uv.lock").exists():
                (SUB / "uv.lock").unlink()
        return str(spy)


    def override_configs(v):
        """--technique_config / --head_penalty for this variant: the shipped defaults with the
        calibration replaced (pinned A2 SFT traces) and every penalty token at b."""
        tech = json.loads((SUB / "compression/techniques/gptqv2/default_config.json").read_text())
        tech["recipe"] = str((SUB / "compression/techniques/gptqv2" / tech["recipe"]).resolve())
        tech["calibration"] = CALIB_SPEC
        hp = json.loads((SUB / "compression/head_penalty.json").read_text())
        hp["tokens"] = {t: v["b"] for t in hp["tokens"]}
        hp["calibration"] = CALIB_SPEC
        hp["note"] = f"A2 variant {v['key']}: b {v['b']}, calibration {CALIB_SPEC}"
        tp, hpp = Path(f"results/a2_cfg_{v['key']}_tech.json"), Path(f"results/a2_cfg_{v['key']}_hp.json")
        tp.write_text(json.dumps(tech, indent=1))
        hpp.write_text(json.dumps(hp, indent=1))
        return tp, hpp


    def get_artifact(v):
        """Compressed checkpoint: local, else HF, else compress.py on the merged model with this
        variant's overrides (uploaded at once). Returns compress minutes (None if reused)."""
        p = vpaths(v)
        if (p["ck"] / "compression_config.json").exists():
            return None
        if HF.file_exists(TRAIN_REPO, f"{v['art']}/compression_config.json"):
            dl = WORK / "artifacts" / "_dl_art"
            snapshot_download(TRAIN_REPO, allow_patterns=[f"{v['art']}/*"], local_dir=str(dl))
            shutil.rmtree(p["ck"], ignore_errors=True)
            p["ck"].parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dl / v["art"]), str(p["ck"]))
            shutil.rmtree(dl, ignore_errors=True)
            print(f"{v['name']}: compressed artifact reused from HF ({v['art']})")
            return None
        assert v["calib"] == "new", f"{v['art']} should exist on HF - report this"
        merged = ensure_merged(v["which"])
        kill_stale()
        tp, hpp = override_configs(v)
        shutil.rmtree(p["ck"], ignore_errors=True)
        p["ck"].parent.mkdir(parents=True, exist_ok=True)
        r = run_logged(f"{submission_python()} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path {merged} --output_path {p['ck']} "
                       f"--technique_config {(WORK / tp).resolve()} --head_penalty {(WORK / hpp).resolve()}",
                       p["clog"], cwd=SUB, env=TENV)
        if r["rc"] != 0:
            tail(p["clog"], 60)
        assert r["rc"] == 0, f"compress failed; read {p['clog']}"
        HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(p["ck"]), path_in_repo=v["art"],
                         commit_message=f"A2 20% build {v['key']}")
        return r["minutes"]


    def ensure_restored(v):
        """decompress.py exactly as the graders run it (offline). Returns minutes (None if present)."""
        p = vpaths(v)
        if (p["restored"] / "config.json").exists():
            return None
        get_artifact(v)
        shutil.rmtree(p["restored"], ignore_errors=True)
        r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {submission_python()} "
                       f"decompress.py --model_name Qwen-3.5-4B --checkpoint_path {p['ck']} "
                       f"--output_path {p['restored']}", p["dlog"], cwd=SUB)
        tail(p["dlog"], 12)
        assert r["rc"] == 0, f"decompress failed; read {p['dlog']}"
        cfg = json.loads((p["restored"] / "config.json").read_text())
        assert cfg.get("tie_word_embeddings") is False, "restored head is TIED: the penalty is not in it"
        assert "verified untied head" in open(p["dlog"]).read(), "restorer did not verify the penalised head"
        return r["minutes"]

    return VARIANTS, ensure_restored, get_artifact, vpaths


@app.cell
def _(Path, json, sh, sys):
    # evaluation helpers: per-model subsets (problems AND sample indices), analyze_runs, rates
    def subset_copy(src, qids, samples, tag):
        """`src` restricted to problems `qids` and sample indices `samples` (None = all)."""
        dst = Path("results") / f"{Path(src).name[:-5]}__{tag}.json"
        d = json.loads(Path(src).read_text())
        d["records"] = [r for r in d["records"] if r["qid"] in qids
                        and (samples is None or int(r["sample"]) in samples)]
        dst.write_text(json.dumps(d, ensure_ascii=False))
        return dst


    def analyze(models, ref, out, sizes=""):
        """analyze_runs on already-restricted files; returns its JSON."""
        args = " ".join(f"--model {k}={v}" for k, v in models.items())
        sh(f"{sys.executable} evaluation/analyze_runs.py {args} {sizes} --ref {ref} --out {out}")
        return json.loads(Path(out + ".json").read_text())


    def rates(path, qids=None, samples=None):
        recs = [r for r in json.loads(Path(path).read_text())["records"]
                if not r.get("skipped") and (qids is None or r["qid"] in qids)
                and (samples is None or int(r["sample"]) in samples)]
        n = len(recs) or 1
        return {"n": len(recs), "acc": round(sum(bool(r["correct"]) for r in recs) / n, 4),
                "trunc": round(sum(bool(r["truncated"]) for r in recs) / n, 4),
                "mean_tok": round(sum(int(r["completion_tokens"]) for r in recs) / n)}

    return analyze, rates, subset_copy


@app.cell
def _(
    BASE,
    CALIB_SPEC,
    EVAL_FIRST,
    EVAL_SAMPLES,
    HMMT_POOL,
    PEN_TOKENS,
    SEQS,
    TENV,
    TPY,
    UNSEEN,
    VARIANTS,
    ensure_merged,
    ensure_restored,
    gen_traces,
    get_artifact,
    json,
    kill_stale,
    rates,
    run_logged,
    sh,
    shutil,
    stage_done,
    stage_fetch,
    stage_push,
    sys,
    tail,
    trained_keys,
    vpaths,
):
    # stages a2_v_<key>: build (or reuse) -> checks -> hmmt_eval x EVAL_SAMPLES fresh samples
    VOUT = {}
    for _v in VARIANTS:
        _stage = f"a2_v_{_v['key']}"
        _out = f"results/fint_{_stage}.json"
        VOUT[_v["name"]] = _out
        if stage_done(_stage):
            print(f"{_stage}: done on HF, skipped")
            stage_fetch(_stage, f"fint_{_stage}.json", _out)
            continue
        _p = vpaths(_v)
        _cmin = get_artifact(_v)
        _meta = json.loads((_p["ck"] / "compression_config.json").read_text())
        _hp = _meta.get("head_penalty") or {}
        _calib_used = (_meta["technique"]["config"].get("calibration"), _hp.get("config", {}).get("calibration"))
        print(f"{_v['name']}: size {_meta['size']['size_frac']:.5f} | bias {_hp.get('bias')} | calibration {_calib_used}")
        assert _meta["size"]["size_frac"] < 0.20, "over 20%"
        assert _hp.get("bias") and all(abs(b - _v["b"]) < 1e-9 for b in _hp["bias"]), \
            f"artifact penalty {_hp.get('bias')} is not b = {_v['b']} - stale artifact?"
        # ... and the calibration it was meant to use, in the quantiser AND the penalty fit
        _want = CALIB_SPEC.rsplit("/", 1)[-1] if _v["calib"] == "new" else "w07_calib_t12_dev.jsonl"
        assert all(c and str(c).endswith(_want) for c in _calib_used), \
            f"artifact calibration {_calib_used} is not {_want} - stale artifact?"
        _tk = trained_keys(_v["which"])
        _miss = [k for k in _tk if k not in _meta["entries"]]
        assert not _miss, f"trained tensors missing from the artifact, e.g. {_miss[:3]}"
        _dmin = ensure_restored(_v)
        # the artifact must come FROM this model's trained weights (coef ~ 1; ~ 0 if built from base)
        _down = [k for k in _tk if k.endswith("mlp.down_proj.weight")]
        _pk = ",".join(_down[i] for i in sorted({0, len(_down) // 2, len(_down) - 1}))
        _pfile = f"results/fin_{_stage}_projection.json"
        _rpj = run_logged(f"{TPY} tools/trained_projection.py --base {BASE} --merged {ensure_merged(_v['which'])} "
                          f"--restored {_p['restored']} --keys {_pk} --out {_pfile}", _p["dlog"], env=TENV)
        tail(_p["dlog"], 8)
        assert _rpj["rc"] == 0, f"the restored weights do NOT carry {_v['which']}'s training delta ({_pfile}) - stop"
        _dfile = f"results/fin_{_stage}_direction"
        _r = run_logged(f"{TPY} tools/head_bias.py direction --model {_p['restored']} --seqs {SEQS} "
                        f"--tokens {PEN_TOKENS} --u {_p['ck']} --out {_dfile}", _p["dlog"], env=TENV)
        assert _r["rc"] == 0, f"h.u check failed; read {_p['dlog']}"
        _a = json.loads(open(_dfile + ".json").read())["all_positions"]
        print("h.u of the stored u on the proxy traces:", json.dumps(_a))
        assert abs(_a["mean"] - 1) < 0.1 and _a["std"] < 0.1, "stored u is NOT ~1 on the proxy traces - stop"
        _log = f"logs/fin_{_stage}.log"
        _g = gen_traces(_p["restored"], HMMT_POOL, _out, _log, f"logs/fin_a2_vllm_{_v['name']}.log",
                        samples=EVAL_SAMPLES, first_sample=EVAL_FIRST, label=_v["name"])
        kill_stale()
        sh(f"{sys.executable} tools/hmmt_report.py --traces {_out} --out results/fin_{_stage} "
           f"--title '{_v['name']} ({_v['key']}), samples {EVAL_FIRST}-{EVAL_FIRST + EVAL_SAMPLES - 1}'")
        shutil.copy(_p["ck"] / "compression_config.json", f"results/fin_{_stage}_meta.json")
        stage_push(_stage, [_out, _log, _pfile, _dfile + ".json", f"results/fin_{_stage}.json",
                            f"results/fin_{_stage}.md", f"results/fin_{_stage}_meta.json", _p["clog"], _p["dlog"]],
                   {**_g, "variant": {k: _v[k] for k in ("name", "which", "b", "calib", "key", "art")},
                    "compress_min": _cmin, "decompress_min": _dmin, "size": _meta["size"],
                    "bias": _hp.get("bias"), "calibration": _calib_used, "h_dot_u_proxy": _a,
                    "projection": json.loads(open(_pfile).read())["keys"],
                    "all153": rates(_out), "unseen": rates(_out, UNSEEN)})
        shutil.rmtree(_p["root"], ignore_errors=True)       # disk: the artifact is on HF
    variants_done = True
    return VOUT, variants_done


@app.cell
def _(
    A1_HMMT,
    A1_M3_REBUILD,
    A2_HMMT,
    BASE_FIRST,
    BASE_UNSEEN_OUT,
    DATA_TAG,
    EVAL_FIRST,
    EVAL_SAMPLES,
    MID50,
    SLICE,
    TRACE_FILES,
    UNSEEN,
    UNSEEN_TOL,
    VARIANTS,
    VOUT,
    analyze,
    json,
    rates,
    stage_push,
    subset_copy,
    variants_done,
):
    # DECLARATION - send back what this prints
    assert variants_done
    _fresh = set(range(EVAL_FIRST, EVAL_FIRST + EVAL_SAMPLES))
    _bfresh = set(range(BASE_FIRST, BASE_FIRST + EVAL_SAMPLES))
    _names = [v["name"] for v in VARIANTS]
    _a1c = [n for n in _names if n.startswith("a1")]
    _a2c = [n for n in _names if n.startswith("a2")]
    _out = f"results/fin_a2_decl_{DATA_TAG}"
    _md = [f"# A2 declaration ({DATA_TAG})", "",
           f"Candidates: samples {sorted(_fresh)} (fresh: never used to choose training traces). "
           f"Base: samples 0-7 on all 153; fresh samples {sorted(_bfresh)} on the unseen problems."]

    # 1. all 153 problems: b per model (both b values share a model's training, so this is fair)
    _j_all = analyze({"base": TRACE_FILES["base_hmmt"][0], **{n: VOUT[n] for n in _names}}, "base",
                     f"{_out}_all153")
    _acc = {n: _j_all["metrics"][n]["accuracy"] for n in _names}
    _best1, _best2 = max(_a1c, key=_acc.get), max(_a2c, key=_acc.get)
    _md += ["", "## All 153 problems (A2's numbers include memorisation of its ~90 HMMT traces)", "",
            open(f"{_out}_all153.md").read()]
    # how close each b choice is: the two builds of one model, paired (2 samples each: often noise)
    for _grp in (_a1c, _a2c):
        _lo = min(_grp, key=_acc.get)
        analyze({n: VOUT[n] for n in _grp}, _lo, f"{_out}_bchoice_{_lo}")
        _md += ["", f"### b choice: paired against {_lo}", "", open(f"{_out}_bchoice_{_lo}.md").read()]

    # 2. the UNSEEN problems (no trace in A1's or A2's training), fresh samples only
    _un = {"base": subset_copy(BASE_UNSEEN_OUT, UNSEEN, _bfresh, "unseen"),
           **{n: subset_copy(VOUT[n], UNSEEN, _fresh, "unseen") for n in _names}}
    _j_ub = analyze(_un, "base", f"{_out}_unseen_vs_base")
    _j_ua = analyze(_un, _best1, f"{_out}_unseen_vs_{_best1}")
    _md += ["", f"## UNSEEN problems ({len(UNSEEN)}): vs base", "", open(f"{_out}_unseen_vs_base.md").read(),
            "", f"## UNSEEN problems: vs {_best1} (the better A1)", "", open(f"{_out}_unseen_vs_{_best1}.md").read()]
    _solved = {q for n in _un for q in {r["qid"] for r in json.loads(open(_un[n]).read())["records"]
                                         if r["correct"]}}
    _md += ["", f"Power: {len(_solved)} of the {len(UNSEEN)} unseen problems were solved at least once by any "
            "model here; a difference smaller than its CI is NOT evidence either way."]

    # 3. by training status (candidates' fresh samples)
    _groups = {"trained by A1 and A2": A1_HMMT, "trained by A2 only": A2_HMMT - A1_HMMT, "unseen": UNSEEN}
    if SLICE:
        _groups["unseen: held-out slice"] = SLICE & UNSEEN
        _groups["unseen: never solved"] = UNSEEN - SLICE
    _md += ["", "## Accuracy by training status (candidates, fresh samples)", "",
            "| group | n | " + " | ".join(_names) + " |", "|---|---|" + "---|" * len(_names)]
    for _g, _q in _groups.items():
        _md.append(f"| {_g} | {len(_q)} | " + " | ".join(f"{rates(VOUT[n], _q, _fresh)['acc']:.3f}"
                                                        for n in _names) + " |")
    _md += ["", f"Midterm-50 (TRAINED ON; graders' metric) accuracy %, samples {sorted(_fresh)}: " + "; ".join(
        f"{n} " + "% / ".join(f"{100 * rates(VOUT[n], MID50, {s})['acc']:.0f}" for s in sorted(_fresh)) + "%"
        for n in _names)]

    # 4. the decision (fixed before the run, 2026-11-18)
    _p21 = _j_ua["paired"][_best2]
    assert _p21.get("common_problems"), (
        f"no common problems between {_best1} and {_best2} on the unseen set - report this "
        f"(paired: {_p21})")
    for _n in _names:
        assert _j_ub["paired"].get(_n, {}).get("common_problems"), f"{_n} shares no unseen problem with base"
    _ok_all = _acc[_best2] >= _acc[_best1]
    _ok_un = _p21["delta_accuracy"] >= -UNSEEN_TOL
    _pick = _best2 if (_ok_all and _ok_un) else _best1
    _flags = []
    if _p21["delta_accuracy"] < 0:
        _flags.append(f"A2 ({_best2}) is BELOW A1 ({_best1}) on the unseen problems: {_p21['delta_accuracy']:+.3f} "
                      f"[{_p21['delta_ci95'][0]:+.3f}, {_p21['delta_ci95'][1]:+.3f}], p {_p21['p_sign_flip']:.3f}"
                      + (" - SIGNIFICANT" if _p21["delta_ci95"][1] < 0 else " (within noise)"))
    for _n in (_best1, _best2):
        _c = _j_ub["paired"][_n]
        if _c["delta_accuracy"] < 0:
            _flags.append(f"{_n} is BELOW base on the unseen problems: {_c['delta_accuracy']:+.3f} "
                          f"[{_c['delta_ci95'][0]:+.3f}, {_c['delta_ci95'][1]:+.3f}]")
    if not A1_M3_REBUILD:
        _flags.append("A1's two builds differ in calibration as well as b (a1old_b30 = old calibration)")
    _dec = {"best_a1": _best1, "best_a2": _best2, "acc_all153": _acc,
            "a2_vs_a1_unseen": {k: _p21[k] for k in ("delta_accuracy", "delta_ci95", "p_sign_flip", "common_problems")},
            "vs_base_unseen": {n: {k: _j_ub["paired"][n][k] for k in ("delta_accuracy", "delta_ci95", "p_sign_flip")}
                               for n in _names},
            "vs_base_all153": {n: {k: _j_all["paired"][n][k] for k in ("delta_accuracy", "delta_ci95", "p_sign_flip")}
                               for n in _names},
            "rule": f"A2 if its all-153 accuracy >= A1's AND A2 - A1 on the unseen set >= -{UNSEEN_TOL}",
            "a2_not_worse_all153": _ok_all, "a2_within_tol_unseen": _ok_un, "PICK": _pick, "flags": _flags,
            "artifact": next(v["art"] for v in VARIANTS if v["name"] == _pick)}
    _md += ["", "## Decision", "", f"* rule: {_dec['rule']}",
            f"* best A1 {_best1} ({_acc[_best1]:.3f}), best A2 {_best2} ({_acc[_best2]:.3f}) on all 153",
            f"* A2 - A1 on unseen: {_p21['delta_accuracy']:+.3f} [{_p21['delta_ci95'][0]:+.3f}, "
            f"{_p21['delta_ci95'][1]:+.3f}]", f"* **PICK: {_pick}** -> {_dec['artifact']}"]
    _md += [f"* FLAG: {f}" for f in _flags]
    open(f"{_out}.md", "w").write("\n".join(_md) + "\n")
    open(f"{_out}.json", "w").write(json.dumps(_dec, indent=1) + "\n")
    print("\n".join(_md))
    stage_push(f"a2_decl_{DATA_TAG}", [f"{_out}.md", f"{_out}.json", f"{_out}_all153.json",
                                       f"{_out}_unseen_vs_base.json", f"{_out}_unseen_vs_{_best1}.json"], _dec)
    return


if __name__ == "__main__":
    app.run()
