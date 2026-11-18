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
    # Final phase, M-A1: concise self-distillation, then the 20% build

    **Why:** C1 (rot_ecsq + penalty, 19.18%) is only level with base (+1.3 pts, p 0.47; midterm-50
    42.5 vs 43.0). Base + penalty is 7 pts higher, and the loss is still mostly NOT FINISHING
    (truncation 0.45 vs 0.37). M-A1 teaches the bf16 model to finish sooner on its OWN shortest
    correct solutions (the leader's method: 0.526 -> 0.624), then compresses it with the shipped
    Compression_20 defaults (rot_ecsq + hesitation penalty, u refitted on the trained model).

    | stage | what | time (est.) |
    |---|---|---|
    | `a1_genH24k_0of8`, `_1of8` | **DONE** (first pass): base model (graders' vLLM + request) on `data/pools/final/a1_gen_H.jsonl` (3,121 HMMT-LEVEL problems: AIME 6-15, omni_math difficulty >= 5, CMIMC, SMT, BRUMO, AIME 2024; no hmmt_eval / midterm-50 problem), shards 0-1 of 8, samples 1-2, capped at 24,576 tokens | 2 x 2.7 h |
    | `a1_genH24k_rest_<i>of3` | 1 sample (seed 43) on the 1,731 problems with NO usable trace yet (`a1_gen_H_rest.jsonl`; vLLM sustains only ~1.65K tok/s at these lengths, and new samples on already-covered problems shortened the chosen trace by just 3%) | 3 x ~1.9 h |
    | `a1_data_<tag>` | shortest correct finished trace per problem, <= 24,000 tokens (`training/build_sft.py`), HMMT-level problems + **midterm-50** (base's 8 seeds); the other 103 hmmt_eval problems are never trained on | ~10 min |
    | `a1_train_<RUN>` | LoRA r32 SFT, `MAX_STEPS` = 160 x 131K tokens (~21M, ~1,500 traces), sequences up to 25K, `</think>` window up-weighted (M-A5); checkpoint to HF every 4 steps, snapshot every `CHUNK_STEPS` | ~8-17 h |
    | `a1_bf16_<RUN>_<adapter>` | merge, serve, hmmt_eval x 2 vs base / base+pen. **Gate (on the 103 clean problems):** truncation down >= 2 pts, accuracy not below base by > 3 pts | ~1.3 h |
    | `a1_build_<RUN>_<adapter>` | Compression_20 `compress.py` defaults on the merged model (artifact to HF at once), offline decompress, untied-head check, **gates:** h.u ~ 1; every trained tensor is an artifact entry AND the restored weights carry the training delta (`tools/trained_projection.py`) | ~45 min |
    | `a1_hmmt_<RUN>_<adapter>` | hmmt_eval x 4 vs sub20 (C1, 4 seeds), base, base+pen, W08 S02+pen, the bf16 model; every table on the 103 CLEAN problems and on all 153; midterm-50 score (trained on) | ~2.7 h |

    `RUN` is derived from the data and training knobs (e.g. `a1H24k_c24k_m50_r32_lr0.0002_cw256x2_s160`),
    so changing a knob starts a NEW data/training/eval chain and never reuses an old adapter or
    artifact. The generation stages depend only on the pool, cap and samples.

    **Restarts.** Rerun the whole notebook after ANY stop (crash, timeout, wiped disk); nothing is
    redone that finished:
    * a finished stage has `final_a1/<stage>/DONE.json` on HF and is skipped (`FORCE` re-runs the
      stage's code, but a generation/eval stage resumes from its HF progress file and training from
      its HF adapter: to really start over, change a knob so the stage gets a new name);
    * generation (training traces AND evaluations) mirrors its progress file to HF every 10 min and
      restores it first, so only in-flight requests are lost; a dead vLLM server is restarted (3 tries);
    * training resumes from the HF checkpoint (<= 4 steps, ~25 min, lost); snapshots stay on HF;
    * the merged model is rebuilt from the adapter on HF; the compressed artifact is reused from HF.

    **Knobs:** `MAX_STEPS` (training length; 0 = the whole set, ~1 epoch); `INCLUDE_MID50`;
    `ADAPTER` = `"final"` or a snapshot `"snap_step<N>"` listed by the summary (evaluates that one
    under its own stage names). **Midterm-50 is trained on**, so its score in the report is not a
    measure of unseen problems: judge on the CLEAN tables.
    **Before running:** a cell `HF_TOKEN = "..."` (write).
    **Send back** what the summary cell prints.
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
    GEN_POOL = "data/pools/final/a1_gen_H.jsonl"   # 3,121 HMMT-level problems (tools/build_a1_pools.py)
    GEN_CAP = 24576
    # First pass (FINISHED 2026-11-17: shards 0-1 of 8, samples 1-2, 2.6-2.7 h each at ~1.65K tok/s).
    # Never regenerated; its 6 remaining shards are replaced by the REST pass below.
    FIRST_PASS = ["a1_genH24k_0of8", "a1_genH24k_1of8"]
    # REST pass: 1 sample (seed 43) on the 1,731 problems with no usable trace yet
    # (data/pools/final/a1_gen_H_rest.jsonl): ~5.8 h for ~350 more usable problems.
    GEN_REST = True                   # False: no more generation; train on what exists (~990 problems)
    REST_POOL = "data/pools/final/a1_gen_H_rest.jsonl"
    REST_SAMPLES, REST_FIRST, REST_SHARDS = 1, 1, 3
    GEN_SEQS = 192                    # vLLM max-num-seqs and client concurrency for generation
    MAX_COMPLETION, MAX_LEN = 24000, 25000   # selection cap / training length; E8: finish by ~16-24K
    INCLUDE_MID50 = True              # train on midterm-50 (allowed, 2026-11-17); clean eval = the other 103
    LORA_RANK, LR, CLOSE_WINDOW, CLOSE_WEIGHT = 32, 2e-4, 256, 2.0
    TOKENS_PER_STEP, SAVE_EVERY, CHUNK_STEPS = 131072, 4, 25
    MAX_STEPS = 160                   # ~21M tokens (~1,500 traces); 0 = the whole set, 1 epoch
    ADAPTER = "final"                 # or "snap_step<N>" (a snapshot on HF; the summary lists them)
    # Everything is keyed on the settings that produced it, so changing a knob starts NEW stages /
    # adapter / artifact instead of reusing old ones.
    GEN_TAG = f"H{GEN_CAP // 1024}k" + ("r1" if GEN_REST else "")
    DATA_TAG = f"{GEN_TAG}_c{MAX_COMPLETION // 1000}k" + ("_m50" if INCLUDE_MID50 else "")
    RUN = f"a1{DATA_TAG}_r{LORA_RANK}_lr{LR:g}_cw{CLOSE_WINDOW}x{CLOSE_WEIGHT:g}_s{MAX_STEPS}"
    KEY = f"{RUN}_{ADAPTER}"
    EXCLUDE_SFT = "data/pools/final/a1_sft_exclude.jsonl"   # hmmt_eval minus midterm-50
    CLEAN_POOL = EXCLUDE_SFT if INCLUDE_MID50 else "data/pools/final/hmmt_eval.jsonl"
    BF16_SAMPLES, FINAL_SAMPLES = 2, 4
    GATE_OVERRIDE = False             # True: build even if the bf16 gate failed
    PEN_TOKENS = "13784,13428,3655,50821,32645,20734"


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
        ADAPTER,
        BF16_SAMPLES,
        CHUNK_STEPS,
        CLEAN_POOL,
        CLOSE_WEIGHT,
        CLOSE_WINDOW,
        DATA_TAG,
        EXCLUDE_SFT,
        FINAL_SAMPLES,
        FIRST_PASS,
        FORCE,
        GATE_OVERRIDE,
        GEN_CAP,
        GEN_POOL,
        GEN_REST,
        GEN_SEQS,
        INCLUDE_MID50,
        KEY,
        LORA_RANK,
        LR,
        MAX_COMPLETION,
        MAX_LEN,
        MAX_STEPS,
        PEN_TOKENS,
        Path,
        REST_FIRST,
        REST_POOL,
        REST_SAMPLES,
        REST_SHARDS,
        RUN,
        SAVE_EVERY,
        TOKENS_PER_STEP,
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
    for _f in (WORK / "tools/partial_sync.py", WORK / "tools/build_a1_pools.py",
               WORK / "data/pools/final/a1_gen_H.jsonl", WORK / "data/pools/final/a1_sft_exclude.jsonl",
               WORK / "tools/trained_projection.py", WORK / "tests/test_a1_support.py",
               WORK / "data/pools/final/a1_gen_H_rest.jsonl",
               SUB / "compression/head_penalty.json"):
        assert _f.exists(), f"{_f} missing - push the A1 commit first"
    assert "--first_sample" in (WORK / "tools/generate_traces.py").read_text(), \
        "generate_traces.py has no --first_sample - push the A1 commit first"
    sys.path.insert(0, str(WORK / "tools"))
    import partial_sync

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    TRAIN_REPO = "advay333/23B1225-cs6013-train"
    STAGE_DIR = "final_a1"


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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final A1 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_info(name):
        return json.loads(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json",
                                               repo_type="dataset")).read_text())


    def stage_fetch(name, fname, dest=None):
        """A stage file from HF (to `dest` if given, skipped if already there)."""
        if dest is not None and Path(dest).exists():
            return Path(dest)
        p = Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{fname}", repo_type="dataset"))
        if dest is None:
            return p
        Path(dest).write_bytes(p.read_bytes())
        return Path(dest)


    def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
        """A file from HF to a local path (skipped if already there)."""
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
        return dest


    def hf_partial_upload(local):
        """Mirror a progress file to final_a1/_partial/ (tools/partial_sync.py)."""
        def up(snap):
            HF.upload_file(path_or_fileobj=str(snap), path_in_repo=f"{STAGE_DIR}/_partial/{Path(local).name}",
                           repo_id=TRACES_REPO, repo_type="dataset",
                           commit_message=f"A1 progress {Path(local).name}")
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
        SUB,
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
def _(
    Path,
    TRAIN_REPO,
    fetch,
    os,
    run_logged,
    sh,
    shutil,
    snapshot_download,
    sys,
    tail,
):
    # training venv (build_sft, train, merge, proxy, h.u) + base + proxy data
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
    # fla = the fast Gated DeltaNet kernels; without them training runs ~2x slower (E4).
    sh(f"{TPY} -c \"import fla; print('fla', fla.__version__)\" || echo 'fla NOT importable: training will be slow'")
    TENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    BASE = snapshot_download("Qwen/Qwen3.5-4B")
    CACHE = fetch("p1_artifacts/fin_p1_proxy_base.pt", "artifacts/fin_p1_proxy_base.pt", TRAIN_REPO, "model")
    SEQS = fetch("p1_artifacts/fin_p1_proxy_seqs.pt", "results/fin_p1_proxy_seqs.pt", TRAIN_REPO, "model")
    print("base", BASE, "| proxy cache", CACHE, "| proxy seqs", SEQS)


    def proxy(name, model_dir, out, log):
        r = run_logged(f"{TPY} evaluation/proxy_kl.py cand --cache {CACHE} --model {name}={model_dir} "
                       f"--out {out}", log, env=TENV)
        tail(log, 3)
        assert r["rc"] == 0, f"proxy failed; read {log}"
        return r

    return BASE, SEQS, TENV, TPY, UV_ENV, proxy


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
def _(
    BASE,
    FIRST_PASS,
    GEN_CAP,
    GEN_REST,
    GEN_SEQS,
    REST_FIRST,
    REST_POOL,
    REST_SAMPLES,
    REST_SHARDS,
    gen_traces,
    json,
    stage_done,
    stage_push,
):
    # generation stages: the finished first pass + the REST pass (1 sample, uncovered problems only)
    for _st in FIRST_PASS:
        assert stage_done(_st), f"{_st} should be DONE on HF (first pass) - report this"
    REST_STAGES = [f"a1_genH24k_rest_{i}of{REST_SHARDS}" for i in range(REST_SHARDS)] if GEN_REST else []
    GEN_STAGES = FIRST_PASS + REST_STAGES
    for _i, _st in enumerate(REST_STAGES):
        if stage_done(_st):
            print(f"{_st}: done on HF, skipped")
            continue
        _out = f"results/fint_{_st}.json"
        _log, _vlog = f"logs/fin_{_st}.log", "logs/fin_a1_vllm_base_gen.log"
        _r = gen_traces(BASE, REST_POOL, _out, _log, _vlog,
                        samples=REST_SAMPLES, first_sample=REST_FIRST, cap=GEN_CAP, label="base",
                        max_seqs=GEN_SEQS, extra=f"--shard {_i}/{REST_SHARDS}")
        _s = json.loads(open(_out).read())["summary"]
        print(_st, {k: _s[k] for k in ("n", "accuracy", "truncation_rate", "mean_completion_tokens")})
        stage_push(_st, [_out, _log], {**_r, "summary": {k: v for k, v in _s.items() if k != "sampling"}})
    gen_done = True
    return GEN_STAGES, gen_done


@app.cell
def _(
    BASE,
    DATA_TAG,
    EXCLUDE_SFT,
    GEN_POOL,
    GEN_STAGES,
    HF,
    INCLUDE_MID50,
    MAX_COMPLETION,
    MAX_STEPS,
    Path,
    TENV,
    TOKENS_PER_STEP,
    TPY,
    TRAIN_REPO,
    fetch,
    gen_done,
    json,
    kill_stale,
    run_logged,
    stage_done,
    stage_fetch,
    stage_push,
    tail,
):
    # stage a1_data_<tag>: shortest correct trace per HMMT-level problem (+ midterm-50) + eval set
    assert gen_done
    DATA_STAGE = f"a1_data_{DATA_TAG}"
    SFT = Path(f"results/fin_{DATA_STAGE}_sft.pt")
    EVALSEQS = Path(f"results/fin_{DATA_STAGE}_eval.pt")
    if not stage_done(DATA_STAGE):
        kill_stale()
        _w07 = [fetch(f"week07_run1/w07t_base_train_{s}.json", f"results/w07t_base_train_{s}.json")
                for s in ("t1_s0of2", "t1_s1of2", "t2_s0of4", "t2_s1of4")]
        _gen = [stage_fetch(st, f"fint_{st}.json", f"results/fint_{st}.json") for st in GEN_STAGES]
        _base = fetch("final_p02/fint_base_hmmt.json", "results/fint_base_hmmt.json")
        _log = f"logs/fin_{DATA_STAGE}.log"
        # Problem texts come ONLY from the HMMT-level pool and hmmt_eval, so the Week07 traces of
        # easy problems (AIME 1-5, AMC, olympiadbench) are dropped ("problem not in --pools").
        # Midterm-50: base's own 8 seeds on hmmt_eval; every OTHER hmmt_eval problem is excluded.
        if INCLUDE_MID50:
            _flags = f"--include_holdout --exclude_pool {EXCLUDE_SFT}"
        else:
            _flags = "--exclude_pool data/pools/final/hmmt_eval.jsonl data/pools/final/hmmt_mid50.jsonl"
        _r = run_logged(f"{TPY} training/build_sft.py --results {' '.join(map(str, _gen + _w07 + [_base]))} "
                        f"--pools {GEN_POOL} data/pools/final/hmmt_eval.jsonl --tokenizer {BASE} "
                        f"--policy shortest --per_problem 1 --max_completion {MAX_COMPLETION} {_flags} "
                        f"--out {SFT}", _log, env=TENV)
        tail(_log, 30)
        assert _r["rc"] == 0, f"build_sft failed; read {_log}"
        # Eval CE during training: base's solutions of the holdout problems never trained on.
        _r2 = run_logged(f"{TPY} training/build_sft.py --results {_base} --pools data/pools/final/hmmt_eval.jsonl "
                         f"--tokenizer {BASE} --holdout_only --exclude_pool data/pools/final/hmmt_mid50.jsonl "
                         f"--max_completion 32768 --out {EVALSEQS}", _log, env=TENV)
        assert _r2["rc"] == 0, f"eval set failed; read {_log}"
        _m = json.loads(SFT.with_suffix(".manifest.json").read_text())
        _tt = min(_m["total_tokens"], MAX_STEPS * TOKENS_PER_STEP) if MAX_STEPS else _m["total_tokens"]
        print(f"SFT set: {_m['traces']} traces, {_m['completion_tokens']:,} completion tokens, "
              f"median {_m['completion_len_median']}, by source {_m['by_source']}")
        print(f"training on ~{_tt / 1e6:.1f}M tokens (MAX_STEPS {MAX_STEPS}): ~{_tt / 340 / 3600:.1f} h at "
              f"340 tok/s (E4 at ~24K, no fla), ~{_tt / 700 / 3600:.1f} h at 700")
        assert _m["traces"] >= 600, "fewer than 600 usable traces - stop and report"
        for _f in (SFT, EVALSEQS):
            HF.upload_file(path_or_fileobj=str(_f), path_in_repo=f"a1_artifacts/{_f.name}", repo_id=TRAIN_REPO,
                           commit_message=f"A1 {_f.name}")
        stage_push(DATA_STAGE, [SFT.with_suffix(".manifest.json"), EVALSEQS.with_suffix(".manifest.json"), _log],
                   {"traces": _m["traces"], "completion_tokens": _m["completion_tokens"],
                    "total_tokens": _m["total_tokens"], "by_source": _m["by_source"]})
    else:
        print(f"{DATA_STAGE}: done on HF, skipped")
        fetch(f"a1_artifacts/{SFT.name}", SFT, TRAIN_REPO, "model")
        fetch(f"a1_artifacts/{EVALSEQS.name}", EVALSEQS, TRAIN_REPO, "model")
    data_done = True
    return DATA_STAGE, EVALSEQS, SFT, data_done


@app.cell
def _(
    BASE,
    CHUNK_STEPS,
    CLOSE_WEIGHT,
    CLOSE_WINDOW,
    EVALSEQS,
    HF,
    LORA_RANK,
    LR,
    MAX_LEN,
    MAX_STEPS,
    Path,
    RUN,
    SAVE_EVERY,
    SFT,
    TENV,
    TOKENS_PER_STEP,
    TPY,
    TRAIN_REPO,
    WORK,
    data_done,
    json,
    kill_stale,
    run_logged,
    shutil,
    snapshot_download,
    stage_done,
    stage_push,
    tail,
):
    # stage a1_train_<RUN>: LoRA SFT in chunks; checkpoint every SAVE_EVERY steps, snapshot every chunk
    assert data_done
    TRAIN_STAGE = f"a1_train_{RUN}"
    TRAIN_OUT = WORK / "artifacts" / "train" / RUN


    def hub_has(path):
        return HF.file_exists(TRAIN_REPO, path)


    def adapter_dir(name):
        """`final` or `snap_step<N>`: local, else downloaded from TRAIN_REPO/<RUN>/<name>/."""
        local = TRAIN_OUT / name
        if (local / "trainable.safetensors").exists():
            return local
        dl = WORK / "artifacts" / "train" / "_dl"
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{RUN}/{name}/*"], local_dir=str(dl))
        got = dl / RUN / name
        assert (got / "trainable.safetensors").exists(), f"adapter {RUN}/{name} not on HF"
        return got


    if not stage_done(TRAIN_STAGE):
        kill_stale()                       # the GPU must be free of vLLM
        _log = f"logs/fin_{TRAIN_STAGE}.log"
        _cmd = (f"{TPY} training/train.py --model {BASE} --seqs {SFT} --eval_seqs {EVALSEQS} --eval_every 20 "
                f"--mode lora --lora_rank {LORA_RANK} --lr {LR} --loss sft --epochs 1 --max_len {MAX_LEN} "
                f"--max_steps {MAX_STEPS} "
                f"--close_window {CLOSE_WINDOW} --close_weight {CLOSE_WEIGHT} --tokens_per_step {TOKENS_PER_STEP} "
                f"--save_every {SAVE_EVERY} --out_dir {TRAIN_OUT} --run {RUN} --hub_repo {TRAIN_REPO} "
                f"--resume --stop_after {CHUNK_STEPS}")
        _last, _mins = -1, 0.0
        while not (TRAIN_OUT / "final" / "trainable.safetensors").exists():
            if hub_has(f"{RUN}/final/trainable.safetensors"):    # finished before a wipe
                shutil.copytree(adapter_dir("final"), TRAIN_OUT / "final", dirs_exist_ok=True)
                break
            _r = run_logged(_cmd, _log, env=TENV)
            _mins += _r["minutes"]
            tail(_log, 6)
            assert _r["rc"] == 0, f"train.py failed; read {_log} (rerun resumes from the HF checkpoint)"
            _st = json.loads((TRAIN_OUT / "ckpt" / "state.json").read_text())["step"]
            assert _st > _last, f"no progress (step {_st}); read {_log}"
            _last = _st
            if not hub_has(f"{RUN}/snap_step{_st}/trainable.safetensors"):
                _snap = TRAIN_OUT / f"snap_step{_st}"
                _snap.mkdir(exist_ok=True)
                for _f in ("trainable.safetensors", "state.json"):
                    shutil.copy(TRAIN_OUT / "ckpt" / _f, _snap / _f)
                HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(_snap), path_in_repo=f"{RUN}/snap_step{_st}",
                                 commit_message=f"A1 snapshot step {_st}")
            if (TRAIN_OUT / "log.jsonl").exists():
                HF.upload_file(path_or_fileobj=str(TRAIN_OUT / "log.jsonl"), repo_id=TRAIN_REPO,
                               path_in_repo=f"{RUN}/logs/log_to_step{_st}.jsonl", commit_message="A1 train log")
            print(f"[a1_train] at step {_st}; {_mins:.0f} min this session")
        _logs = sorted(Path(TRAIN_OUT).glob("log.jsonl"))
        _hist = [json.loads(l) for f in _logs for l in f.read_text().splitlines() if l.strip()]
        _ev = [(h["step"], h["eval_ce"]) for h in _hist if "eval_ce" in h]
        print("eval CE (holdout traces):", _ev)
        _tlog = f"results/fin_{TRAIN_STAGE}_log.jsonl"
        if (TRAIN_OUT / "log.jsonl").exists():
            shutil.copy(TRAIN_OUT / "log.jsonl", _tlog)
        stage_push(TRAIN_STAGE, [_tlog, _log],
                   {"run": f"{TRAIN_REPO}/{RUN}", "minutes_last_session": round(_mins, 1),
                    "eval_ce": _ev, "steps": _hist[-1]["step"] if _hist else None})
    else:
        print(f"{TRAIN_STAGE}: done on HF, skipped")
    train_done = True
    return TRAIN_STAGE, adapter_dir, train_done


@app.cell
def _(
    ADAPTER,
    BASE,
    KEY,
    TENV,
    TPY,
    WORK,
    adapter_dir,
    run_logged,
    shutil,
    tail,
):
    # the merged bf16 model for ADAPTER (rebuilt from the HF adapter after a wipe)
    MERGED = WORK / "artifacts" / f"a1_merged_{KEY}"
    MERGE_MANIFEST = f"results/fin_a1_merge_{KEY}.json"


    def ensure_merged():
        if (MERGED / "config.json").exists():
            return MERGED
        shutil.rmtree(MERGED, ignore_errors=True)
        log = f"logs/fin_a1_merge_{KEY}.log"
        r = run_logged(f"{TPY} training/merge.py --base {BASE} --trained {adapter_dir(ADAPTER)} "
                       f"--out {MERGED} --manifest {MERGE_MANIFEST}", log, env=TENV)
        tail(log, 12)
        assert r["rc"] == 0, f"merge failed; read {log}"
        return MERGED


    def trained_keys():
        """Checkpoint keys the adapter changes (`<module>.weight`)."""
        from safetensors import safe_open

        with safe_open(str(adapter_dir(ADAPTER) / "trainable.safetensors"), "pt") as h:
            return sorted({k.rsplit(".", 1)[0] + ".weight" for k in h.keys()})

    return MERGE_MANIFEST, ensure_merged, trained_keys


@app.cell
def _(CLEAN_POOL, Path, json, sh, sys):
    # evaluation helpers. With INCLUDE_MID50 the midterm-50 problems are TRAINED ON, so every
    # comparison is reported twice: all 153 problems, and the 103 never trained on ("clean").
    CLEAN_QIDS = {json.loads(l)["qid"] for l in open(CLEAN_POOL, encoding="utf-8") if l.strip()}


    def rates(path, samples, qids=None):
        recs = [r for r in json.loads(open(path).read())["records"]
                if int(r["sample"]) in samples and not r.get("skipped") and (qids is None or r["qid"] in qids)]
        n = len(recs) or 1
        return {"n": len(recs), "acc": sum(bool(r["correct"]) for r in recs) / n,
                "trunc": sum(bool(r["truncated"]) for r in recs) / n,
                "mean_tok": sum(int(r["completion_tokens"]) for r in recs) / n}


    def clean_copy(src):
        """The trace file restricted to the clean problems (results/<name>_clean.json)."""
        dst = Path("results") / (Path(src).stem + "_clean.json")
        d = json.loads(Path(src).read_text())
        d["records"] = [r for r in d["records"] if r["qid"] in CLEAN_QIDS]
        dst.write_text(json.dumps(d, ensure_ascii=False))
        return dst


    def compare(models, ref, samples, out, sizes=""):
        """analyze_runs on all problems (<out>) and on the clean ones (<out>_clean). Returns the files."""
        full = " ".join(f"--model {k}={v}" for k, v in models.items())
        clean = " ".join(f"--model {k}={clean_copy(v)}" for k, v in models.items())
        files = []
        for args, o in ((full, out), (clean, f"{out}_clean")):
            sh(f"{sys.executable} evaluation/analyze_runs.py {args} {sizes} --ref {ref} --samples {samples} "
               f"--out {o}")
            files += [f"{o}.json", f"{o}.md"]
        return files

    return CLEAN_QIDS, compare, rates


@app.cell
def _(
    ADAPTER,
    BF16_SAMPLES,
    CLEAN_QIDS,
    KEY,
    MERGE_MANIFEST,
    compare,
    ensure_merged,
    fetch,
    gen_traces,
    json,
    kill_stale,
    rates,
    stage_done,
    stage_push,
    train_done,
):
    # stage a1_bf16_<RUN>_<adapter>: does the trained bf16 model finish more, without losing accuracy?
    assert train_done
    BF16_STAGE = f"a1_bf16_{KEY}"
    BF16_TAG = f"a1bf16_{ADAPTER}"
    BF16_OUT = f"results/fint_{BF16_STAGE}.json"
    if not stage_done(BF16_STAGE):
        _refs = {"base": fetch("final_p02/fint_base_hmmt.json", "results/fint_base_hmmt.json"),
                 "base_pen": fetch("final_a3/a3_base_hes_m3/fint_a3_base_hes_m3.json",
                                   "results/fint_a3_base_hes_m3.json")}
        _m = ensure_merged()
        _log = f"logs/fin_{BF16_STAGE}.log"
        _r = gen_traces(_m, "data/pools/final/hmmt_eval.jsonl", BF16_OUT, _log, f"logs/fin_a1_vllm_{BF16_TAG}.log",
                        samples=BF16_SAMPLES, label=BF16_TAG)
        kill_stale()
        _s = ",".join(str(i) for i in range(BF16_SAMPLES))
        _files = [BF16_OUT, _log, MERGE_MANIFEST]
        for _ref in _refs:
            _files += compare({**_refs, BF16_TAG: BF16_OUT}, _ref, _s, f"results/fin_{BF16_STAGE}_vs_{_ref}")
        # Gate on the problems never trained on (midterm-50 excluded when it is in the SFT set).
        _seeds = set(range(BF16_SAMPLES))
        _t, _b = rates(BF16_OUT, _seeds, CLEAN_QIDS), rates(_refs["base"], _seeds, CLEAN_QIDS)
        _gate = {"problems": "clean (never trained on)", "trained": _t, "base_same_seeds": _b,
                 "trunc_down": _t["trunc"] < _b["trunc"] - 0.02,
                 "acc_ok": _t["acc"] >= _b["acc"] - 0.03}
        _gate["pass"] = _gate["trunc_down"] and _gate["acc_ok"]
        print("bf16 gate:", json.dumps(_gate, indent=1))
        stage_push(BF16_STAGE, _files, {**_r, "samples": BF16_SAMPLES, "gate": _gate})
    else:
        print(f"{BF16_STAGE}: done on HF, skipped")
    bf16_done = True
    return BF16_OUT, BF16_STAGE, BF16_TAG, bf16_done


@app.cell
def _(
    HF,
    KEY,
    Path,
    SUB,
    TENV,
    TRAIN_REPO,
    UV_ENV,
    WORK,
    ensure_merged,
    json,
    os,
    run_logged,
    sh,
    shutil,
    snapshot_download,
    tail,
):
    # the submission build of the trained model: compress (defaults) + offline restore
    ART = f"a1_artifacts/sub20_{KEY}"
    ROOT = WORK / "artifacts" / f"a1_sub20_{KEY}"
    CK, RESTORED = ROOT / "compressed", ROOT / "restored"
    CLOG, DLOG = f"logs/fin_a1_build_{KEY}_compress.log", f"logs/fin_a1_build_{KEY}_decompress.log"


    def submission_python():
        """The submission's own venv: a bare `uv sync`, as eval.sh runs it (drop the uv.lock it writes)."""
        spy = SUB / ".venv" / "bin" / "python"
        if not spy.exists():
            had_lock = (SUB / "uv.lock").exists()
            sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True, quiet=True)
            if not had_lock and (SUB / "uv.lock").exists():
                (SUB / "uv.lock").unlink()
        return str(spy)


    def get_artifact():
        """Compressed checkpoint: local, else the private repo, else compress.py with DEFAULTS on the
        merged model (uploaded at once). Returns compress minutes (None if reused)."""
        if (CK / "compression_config.json").exists():
            return None
        if HF.file_exists(TRAIN_REPO, f"{ART}/compression_config.json"):
            dl = ROOT / "dl"
            snapshot_download(TRAIN_REPO, allow_patterns=[f"{ART}/*"], local_dir=str(dl),
                              token=os.environ["HF_TOKEN"])
            shutil.rmtree(CK, ignore_errors=True)
            shutil.move(str(dl / ART), str(CK))
            shutil.rmtree(dl, ignore_errors=True)
            print("compressed artifact reused from HF")
            return None
        merged = ensure_merged()
        shutil.rmtree(CK, ignore_errors=True)
        CK.parent.mkdir(parents=True, exist_ok=True)
        r = run_logged(f"{submission_python()} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path {merged} --output_path {CK}", CLOG, cwd=SUB, env=TENV)
        if r["rc"] != 0:
            tail(CLOG, 60)
        assert r["rc"] == 0, f"compress failed; read {CLOG}"
        HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(CK), path_in_repo=ART,
                         commit_message=f"A1 20% build ({KEY}), compressed")
        HF.upload_file(path_or_fileobj=CLOG, path_in_repo=f"a1_artifacts/{Path(CLOG).name}",
                       repo_id=TRAIN_REPO, commit_message="A1 compress log")
        return r["minutes"]


    def ensure_restored():
        """decompress.py exactly as the graders run it (offline). Returns minutes (None if present)."""
        if (RESTORED / "config.json").exists():
            return None
        get_artifact()
        shutil.rmtree(RESTORED, ignore_errors=True)
        r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {submission_python()} "
                       f"decompress.py --model_name Qwen-3.5-4B --checkpoint_path {CK} "
                       f"--output_path {RESTORED}", DLOG, cwd=SUB)
        tail(DLOG, 12)
        assert r["rc"] == 0, f"decompress failed; read {DLOG}"
        cfg = json.loads((RESTORED / "config.json").read_text())
        assert cfg.get("tie_word_embeddings") is False, "restored head is TIED: the penalty is not in it"
        assert "verified untied head" in open(DLOG).read(), "restorer did not verify the penalised head"
        return r["minutes"]

    return ART, CK, CLOG, DLOG, RESTORED, ensure_restored, get_artifact


@app.cell
def _(
    ADAPTER,
    ART,
    BASE,
    BF16_STAGE,
    CK,
    CLOG,
    DLOG,
    GATE_OVERRIDE,
    KEY,
    PEN_TOKENS,
    Path,
    RESTORED,
    SEQS,
    TENV,
    TPY,
    TRAIN_REPO,
    bf16_done,
    ensure_merged,
    ensure_restored,
    get_artifact,
    json,
    proxy,
    run_logged,
    sh,
    shutil,
    stage_done,
    stage_info,
    stage_push,
    tail,
    trained_keys,
):
    # stage a1_build_<RUN>_<adapter>
    assert bf16_done
    BUILD_STAGE = f"a1_build_{KEY}"
    if not stage_done(BUILD_STAGE):
        _g = stage_info(BF16_STAGE)["gate"]
        assert _g["pass"] or GATE_OVERRIDE, (
            f"bf16 gate FAILED ({json.dumps(_g)}): the trained model does not finish more without "
            "losing accuracy. Report back; set GATE_OVERRIDE = True only to build it anyway.")
        _cmin = get_artifact()
        if Path(CLOG).exists():
            sh(f"grep -E 'head_penalty|ecsq total|WARNING' {CLOG} | tail -4; "
               f"grep -E '^\\[size\\]|post-save' {CLOG} | tail -2")
        _meta = json.loads((CK / "compression_config.json").read_text())
        _hp = _meta.get("head_penalty")
        assert _hp, "artifact has no head_penalty block"
        print("size:", _meta["size"])
        print("head_penalty fit:", json.dumps(_hp["fit"]["all_positions"]))
        assert _meta["size"]["size_frac"] < 0.20, "over 20%"
        # Every tensor the training changed must travel IN the artifact (none restored from base).
        _tk = trained_keys()
        _miss = [k for k in _tk if k not in _meta["entries"]]
        print(f"trained tensors: {len(_tk)}; not artifact entries: {len(_miss)}")
        assert not _miss, f"trained tensors missing from the artifact, e.g. {_miss[:3]}"

        _dmin = ensure_restored()
        _tag = f"a1_{ADAPTER}"
        shutil.copy(CK / "compression_config.json", f"results/fin_{BUILD_STAGE}_meta.json")
        # ... and the artifact must come FROM the trained weights (tools/trained_projection.py):
        # coef = <R - B, M - B> / ||M - B||^2 is ~1 if the merged model was compressed, ~0 if base was.
        _down = [k for k in _tk if k.endswith("mlp.down_proj.weight")]
        _pk = ",".join(_down[i] for i in sorted({0, len(_down) // 2, len(_down) - 1}))
        _pfile = f"results/fin_{BUILD_STAGE}_projection.json"
        _rpj = run_logged(f"{TPY} tools/trained_projection.py --base {BASE} --merged {ensure_merged()} "
                          f"--restored {RESTORED} --keys {_pk} --out {_pfile}", DLOG, env=TENV)
        tail(DLOG, 20)
        assert _rpj["rc"] == 0, (f"the restored weights do NOT carry the training delta (see {_pfile}): "
                                 "the artifact was not built from the merged model - stop")
        _dfile = f"results/fin_{BUILD_STAGE}_direction"
        _r = run_logged(f"{TPY} tools/head_bias.py direction --model {RESTORED} --seqs {SEQS} "
                        f"--tokens {PEN_TOKENS} --u {CK} --out {_dfile}", DLOG, env=TENV)
        assert _r["rc"] == 0, f"h.u check failed; read {DLOG}"
        _a = json.loads(Path(_dfile + ".json").read_text())["all_positions"]
        print("h.u of the stored u on the proxy traces:", json.dumps(_a))
        assert abs(_a["mean"] - 1) < 0.1 and _a["std"] < 0.1, \
            "stored u is NOT ~1 on the HMMT proxy traces - stop, do not spend the eval"
        try:      # informative: the cache is BASE's distribution, which training moves on purpose
            _rp = proxy(_tag, RESTORED, f"results/fin_{BUILD_STAGE}_proxy.json", DLOG)
        except AssertionError as _e:
            print(f"WARNING: proxy KL failed ({_e}); continuing - it is not a gate")
            _rp = {"minutes": None}
        stage_push(BUILD_STAGE, [f"results/fin_{BUILD_STAGE}_meta.json", f"{_dfile}.json", _pfile,
                                 f"results/fin_{BUILD_STAGE}_proxy.json", CLOG, DLOG],
                   {"compress_min": _cmin, "decompress_min": _dmin, "proxy_min": _rp["minutes"],
                    "size": _meta["size"], "head_penalty_fit": _hp["fit"]["all_positions"],
                    "h_dot_u_proxy": _a, "trained_tensors": len(_tk),
                    "projection": json.loads(Path(_pfile).read_text())["keys"], "artifact": f"{TRAIN_REPO}/{ART}"})
    else:
        print(f"{BUILD_STAGE}: done on HF, skipped")
    build_done = True
    return BUILD_STAGE, build_done


@app.cell
def _(
    ADAPTER,
    BF16_OUT,
    BF16_SAMPLES,
    BF16_STAGE,
    BF16_TAG,
    FINAL_SAMPLES,
    KEY,
    RESTORED,
    build_done,
    compare,
    ensure_restored,
    fetch,
    gen_traces,
    kill_stale,
    sh,
    stage_done,
    stage_fetch,
    stage_push,
    sys,
):
    # stage a1_hmmt_<RUN>_<adapter>: the compressed trained model, plain graders' request
    assert build_done
    HMMT_STAGE = f"a1_hmmt_{KEY}"
    TAG = f"a1sub20_{ADAPTER}"
    REFS = {   # hmmt_eval, graders' request: (HF path, local path, seeds it has)
        "sub20": ("final_c1/c1_hmmt/fint_c1_sub20.json", "results/fint_c1_sub20.json", 4),
        "base": ("final_p02/fint_base_hmmt.json", "results/fint_base_hmmt.json", 8),
        "base_pen": ("final_a3/a3_base_hes_m3/fint_a3_base_hes_m3.json", "results/fint_a3_base_hes_m3.json", 2),
        "w08s02_pen": ("final_a3/a3_w08s02_hes_m3/fint_a3_w08s02_hes_m3.json",
                       "results/fint_a3_w08s02_hes_m3.json", 2),
    }
    if not stage_done(HMMT_STAGE):
        _refs = {k: fetch(v[0], v[1]) for k, v in REFS.items()}
        _refs[BF16_TAG] = stage_fetch(BF16_STAGE, f"fint_{BF16_STAGE}.json", BF16_OUT)
        _seeds = {**{k: v[2] for k, v in REFS.items()}, BF16_TAG: BF16_SAMPLES}
        ensure_restored()
        _out, _log = f"results/fint_{HMMT_STAGE}.json", f"logs/fin_{HMMT_STAGE}.log"
        _r = gen_traces(RESTORED, "data/pools/final/hmmt_eval.jsonl", _out, _log,
                        f"logs/fin_a1_vllm_{TAG}.log", samples=FINAL_SAMPLES, label=TAG)
        kill_stale()
        _sizes = f"--size {TAG}=0.1918 --size sub20=0.1918 --size w08s02_pen=0.1920"
        _files = [_out, _log]
        for _ref in _refs:
            _k = min(FINAL_SAMPLES, _seeds[_ref])
            _s = ",".join(str(i) for i in range(_k))
            _files += compare({**_refs, TAG: _out}, _ref, _s, f"results/fin_{HMMT_STAGE}_vs_{_ref}", _sizes)
        # Midterm-50 score in this report: its problems were TRAINED ON when INCLUDE_MID50.
        sh(f"{sys.executable} tools/hmmt_report.py --traces {_out} --out results/fin_{HMMT_STAGE} "
           f"--title 'A1 concise SFT ({KEY}) + 20% build (rot_ecsq + head penalty), {FINAL_SAMPLES} seeds'")
        _files += [f"results/fin_{HMMT_STAGE}.json", f"results/fin_{HMMT_STAGE}.md"]
        stage_push(HMMT_STAGE, _files, {**_r, "samples": FINAL_SAMPLES})
    else:
        print(f"{HMMT_STAGE}: done on HF, skipped")
    kill_stale()
    hmmt_done = True
    return HMMT_STAGE, REFS, hmmt_done


@app.cell
def _(
    BF16_STAGE,
    BF16_TAG,
    BUILD_STAGE,
    DATA_STAGE,
    GEN_STAGES,
    HF,
    HMMT_STAGE,
    INCLUDE_MID50,
    REFS,
    RUN,
    TRAIN_REPO,
    TRAIN_STAGE,
    hmmt_done,
    json,
    stage_done,
    stage_fetch,
    stage_info,
):
    # summary - SEND BACK what this prints
    assert hmmt_done
    for _s in GEN_STAGES + [DATA_STAGE, TRAIN_STAGE, BF16_STAGE, BUILD_STAGE, HMMT_STAGE]:
        print(_s, "DONE" if stage_done(_s) else "NOT DONE")
    _snaps = sorted({f.split("/")[1] for f in HF.list_repo_files(TRAIN_REPO)
                     if f.startswith(f"{RUN}/snap_step") and f.endswith("trainable.safetensors")},
                    key=lambda s: int(s[len("snap_step"):]))
    print(f"\nadapters of {RUN} on HF (ADAPTER knob): final + {_snaps}")
    _tot = {"n": 0, "min": 0.0}
    for _s in GEN_STAGES:
        if stage_done(_s):
            _i = stage_info(_s)
            _tot["n"] += _i["summary"]["n"]
            _tot["min"] += _i.get("minutes") or 0
            print(f"  {_s}: n {_i['summary']['n']} acc {_i['summary']['accuracy']:.3f} "
                  f"trunc@16K {_i['summary']['truncation_rate']:.3f} {_i.get('minutes')} min")
    print("generation total:", _tot)
    if stage_done(DATA_STAGE):
        print("\ndata:", json.dumps({k: v for k, v in stage_info(DATA_STAGE).items() if k not in ("files",)}, indent=1))
    if stage_done(TRAIN_STAGE):
        print("\ntrain:", json.dumps({k: v for k, v in stage_info(TRAIN_STAGE).items() if k not in ("files",)}))
    if stage_done(BF16_STAGE):
        print("\nbf16 gate:", json.dumps(stage_info(BF16_STAGE)["gate"], indent=1))
        for _ref in ("base", "base_pen"):
            for _sfx, _what in (("_clean", "CLEAN problems (never trained on)"), ("", "all 153 problems")):
                print(f"\n--- bf16 vs {_ref}, {_what} ---")
                try:      # lost to the with_suffix bug in runs before 2026-11-18 (see its DONE "missing")
                    print(stage_fetch(BF16_STAGE, f"fin_{BF16_STAGE}_vs_{_ref}{_sfx}.md").read_text(encoding="utf-8"))
                except Exception as _e:
                    print(f"(not on HF: {type(_e).__name__}; the HMMT stage's 'vs {BF16_TAG}' tables cover it)")
    if stage_done(BUILD_STAGE):
        _d = stage_info(BUILD_STAGE)
        print("\nbuild:", json.dumps({k: _d.get(k) for k in ("size", "head_penalty_fit", "h_dot_u_proxy",
                                                             "trained_tensors", "projection", "compress_min")}, indent=1))
    if stage_done(HMMT_STAGE):
        if INCLUDE_MID50:
            print("\n(midterm-50 in this report was TRAINED ON: not a measure of unseen problems)")
        print(stage_fetch(HMMT_STAGE, f"fin_{HMMT_STAGE}.md").read_text(encoding="utf-8")[:2500])
        for _ref in list(REFS) + [BF16_TAG]:
            for _sfx, _what in (("_clean", "CLEAN problems (never trained on)"), ("", "all 153 problems")):
                print(f"\n--- vs {_ref}, {_what} ---")
                print(stage_fetch(HMMT_STAGE, f"fin_{HMMT_STAGE}_vs_{_ref}{_sfx}.md").read_text(encoding="utf-8"))
    # Everything is on HF (final_a1/<stage>/; adapter, snapshots, artifact in the private repo).
    return


if __name__ == "__main__":
    app.run()
