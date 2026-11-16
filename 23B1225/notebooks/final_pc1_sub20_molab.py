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
    # Final phase, C1: the submission-ready 20% model on HMMT

    **What ships** (`Final/Compression_20/Submission01`, built with `compress.py` DEFAULTS, no flags):

    * **codes:** rot_ecsq on all 200 decoder linears at W08 S02's per-tensor bytes (B2: proxy KL -25%
      vs W08 S02 at equal size), embedding and kept tensors as W08 S02;
    * **hesitation penalty in the head:** Wait / " Wait" / " wait" / Actually / " Actually" / Maybe at -3
      (A3: +9.8 pts on W08 S02). `u` is fitted inside compress.py on the decoded model; decompress.py
      writes an untied `lm_head` = embedding + b*u on those 6 rows.

    **Questions:** is it above base on hmmt_eval under the PLAIN graders' request, and how does it
    compare with W08 S02 + penalty (0.493)?

    | stage | what | time |
    |---|---|---|
    | `c1_build` | bare `uv sync`; default compress (artifact -> private repo `c1_artifacts/sub20/` at once, reused on rerun); offline decompress; untied-head check; h.u of the stored u on the proxy traces (**gate**); proxy KL | ~35 min |
    | `c1_hmmt` | graders' vLLM (**gate: server up on the untied head**), hmmt_eval x `SAMPLES`, paired vs W08 S02+pen, base, W08 S02, base+pen | ~1.2 h (2 seeds) |

    `SAMPLES = 2` matches the A3 references (SE of a 2-seed mean ~1.6-1.9 pts). `SAMPLES = 4` halves
    the variance of OUR number (~+1.2 h); paired comparisons with 2-seed references still use seeds 0,1.

    Stages live in HF `final_c1/<stage>/` with a `DONE.json`; a done stage is skipped (`FORCE` to redo).

    **Before running:** add a cell `HF_TOKEN = "..."` (write access). **Send back** what the summary cell prints.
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
    SAMPLES = 2                       # hmmt_eval seeds for the new model (2 = A3 references; 4 = tighter)
    TAG = "sub20"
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
        FORCE,
        PEN_TOKENS,
        Path,
        SAMPLES,
        TAG,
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
def _(FORCE, HF_TOKEN, Path, json, os, sh, time):
    # repo + HF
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
    for _f in (SUB / "compression/pipeline_helpers/head_penalty.py", SUB / "compression/head_penalty.json",
               SUB / "decompression/codecs/rot_ecsq.py", WORK / "tests/test_head_penalty_pipeline.py"):
        assert _f.exists(), f"{_f} missing - push the C1 commit first"
    assert "a20_ecsq_eq" in (SUB / "compression/techniques/gptqv2/default_config.json").read_text(), \
        "default_config.json is not the ecsq config - push the C1 commit first"

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    TRAIN_REPO = "advay333/23B1225-cs6013-train"
    STAGE_DIR = "final_c1"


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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final C1 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_fetch(name, fname):
        return Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{fname}", repo_type="dataset"))


    def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
        """A file from HF to a local path (skipped if already there)."""
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
        return dest


    STAGES = ["c1_build", "c1_hmmt"]
    print({s: ("DONE" if stage_done(s) else "todo") for s in STAGES})
    return (
        HF,
        STAGES,
        SUB,
        TRAIN_REPO,
        WORK,
        fetch,
        snapshot_download,
        stage_done,
        stage_fetch,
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
    # training venv (proxy + h.u check) + base + proxy data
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
def _(
    BASE,
    HF,
    Path,
    SUB,
    TAG,
    TENV,
    TRAIN_REPO,
    UV_ENV,
    WORK,
    json,
    os,
    run_logged,
    sh,
    shutil,
    snapshot_download,
    tail,
):
    # the submission: build (defaults) + restore helpers, shared by both stages
    ART = f"c1_artifacts/{TAG}"
    ROOT = WORK / "artifacts" / f"c1_{TAG}"
    CK, RESTORED = ROOT / "compressed", ROOT / "restored"
    CLOG, DLOG = f"logs/fin_c1_{TAG}_compress.log", f"logs/fin_c1_{TAG}_decompress.log"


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
        """The compressed checkpoint: local, else the private repo, else compress.py with DEFAULTS
        (uploaded at once). Returns compress minutes (None if reused)."""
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
        shutil.rmtree(CK, ignore_errors=True)
        CK.parent.mkdir(parents=True, exist_ok=True)
        r = run_logged(f"{submission_python()} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path {BASE} --output_path {CK}", CLOG, cwd=SUB, env=TENV)
        if r["rc"] != 0:
            tail(CLOG, 60)
        assert r["rc"] == 0, f"compress failed; read {CLOG}"
        HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(CK), path_in_repo=ART,
                         commit_message="C1 submission-ready 20% (rot_ecsq + head penalty), compressed")
        HF.upload_file(path_or_fileobj=CLOG, path_in_repo=f"c1_artifacts/{Path(CLOG).name}",
                       repo_id=TRAIN_REPO, commit_message="C1 compress log")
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
    ART,
    CK,
    CLOG,
    DLOG,
    PEN_TOKENS,
    Path,
    RESTORED,
    SEQS,
    TAG,
    TENV,
    TPY,
    TRAIN_REPO,
    ensure_restored,
    fetch,
    get_artifact,
    json,
    proxy,
    run_logged,
    sh,
    shutil,
    stage_done,
    stage_push,
):
    # stage c1_build
    if not stage_done("c1_build"):
        _cmin = get_artifact()
        if Path(CLOG).exists():
            sh(f"grep -E 'head_penalty|ecsq total|WARNING' {CLOG} | tail -4; "
               f"grep -E '^\\[size\\]|post-save' {CLOG} | tail -2")
        _meta = json.loads((CK / "compression_config.json").read_text())
        _hp = _meta.get("head_penalty")
        assert _hp, "artifact has no head_penalty block"
        print("size:", _meta["size"])
        print("head_penalty fit:", json.dumps(_hp["fit"]["all_positions"]), "| minutes", _hp.get("minutes"))
        assert _meta["size"]["size_frac"] < 0.20, "over 20%"
        # Same build as B2 + the 10 KB u: the defaults reproduce what B2 measured.
        _b2 = json.loads(fetch("final_b2/b2_ecsq_eq/fin_b2_ecsq_eq_meta.json",
                               "results/fin_b2_ecsq_eq_meta.json").read_text())
        _dbytes = _meta["size"]["text_bytes"] - _b2["size"]["text_bytes"]
        print(f"text bytes vs B2 build: {_dbytes:+,} (u alone is 10,240)")
        if abs(_dbytes - 10240) >= 2 ** 20:     # a warning, not a gate: the eval is of THIS build
            print("WARNING: default build differs from the B2 build by > 1 MiB - report this")

        _dmin = ensure_restored()
        shutil.copy(CK / "compression_config.json", f"results/fin_c1_{TAG}_meta.json")

        # Gate: the STORED u acts as a constant bias on THIS model's hidden states on the
        # P1 HMMT proxy traces (A3 measured 0.999 +/- 0.030 there).
        _dfile = f"results/fin_c1_{TAG}_direction"
        _r = run_logged(f"{TPY} tools/head_bias.py direction --model {RESTORED} --seqs {SEQS} "
                        f"--tokens {PEN_TOKENS} --u {CK} --out {_dfile}", DLOG, env=TENV)
        assert _r["rc"] == 0, f"h.u check failed; read {DLOG}"
        _d = json.loads(Path(_dfile + ".json").read_text())
        _a = _d["all_positions"]
        print("h.u of the stored u on the proxy traces:", json.dumps(_a))
        for _t, _v in _d["tokens"].items():
            print(f"  token {_t}: candidate share {_v['candidate_share']:.4f}, "
                  f"h.u where candidate {json.dumps(_v['shift_where_candidate'])}")
        assert abs(_a["mean"] - 1) < 0.1 and _a["std"] < 0.1, \
            "stored u is NOT ~1 on the HMMT proxy traces - stop, do not spend the eval"

        # Proxy KL: informative only (the penalty moves it by design; not comparable to B2's).
        try:
            _rp = proxy(TAG, RESTORED, f"results/fin_c1_{TAG}_proxy.json", DLOG)
        except AssertionError as _e:
            print(f"WARNING: proxy KL failed ({_e}); continuing - it is not a gate")
            _rp = {"minutes": None}
        stage_push("c1_build", [f"results/fin_c1_{TAG}_meta.json", f"{_dfile}.json",
                                f"results/fin_c1_{TAG}_proxy.json", CLOG, DLOG],
                   {"compress_min": _cmin, "decompress_min": _dmin, "proxy_min": _rp["minutes"],
                    "size": _meta["size"], "head_penalty_fit": _hp["fit"]["all_positions"],
                    "h_dot_u_proxy": _a, "artifact": f"{TRAIN_REPO}/{ART}"})
    else:
        print("c1_build: done on HF, skipped")
    build_done = True
    return (build_done,)


@app.cell
def _(Path, UV_ENV, os, requests_mod, sh, subprocess, tail, time):
    # graders' venv + vLLM
    GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)


    def cu13_dirs():
        return sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})


    if not (GRADER_REPO / ".venv" / "bin" / "python").exists() or not cu13_dirs():
        sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
    GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
    _cu = cu13_dirs()
    assert _cu, "libcudart.so.13 not found in the graders' venv; the server will not start"
    SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(_cu + [os.environ.get("LD_LIBRARY_PATH", "")])}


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
                if requests_mod.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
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

    return GPY, kill_stale, serve


@app.cell
def _():
    import requests as requests_mod

    return (requests_mod,)


@app.cell
def _(
    GPY,
    Path,
    RESTORED,
    SAMPLES,
    TAG,
    build_done,
    ensure_restored,
    fetch,
    json,
    kill_stale,
    run_logged,
    serve,
    sh,
    stage_done,
    stage_push,
    sys,
    tail,
):
    # stage c1_hmmt
    assert build_done
    REFS = {   # hmmt_eval, graders' request, seeds 0,1 (base: 8)
        "w08s02_pen": ("final_a3/a3_w08s02_hes_m3/fint_a3_w08s02_hes_m3.json", "results/fint_a3_w08s02_hes_m3.json"),
        "base": ("final_p02/fint_base_hmmt.json", "results/fint_base_hmmt.json"),
        "w08s02": ("final_p1/e5_w08s02_hmmt/fint_e5_w08s02_hmmt.json", "results/fint_e5_w08s02_hmmt.json"),
        "base_pen": ("final_a3/a3_base_hes_m3/fint_a3_base_hes_m3.json", "results/fint_a3_base_hes_m3.json"),
    }
    if not stage_done("c1_hmmt"):
        _refs = {k: fetch(*v) for k, v in REFS.items()}
        ensure_restored()
        _log = f"logs/fin_c1_{TAG}_hmmt.log"
        assert serve(RESTORED, f"logs/fin_c1_vllm_{TAG}.log") is not None, \
            "vLLM failed on the untied-head model - read logs/fin_c1_vllm_*.log"
        _out = f"results/fint_c1_{TAG}.json"
        _g = run_logged(f"{GPY} tools/generate_traces.py --dataset data/pools/final/hmmt_eval.jsonl "
                        f"--samples {SAMPLES} --concurrency 96 --label {TAG} --output {_out}", _log)
        kill_stale()
        tail(_log, 8)
        assert _g["rc"] == 0 and json.loads(Path(_out).read_text())["summary"]["complete"], \
            "generation incomplete; rerun this cell in the same session (it resumes)"
        _models = " ".join(f"--model {k}={v}" for k, v in _refs.items())
        _sizes = f"--size {TAG}=0.1918 --size w08s02_pen=0.1920 --size w08s02=0.1920"
        _files = [_out, _log, f"logs/fin_c1_vllm_{TAG}.log"]
        for _ref in _refs:
            sh(f"{sys.executable} evaluation/analyze_runs.py {_models} --model {TAG}={_out} {_sizes} "
               f"--ref {_ref} --samples 0,1 --out results/fin_c1_{TAG}_vs_{_ref}")
            _files += [f"results/fin_c1_{TAG}_vs_{_ref}.{e}" for e in ("json", "md")]
        if SAMPLES > 2:     # base has 8 seeds: the tighter comparison uses all of ours
            _s = ",".join(str(i) for i in range(SAMPLES))
            sh(f"{sys.executable} evaluation/analyze_runs.py --model base={_refs['base']} "
               f"--model {TAG}={_out} --ref base --samples {_s} --out results/fin_c1_{TAG}_vs_base_all")
            _files += [f"results/fin_c1_{TAG}_vs_base_all.{e}" for e in ("json", "md")]
        sh(f"{sys.executable} tools/hmmt_report.py --traces {_out} --out results/fin_c1_{TAG}_hmmt "
           f"--title 'C1 submission-ready 20% (rot_ecsq + head penalty), plain graders request, {SAMPLES} seeds'")
        _files += [f"results/fin_c1_{TAG}_hmmt.json", f"results/fin_c1_{TAG}_hmmt.md"]
        stage_push("c1_hmmt", _files, {"samples": SAMPLES, "minutes": _g["minutes"]})
    else:
        print("c1_hmmt: done on HF, skipped")
    kill_stale()
    hmmt_done = True
    return REFS, hmmt_done


@app.cell
def _(REFS, SAMPLES, STAGES, TAG, hmmt_done, json, stage_done, stage_fetch):
    # summary - SEND BACK what this prints
    assert hmmt_done
    for _s in STAGES:
        print(_s, "DONE" if stage_done(_s) else "NOT DONE")
    if stage_done("c1_build"):
        _d = json.loads(stage_fetch("c1_build", "DONE.json").read_text())
        print("\nbuild:", json.dumps({k: _d.get(k) for k in ("size", "head_penalty_fit", "h_dot_u_proxy",
                                                             "compress_min", "decompress_min")}, indent=1))
        try:
            _p = json.loads(stage_fetch("c1_build", f"fin_c1_{TAG}_proxy.json").read_text())
            print("proxy (WITH the penalty - not comparable to B2's 0.0104):",
                  json.dumps(_p["models"][TAG]["summary"]))
        except Exception as _e:
            print("proxy: not available", type(_e).__name__)
        print("\nCheck in the tables below: Wait/10k must drop vs w08s02 (A3 on base: 34.8 -> 3.1);"
              " if it does not, the served head is NOT the penalised one.")
    if stage_done("c1_hmmt"):
        print(stage_fetch("c1_hmmt", f"fin_c1_{TAG}_hmmt.md").read_text(encoding="utf-8")[:2500])
        for _ref in REFS:
            print(f"\n--- vs {_ref} ---")
            print(stage_fetch("c1_hmmt", f"fin_c1_{TAG}_vs_{_ref}.md").read_text(encoding="utf-8"))
        if SAMPLES > 2:
            print(stage_fetch("c1_hmmt", f"fin_c1_{TAG}_vs_base_all.md").read_text(encoding="utf-8"))
    # Everything is on HF (final_c1/<stage>/, artifact in the private repo). Nothing to commit from MoLab.
    return


if __name__ == "__main__":
    app.run()
