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
    # Final phase, 10% step 2 (Q2): zero-byte recovery of the 10% build, then the shippable artifact

    **Why:** Q1 put the 10% build (A2, rot_ecsq flat 1.65 bpw, 9.57%) at proxy KL 0.250 vs A2 (the
    shipped 20%: 0.018), with `<|im_end|>` at log-prob -2.25 (A2 ~0). Every extra byte is expensive at
    this rate (~+0.04 KL per 0.03 bpw), so recovery trains what is ALREADY STORED:

    * a per-row scale on each of the 200 quantised linears = a new per-row ECSQ step (`steps` field), and
    * the norm weights (stored raw),

    by KL distillation from A2 bf16 (top-64 teacher) on A2's own SFT traces (problems of the P1 proxy
    excluded). `tools/apply_recovery.py` writes them back into the artifact: same bytes, same format,
    the shipped decompress.py restores it. An r8 LoRA on top is MEASURED (dense merge) to see whether
    an adapter would earn its bytes (r8 int8 = 15 MB = 0.034 bpw); it has no stored format yet.

    | stage | what | time (est.) |
    |---|---|---|
    | setup | venvs, A2 merged, A2 teacher on the P1 proxy, training subset + its A2 teacher cache | ~25 min |
    | `q2_base` | flat 1.65 build (no penalty) -> artifact to the private repo -> restore -> proxy | ~35 min |
    | `q2_rec_free` | recover (row scales + norms), KL to A2 -> artifact -> restore -> proxy | ~35 min |
    | `q2_rec_lora8` | the same + LoRA r8 -> dense merge -> proxy (measurement only) | ~35 min |
    | `q2_final` | hesitation penalty fitted on the RECOVERED model -> restore (untied head) -> proxy -> artifact to the private repo | ~15 min |
    | summary | one table + the adapter verdict | 1 min |

    **Restarts:** rerun everything; finished stages (`final_q2/<stage>/DONE.json`) are skipped, artifacts
    come back from the private repo. **Before running:** a cell `HF_TOKEN = "..."` (write).
    **Send back** what the summary cell prints.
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
    MEAN = 1.65                       # Q1: flat beat shift; 1.65 -> 9.57%
    TRAIN_TOKENS, TRAIN_MAXLEN = 4_000_000, 20000   # recovery data: A2 SFT traces, P1-proxy problems out
    TOKENS_PER_STEP, LR_FREE, LR_LORA, LORA_R = 65536, 3e-4, 2e-4, 8
    SIZE_LIMIT = 0.0975
    ADAPTER_KL_COST = 0.04            # Q1 rate curve: ~+0.04 KL per 0.034 bpw (an r8 int8 adapter)
    STAGE_DIR = "final_q2"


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
        ADAPTER_KL_COST,
        CALIB_SPEC,
        FORCE,
        LORA_R,
        LR_FREE,
        LR_LORA,
        MEAN,
        Path,
        SIZE_LIMIT,
        STAGE_DIR,
        TOKENS_PER_STEP,
        TRAIN_MAXLEN,
        TRAIN_TOKENS,
        json,
        os,
        random,
        run_logged,
        sh,
        shutil,
        sys,
        tail,
        time,
    )


@app.cell
def _(FORCE, HF_TOKEN, Path, STAGE_DIR, json, os, sh, time):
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
    SUB10 = WORK / "Final" / "Compression_10" / "Submission01"
    RECIPES10 = SUB10 / "compression" / "techniques" / "gptqv2" / "recipes"
    for _f, _needle in ((WORK / "training/train.py", "class RowScaleLinear"),
                        (WORK / "tools/apply_recovery.py", "def apply_penalty"),
                        (WORK / "tools/make_low_recipe.py", "def assign"),
                        (SUB10 / "compression/utils/config.py", '"ecsq": 1.20')):
        assert _f.exists() and _needle in _f.read_text(), f"{_f.name}: push the Q2 commit first"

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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final Q2 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_info(name):
        return json.loads(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json",
                                               repo_type="dataset")).read_text())


    def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
        return dest


    def store_artifact(local, path_in_repo, msg):
        """Compressed artifact -> private train repo (skipped if there). A failed upload (quota) is
        reported, not fatal: the stage's results still get pushed."""
        try:
            if not HF.file_exists(TRAIN_REPO, f"{path_in_repo}/compression_config.json"):
                HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(local), path_in_repo=path_in_repo,
                                 commit_message=msg)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"artifact upload FAILED ({type(e).__name__}: {e}); continuing")
            return False


    def get_artifact(path_in_repo, local):
        """A stored artifact back to `local` (after a wipe); False if not stored."""
        if (Path(local) / "compression_config.json").exists():
            return True
        if not HF.file_exists(TRAIN_REPO, f"{path_in_repo}/compression_config.json"):
            return False
        dl = WORK / "artifacts" / "_q2_dl"
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{path_in_repo}/*"], local_dir=str(dl))
        shutil_move = __import__("shutil").move
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil_move(str(dl / path_in_repo), str(local))
        __import__("shutil").rmtree(dl, ignore_errors=True)
        return True

    return (
        RECIPES10,
        SUB10,
        TRAIN_REPO,
        WORK,
        get_artifact,
        snapshot_download,
        stage_done,
        stage_info,
        stage_push,
        store_artifact,
    )


@app.cell
def _(Path, os, sh, shutil, snapshot_download, sys):
    # training venv + base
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
    return BASE, TENV, TPY, UV_ENV


@app.cell
def _(SUB10, UV_ENV, sh):
    # the 10% submission's own venv (bare uv sync, as eval.sh)
    def submission_python(sub):
        spy = sub / ".venv" / "bin" / "python"
        if not spy.exists():
            had_lock = (sub / "uv.lock").exists()
            sh(f"{UV_ENV} uv sync --python 3.12", cwd=sub, check=True, quiet=True)
            if not had_lock and (sub / "uv.lock").exists():
                (sub / "uv.lock").unlink()
        return str(spy)


    SPY10 = submission_python(SUB10)
    return (SPY10,)


@app.cell
def _(
    A2_RUN,
    BASE,
    Path,
    TENV,
    TPY,
    TRAIN_MAXLEN,
    TRAIN_REPO,
    TRAIN_TOKENS,
    WORK,
    random,
    run_logged,
    snapshot_download,
    tail,
):
    # A2 merged; A2 teacher caches: the P1 proxy (evaluation) and the recovery training subset
    import torch as _torch

    MERGED = WORK / "artifacts" / f"merged_{A2_RUN}"
    if not (MERGED / "config.json").exists():
        _dl = WORK / "artifacts" / "train" / "_dl"
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{A2_RUN}/final/*"], local_dir=str(_dl))
        _r = run_logged(f"{TPY} training/merge.py --base {BASE} --trained {_dl / A2_RUN / 'final'} "
                        f"--out {MERGED} --manifest results/fin_q2_merge_a2.json", "logs/fin_q2_merge_a2.log", env=TENV)
        tail("logs/fin_q2_merge_a2.log", 6)
        assert _r["rc"] == 0, "merge failed"
    P1_SEQS = Path("results/fin_p1_proxy_seqs.pt")
    TEACHER_P1 = WORK / "artifacts" / "fin_q2_teacher_p1.pt"
    if not TEACHER_P1.exists():
        _r = run_logged(f"{TPY} evaluation/proxy_kl.py base --model {MERGED} --seqs {P1_SEQS} --out {TEACHER_P1}",
                        "logs/fin_q2_teacher_p1.log", env=TENV)
        assert _r["rc"] == 0, "P1 teacher failed; read logs/fin_q2_teacher_p1.log"
    # recovery data: A2's SFT traces, minus every problem the P1 proxy scores, seeded, to TRAIN_TOKENS
    TRAIN_SEQS = Path("results/fin_q2_train_seqs.pt")
    if not TRAIN_SEQS.exists():
        _p1q = {s["qid"] for s in _torch.load(P1_SEQS, weights_only=False)["seqs"]}
        _sft = _torch.load("results/fin_a2_data_f153_c24k_sft.pt", weights_only=False)
        _pool = [s for s in _sft["seqs"] if s["qid"] not in _p1q and len(s["ids"]) <= TRAIN_MAXLEN]
        random.Random(0).shuffle(_pool)
        _pick, _n = [], 0
        for _s in _pool:
            if _n >= TRAIN_TOKENS:
                break
            _pick.append(_s)
            _n += len(_s["ids"])
        _torch.save({"seqs": _pick, "special": _sft["special"]}, TRAIN_SEQS)
        print(f"recovery data: {len(_pick)} traces, {_n:,} tokens ({len(_p1q)} P1 problems excluded)")
    TEACHER_TRAIN = WORK / "artifacts" / "fin_q2_teacher_train.pt"
    if not TEACHER_TRAIN.exists():
        _r = run_logged(f"{TPY} evaluation/proxy_kl.py base --model {MERGED} --seqs {TRAIN_SEQS} "
                        f"--out {TEACHER_TRAIN}", "logs/fin_q2_teacher_train.log", env=TENV)
        tail("logs/fin_q2_teacher_train.log", 3)
        assert _r["rc"] == 0, "training teacher failed; read logs/fin_q2_teacher_train.log"
    print("teacher caches:", f"P1 {TEACHER_P1.stat().st_size / 2 ** 20:.0f} MiB,",
          f"train {TEACHER_TRAIN.stat().st_size / 2 ** 20:.0f} MiB")
    return MERGED, TEACHER_P1, TEACHER_TRAIN


@app.cell
def _(SPY10, SUB10, TEACHER_P1, TENV, TPY, json, run_logged, shutil, tail):
    def proxy(name, model_dir, out, log):
        r = run_logged(f"{TPY} evaluation/proxy_kl.py cand --cache {TEACHER_P1} --model {name}={model_dir} "
                       f"--out {out}", log, env=TENV)
        tail(log, 2)
        assert r["rc"] == 0, f"proxy failed; read {log}"
        return json.loads(open(out).read())["models"][name]["summary"]


    def restore(ck, out, log):
        """decompress.py exactly as the graders run it (offline, the submission's own venv)."""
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
    CALIB_SPEC,
    MEAN,
    MERGED,
    Path,
    RECIPES10,
    SIZE_LIMIT,
    SPY10,
    SUB10,
    TENV,
    TPY,
    WORK,
    get_artifact,
    json,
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
    # stage q2_base: the flat 1.65 build (no penalty), stored; restored model kept for training
    BASE_CK = WORK / "artifacts" / "q2_base" / "compressed"
    BASE_R = WORK / "artifacts" / "q2_base" / "restored"
    BASE_ART = "q2_artifacts/base_flat_1p65"
    _recipe = RECIPES10 / "a10_q2_flat_1p65.json"
    _cfg = Path("results/fin_q2_base_tech.json")
    if not get_artifact(BASE_ART, BASE_CK):
        sh(f"{TPY} tools/make_low_recipe.py --base_recipe {RECIPES10 / 'a20_ecsq_eq.json'} --mode flat "
           f"--mean {MEAN} --name a10_q2_flat_1p65 --out {_recipe}", check=True)
        _tech = json.loads((SUB10 / "compression/techniques/gptqv2/default_config.json").read_text())
        _tech.update(recipe=str(_recipe.resolve()), calibration=CALIB_SPEC, use_awq=False)
        _cfg.write_text(json.dumps(_tech, indent=1))
        shutil.rmtree(BASE_CK.parent, ignore_errors=True)
        BASE_CK.parent.mkdir(parents=True)
        _r = run_logged(f"{SPY10} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path {MERGED} "
                        f"--output_path {BASE_CK} --technique_config {(WORK / _cfg).resolve()} --no_head_penalty",
                        "logs/fin_q2_base_compress.log", cwd=SUB10, env=TENV)
        if _r["rc"] != 0:
            tail("logs/fin_q2_base_compress.log", 60)
        assert _r["rc"] == 0, "compress failed; read logs/fin_q2_base_compress.log"
        store_artifact(BASE_CK, BASE_ART, "Q2 10% base: A2, rot_ecsq flat 1.65, no penalty")
    BASE_META = json.loads((BASE_CK / "compression_config.json").read_text())
    assert BASE_META["size"]["size_frac"] < SIZE_LIMIT and "head_penalty" not in BASE_META
    restore(BASE_CK, BASE_R, "logs/fin_q2_base.log")
    if not stage_done("q2_base"):
        _s = proxy("base", BASE_R, "results/fin_q2_proxy_base.json", "logs/fin_q2_base.log")
        stage_push("q2_base", ["results/fin_q2_proxy_base.json", "logs/fin_q2_base_compress.log",
                               "logs/fin_q2_base.log", str(_recipe), str(_cfg)],
                   {"size": BASE_META["size"], "summary": _s, "artifact": BASE_ART})
    else:
        print("q2_base: done on HF, skipped")
    return BASE_CK, BASE_R


@app.cell
def _(
    BASE_R,
    TEACHER_TRAIN,
    TENV,
    TOKENS_PER_STEP,
    TPY,
    TRAIN_REPO,
    WORK,
    run_logged,
    tail,
):
    def train_recover(run, lr, lora_r=0):
        """train.py --mode recover on the restored base, KL to the A2 teacher; returns <out>/final."""
        out = WORK / "artifacts" / "train" / run
        if (out / "final" / "trainable.safetensors").exists():
            return out / "final"
        log = f"logs/fin_q2_train_{run}.log"
        extra = f"--recover_lora_rank {lora_r} " if lora_r else ""
        r = run_logged(f"{TPY} training/train.py --model {BASE_R} --teacher {TEACHER_TRAIN} --loss kl "
                       f"--mode recover {extra}--lr {lr} --epochs 1 --max_len 20001 --tokens_per_step {TOKENS_PER_STEP} "
                       f"--warmup 5 --save_every 10 --out_dir {out} --run {run} --hub_repo {TRAIN_REPO} --resume",
                       log, env=TENV)
        tail(log, 4)
        assert r["rc"] == 0, f"train failed; read {log}"
        return out / "final"

    return (train_recover,)


@app.cell
def _(
    BASE_CK,
    LR_FREE,
    SIZE_LIMIT,
    TPY,
    WORK,
    get_artifact,
    json,
    proxy,
    restore,
    sh,
    stage_done,
    stage_push,
    store_artifact,
    train_recover,
):
    # stage q2_rec_free: row scales + norms (zero bytes) -> artifact -> restore -> proxy
    REC_CK = WORK / "artifacts" / "q2_rec_free" / "compressed"
    REC_R = WORK / "artifacts" / "q2_rec_free" / "restored"
    REC_ART = "q2_artifacts/rec_free"
    if not get_artifact(REC_ART, REC_CK):
        _fin = train_recover("q2_rec_free", LR_FREE)
        sh(f"{TPY} tools/apply_recovery.py artifact --artifact {BASE_CK} --trained {_fin} --out {REC_CK}", check=True)
        store_artifact(REC_CK, REC_ART, "Q2 10% recovered (row scales + norms), no penalty")
    REC_META = json.loads((REC_CK / "compression_config.json").read_text())
    assert REC_META["size"]["size_frac"] < SIZE_LIMIT and "recovery" in REC_META
    restore(REC_CK, REC_R, "logs/fin_q2_rec_free.log")
    if not stage_done("q2_rec_free"):
        _s = proxy("rec_free", REC_R, "results/fin_q2_proxy_rec_free.json", "logs/fin_q2_rec_free.log")
        stage_push("q2_rec_free", ["results/fin_q2_proxy_rec_free.json", "logs/fin_q2_rec_free.log",
                                   "logs/fin_q2_train_q2_rec_free.log"],
                   {"size": REC_META["size"], "summary": _s, "recovery": REC_META["recovery"], "artifact": REC_ART})
    else:
        print("q2_rec_free: done on HF, skipped")
    return REC_CK, REC_R


@app.cell
def _(
    BASE_R,
    LORA_R,
    LR_LORA,
    REC_R,
    TPY,
    WORK,
    proxy,
    sh,
    shutil,
    stage_done,
    stage_push,
    train_recover,
):
    # stage q2_rec_lora8: + LoRA r8, dense merge, proxy (measurement: no stored format yet)
    assert REC_R.exists()
    if not stage_done("q2_rec_lora8"):
        _fin = train_recover(f"q2_rec_lora{LORA_R}", LR_LORA, LORA_R)
        _d = WORK / "artifacts" / "q2_rec_lora_dense"
        sh(f"{TPY} tools/apply_recovery.py dense --restored {BASE_R} --trained {_fin} --out {_d}", check=True)
        _s = proxy("rec_lora8", _d, "results/fin_q2_proxy_rec_lora8.json", "logs/fin_q2_rec_lora8.log")
        shutil.rmtree(_d, ignore_errors=True)
        stage_push("q2_rec_lora8", ["results/fin_q2_proxy_rec_lora8.json", "logs/fin_q2_rec_lora8.log",
                                    f"logs/fin_q2_train_q2_rec_lora{LORA_R}.log"], {"summary": _s, "lora_rank": LORA_R})
    else:
        print("q2_rec_lora8: done on HF, skipped")
    lora_done = True
    return (lora_done,)


@app.cell
def _(
    CALIB_SPEC,
    REC_CK,
    REC_R,
    SIZE_LIMIT,
    SUB10,
    TPY,
    WORK,
    get_artifact,
    json,
    lora_done,
    proxy,
    restore,
    sh,
    stage_done,
    stage_push,
    store_artifact,
):
    # stage q2_final: the hesitation penalty fitted on the RECOVERED model -> restore -> checks -> stored
    assert lora_done
    FIN_CK = WORK / "artifacts" / "q2_final" / "compressed"
    FIN_R = WORK / "artifacts" / "q2_final" / "restored"
    FIN_ART = "q2_artifacts/final_rec_free_pen"
    if not get_artifact(FIN_ART, FIN_CK):
        sh(f"{TPY} tools/apply_recovery.py penalty --artifact {REC_CK} --restored {REC_R} "
           f"--config {SUB10 / 'compression/head_penalty.json'} --calibration '{CALIB_SPEC}' "
           f"--code {SUB10} --out {FIN_CK}", check=True)
        store_artifact(FIN_CK, FIN_ART, "Q2 10% candidate: recovered + head penalty (fitted after recovery)")
    FIN_META = json.loads((FIN_CK / "compression_config.json").read_text())
    _hp = FIN_META["head_penalty"]
    assert FIN_META["size"]["size_frac"] < SIZE_LIMIT and all(b == -3.0 for b in _hp["bias"])
    restore(FIN_CK, FIN_R, "logs/fin_q2_final.log")
    _cfg = json.loads((FIN_R / "config.json").read_text())
    assert _cfg.get("tie_word_embeddings") is False and "verified untied head" in open("logs/fin_q2_final.log").read()
    if not stage_done("q2_final"):
        _s = proxy("final", FIN_R, "results/fin_q2_proxy_final.json", "logs/fin_q2_final.log")
        _slim = {k: v for k, v in FIN_META.items() if k != "entries"}
        open("results/fin_q2_final_meta.json", "w").write(json.dumps(_slim, indent=1))
        stage_push("q2_final", ["results/fin_q2_proxy_final.json", "results/fin_q2_final_meta.json",
                                "logs/fin_q2_final.log"],
                   {"size": FIN_META["size"], "summary": _s, "h_u": _hp["fit"]["all_positions"], "artifact": FIN_ART})
    else:
        print("q2_final: done on HF, skipped")
    final_done = True
    return (final_done,)


@app.cell
def _(ADAPTER_KL_COST, Path, final_done, stage_info):
    # summary - SEND BACK what this prints
    assert final_done
    _ref = {"kl": 0.0177, "kl_last256": 0.0060, "agree": 0.9598, "lq_think_end": -0.205, "lq_im_end": -0.008}
    _rows = [("shipped 20% (Q1 ref, penalty on)", None, _ref)]
    for _st, _lab in (("q2_base", "base flat 1.65 (no penalty)"), ("q2_rec_free", "recovered: row scales + norms"),
                      ("q2_rec_lora8", "recovered + LoRA r8 (dense, NOT shippable)"),
                      ("q2_final", "recovered + penalty (the 10% candidate)")):
        _i = stage_info(_st)
        _rows.append((_lab, _i.get("size", {}).get("size_frac"), _i["summary"]))
    _md = ["# Q2: 10% recovery (P1 proxy vs the A2 bf16 teacher)", "",
           "| model | size | kl | kl_last256 | nll_gap | agree | lq </think> | lq <\\|im_end\\|> |",
           "|---|---|---|---|---|---|---|---|"]
    _f = lambda v, f=".4f": "-" if v is None else format(v, f)  # noqa: E731
    for _lab, _sz, _u in _rows:
        _md.append(f"| {_lab} | {'-' if _sz is None else f'{100 * _sz:.3f}%'} | {_f(_u.get('kl'))} | "
                   f"{_f(_u.get('kl_last256'))} | {_f(_u.get('nll_gap'))} | {_f(_u.get('agree'))} | "
                   f"{_f(_u.get('lq_think_end'), '.3f')} | {_f(_u.get('lq_im_end'), '.3f')} |")
    _fr, _lo = _rows[2][2], _rows[3][2]
    _gain = _fr["kl"] - _lo["kl"]
    _md += ["", f"LoRA r8 over row scales + norms: kl -{_gain:.4f}; an r8 int8 adapter costs ~0.034 bpw "
            f"~ +{ADAPTER_KL_COST} KL (Q1 curve) -> "
            + ("WORTH building its stored format" if _gain > ADAPTER_KL_COST else "NOT worth its bytes")]
    Path("results/fin_q2_summary.md").write_text("\n".join(_md) + "\n")
    print("\n".join(_md))
    print("\nh.u on the recovered model:", stage_info("q2_final").get("h_u"))
    return


if __name__ == "__main__":
    app.run()
