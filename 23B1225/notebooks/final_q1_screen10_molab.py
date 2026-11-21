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
    # Final phase, 10% step 1 (Q1): screen low-rate rot_ecsq recipes on A2

    **Why:** the 10% budget is 865 MB of text (9.75% after compress.py's margin = 844 MB). The
    embedding (int4, 62K kept rows) and the small kept tensors take 91 MB, so the 200 decoder linears
    get at most ~1.69 bits per weight (screened at 1.65), half of what the 20% build spends (3.52). Recovery training comes next
    and starts from the winner of this screen. Two questions:

    1. **Allocation at 1.65 bpw:** `flat` (every linear 1.65) vs `shift` (the 20% build's per-tensor
       bits minus a constant: the sweep's sensitive tensors keep their extra bits; floor 1.2).
    2. **Rate curve:** the winning allocation also at 1.50 and 1.35 bpw. The recovery adapter ships in
       the artifact (an r16 adapter in bf16 costs ~0.13 bpw), so this prices adapter size in proxy KL.

    | stage | what | time (est.) |
    |---|---|---|
    | setup | venvs, base, A2 merged (from its HF adapter), A2 teacher cache on the P1 proxy (32 traces) | ~20 min |
    | `q1_ref20` | the SHIPPED 20% (A2, b=-3) vs the A2 teacher: the scale of a working model | ~8 min |
    | `q1_c_<name>` x 4 | recipe (`tools/make_low_recipe.py`) -> compress A2 (Compression_10, no head penalty) -> offline decompress -> proxy vs the A2 teacher | ~30 min each |
    | `q1_compare` | table, paired deltas, the allocation winner and the rate curve (no artifact stored unless `UPLOAD_NAME`) | ~1 min |

    **Screen, not verdict.** Proxy KL ranked 20%-regime models; at 10% it says which starting point is
    least broken. No HMMT generation before recovery training. Builds have NO head penalty (it shifts KL
    at the penalised tokens by design, and its fit can refuse on a damaged model); the final build adds it.
    Calibration = A2's pinned SFT calibration (as the shipped 20%).

    **Restarts:** rerun everything; finished stages (`final_q1/<stage>/DONE.json`) are skipped.
    **Before running:** a cell `HF_TOKEN = "..."` (write). **Send back** what the summary cell prints.
    """)
    return


@app.cell
def _():
    # helpers + knobs
    import json
    import math
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    FORCE = set()                     # stage names to redo even if DONE on HF
    A2_RUN = "a2f153_c24k_r32_lr2e-04_cw256x2_s0"     # the shipped 20%'s fine-tune (adapter on HF)
    # A2's GPTQ / head-penalty calibration, pinned (what the shipped 20% was built with)
    CALIB_SPEC = ("hf://advay333/23B1225-cs6013-traces@2b876efb90772b41ad46f7fb075296252ebc14f2/"
                  "final_a2/calib/a2_calib_f153_c24k.jsonl")
    SUB20_REPO = "advay333/23B1225-Final-Compression20-Submission01"
    # 1.65 bpw -> ~9.55% (limit 9.75%; GPTQ lands up to ~0.015 bpw over target, so no 1.67+)
    MEAN_HI, RATE_CURVE = 1.65, (1.50, 1.35)
    FLOOR = 1.2                       # quality floor per tensor (relative error 0.60 at 1.2 bpw, 0.69 at 1.0)
    UPLOAD_NAME = None                # a candidate to store in the private train repo (None: none)
    ROUND1 = ("flat", "shift")
    SIZE_LIMIT = 0.0975               # compress.py: target 10% minus its 0.25-point margin


    def cand_name(mode, mean):
        return f"{mode}_{mean:.2f}".replace(".", "p")


    def sh(cmd, cwd=None, check=False, quiet=False, env=None):
        """Run a shell command; print output. marimo has no ! magic."""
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
        CALIB_SPEC,
        FLOOR,
        FORCE,
        MEAN_HI,
        Path,
        RATE_CURVE,
        ROUND1,
        SIZE_LIMIT,
        SUB20_REPO,
        UPLOAD_NAME,
        cand_name,
        json,
        math,
        os,
        run_logged,
        sh,
        shutil,
        sys,
        tail,
        time,
    )


@app.cell
def _(FORCE, HF_TOKEN, Path, json, os, sh, time):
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
    SUB20 = WORK / "Final" / "Compression_20" / "Submission01"
    RECIPES10 = SUB10 / "compression" / "techniques" / "gptqv2" / "recipes"
    for _f, _needle in ((WORK / "tools/make_low_recipe.py", "def assign"),
                        (SUB10 / "compress.py", "no_head_penalty"),
                        (SUB10 / "compression/utils/config.py", '"ecsq": 1.20'),
                        (RECIPES10 / "a20_ecsq_eq.json", "a20t1_rans_ecsq")):
        assert _f.exists() and _needle in _f.read_text(), f"{_f.name}: push the Q1 commit first"

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    TRAIN_REPO = "advay333/23B1225-cs6013-train"
    STAGE_DIR = "final_q1"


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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final Q1 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_info(name):
        return json.loads(Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/DONE.json",
                                               repo_type="dataset")).read_text())


    def stage_fetch(name, fname, dest):
        """A file of a final_q1 stage to `dest` (skipped if already there)."""
        return fetch(f"{STAGE_DIR}/{name}/{fname}", dest)


    def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
        return dest

    return (
        HF,
        RECIPES10,
        SUB10,
        SUB20,
        TRAIN_REPO,
        WORK,
        fetch,
        snapshot_download,
        stage_done,
        stage_fetch,
        stage_info,
        stage_push,
    )


@app.cell
def _(Path, TRAIN_REPO, fetch, os, sh, shutil, snapshot_download, sys):
    # training venv (merge, proxy) + base + the P1 proxy sequences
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
    SEQS = fetch("p1_artifacts/fin_p1_proxy_seqs.pt", "results/fin_p1_proxy_seqs.pt", TRAIN_REPO, "model")
    print("base", BASE, "| proxy seqs", SEQS)
    return BASE, SEQS, TENV, TPY, UV_ENV


@app.cell
def _(SUB10, SUB20, UV_ENV, sh):
    # the submissions' own venvs: a bare `uv sync`, as eval.sh runs it (drop the uv.lock it writes)
    def submission_python(sub):
        spy = sub / ".venv" / "bin" / "python"
        if not spy.exists():
            had_lock = (sub / "uv.lock").exists()
            sh(f"{UV_ENV} uv sync --python 3.12", cwd=sub, check=True, quiet=True)
            if not had_lock and (sub / "uv.lock").exists():
                (sub / "uv.lock").unlink()
        return str(spy)


    SPY10, SPY20 = submission_python(SUB10), submission_python(SUB20)
    return SPY10, SPY20


@app.cell
def _(
    A2_RUN,
    BASE,
    SEQS,
    TENV,
    TPY,
    TRAIN_REPO,
    WORK,
    run_logged,
    snapshot_download,
    tail,
):
    # A2 merged (bf16, from its HF adapter) and its teacher cache on the P1 proxy sequences.
    # Both are rebuilt after a wipe (~10 min) instead of stored: the private HF quota is tight.
    MERGED = WORK / "artifacts" / f"merged_{A2_RUN}"
    if not (MERGED / "config.json").exists():
        _dl = WORK / "artifacts" / "train" / "_dl"
        snapshot_download(TRAIN_REPO, allow_patterns=[f"{A2_RUN}/final/*"], local_dir=str(_dl))
        assert (_dl / A2_RUN / "final" / "trainable.safetensors").exists(), "A2 adapter not on HF"
        _r = run_logged(f"{TPY} training/merge.py --base {BASE} --trained {_dl / A2_RUN / 'final'} "
                        f"--out {MERGED} --manifest results/fin_q1_merge_a2.json", "logs/fin_q1_merge_a2.log", env=TENV)
        tail("logs/fin_q1_merge_a2.log", 8)
        assert _r["rc"] == 0, "merge failed; read logs/fin_q1_merge_a2.log"
    TEACHER = WORK / "artifacts" / "fin_q1_proxy_a2.pt"
    if not TEACHER.exists():
        _r = run_logged(f"{TPY} evaluation/proxy_kl.py base --model {MERGED} --seqs {SEQS} --out {TEACHER}",
                        "logs/fin_q1_teacher_a2.log", env=TENV)
        tail("logs/fin_q1_teacher_a2.log", 4)
        assert _r["rc"] == 0, "teacher cache failed; read logs/fin_q1_teacher_a2.log"
    print("A2 merged", MERGED, "| teacher cache", TEACHER, f"{TEACHER.stat().st_size / 2 ** 20:.0f} MiB")
    return MERGED, TEACHER


@app.cell
def _(TEACHER, TENV, TPY, run_logged, tail):
    def proxy(name, model_dir, out, log):
        """A restored model vs the A2 teacher cache (P1 proxy: kl, kl_last256, nll, termination)."""
        r = run_logged(f"{TPY} evaluation/proxy_kl.py cand --cache {TEACHER} --model {name}={model_dir} "
                       f"--out {out}", log, env=TENV)
        tail(log, 2)
        assert r["rc"] == 0, f"proxy failed; read {log}"
        return r

    return (proxy,)


@app.cell
def _(
    SPY20,
    SUB20,
    SUB20_REPO,
    WORK,
    json,
    proxy,
    run_logged,
    shutil,
    snapshot_download,
    stage_done,
    stage_push,
    tail,
):
    # stage q1_ref20: the shipped 20% (A2, b=-3, head penalty on) vs the A2 teacher = a working model's KL.
    # Its penalty adds KL at the 6 penalised tokens by design, so this is an upper reference.
    if not stage_done("q1_ref20"):
        _root = WORK / "artifacts" / "q1_ref20"
        _ck, _rs = _root / "compressed", _root / "restored"
        shutil.rmtree(_root, ignore_errors=True)
        snapshot_download(SUB20_REPO, local_dir=str(_ck))
        _log = "logs/fin_q1_ref20.log"
        _d = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {SPY20} decompress.py "
                        f"--model_name Qwen-3.5-4B --checkpoint_path {_ck} --output_path {_rs}", _log, cwd=SUB20)
        tail(_log, 4)
        assert _d["rc"] == 0, f"decompress failed; read {_log}"
        _p = proxy("ref20", _rs, "results/fin_q1_proxy_ref20.json", _log)
        _size = json.loads((_ck / "compression_config.json").read_text())["size"]
        shutil.rmtree(_root, ignore_errors=True)
        stage_push("q1_ref20", ["results/fin_q1_proxy_ref20.json", _log],
                   {"size": _size, "decompress_min": _d["minutes"], "proxy_min": _p["minutes"]})
    else:
        print("q1_ref20: done on HF, skipped")
    ref_done = True
    return (ref_done,)


@app.cell
def _(
    CALIB_SPEC,
    FLOOR,
    MERGED,
    Path,
    RECIPES10,
    SIZE_LIMIT,
    SPY10,
    SUB10,
    TENV,
    TPY,
    WORK,
    json,
    math,
    proxy,
    ref_done,
    run_logged,
    sh,
    shutil,
    stage_done,
    stage_push,
    tail,
):
    # one candidate = stage q1_c_<name>: recipe -> compress A2 -> checks -> offline decompress -> proxy
    assert ref_done


    def cand_paths(name):
        root = WORK / "artifacts" / f"q1_{name}"
        return {"root": root, "ck": root / "compressed", "restored": root / "restored",
                "recipe": RECIPES10 / f"a10_q1_{name}.json", "cfg": Path(f"results/fin_q1_{name}_tech.json"),
                "clog": f"logs/fin_q1_{name}_compress.log", "log": f"logs/fin_q1_{name}.log",
                "proxy": f"results/fin_q1_proxy_{name}.json", "meta": f"results/fin_q1_{name}_meta.json"}


    def linear_bpw(meta):
        """Numel-weighted stored bpw of the rot_ecsq entries (what the recipe asked for, as built)."""
        ents = {k: e for k, e in meta["entries"].items() if e["codec"] == "rot_ecsq"}
        per = meta.get("diagnostics", {}).get("per_tensor", {})
        num = {k: math.prod(e["params"]["shape"]) for k, e in ents.items()}
        got = {k: per[k]["ecsq"]["bpw"] for k in ents if "ecsq" in per.get(k, {})}
        n = sum(num[k] for k in got) or 1
        return {"n": len(ents), "with_diag": len(got), "mean": round(sum(got[k] * num[k] for k in got) / n, 4)}


    def run_candidate(mode, mean, name):
        """Build, check and score one recipe; push its stage. Keeps the compressed artifact locally."""
        st = f"q1_c_{name}"
        p = cand_paths(name)
        if stage_done(st):
            print(f"{st}: done on HF, skipped")
            return
        sh(f"{TPY} tools/make_low_recipe.py --base_recipe {RECIPES10 / 'a20_ecsq_eq.json'} --mode {mode} "
           f"--mean {mean} --floor {FLOOR} --name a10_q1_{name} --out {p['recipe']}", check=True)
        tech = json.loads((SUB10 / "compression/techniques/gptqv2/default_config.json").read_text())
        tech.update(recipe=str(p["recipe"].resolve()), calibration=CALIB_SPEC, use_awq=False)
        p["cfg"].write_text(json.dumps(tech, indent=1))
        if not (p["ck"] / "compression_config.json").exists():
            shutil.rmtree(p["root"], ignore_errors=True)
            p["root"].mkdir(parents=True)
            r = run_logged(f"{SPY10} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path {MERGED} "
                           f"--output_path {p['ck']} --technique_config {(WORK / p['cfg']).resolve()} "
                           f"--no_head_penalty", p["clog"], cwd=SUB10, env=TENV)
            if r["rc"] != 0:
                tail(p["clog"], 60)
            assert r["rc"] == 0, f"compress failed; read {p['clog']}"
            compress_min = r["minutes"]
        else:
            compress_min = None
        sh(f"grep -E 'ecsq|WARNING' {p['clog']} | tail -4; grep -E '^\\[size\\]|post-save' {p['clog']} | tail -2")
        meta = json.loads((p["ck"] / "compression_config.json").read_text())
        cfg = meta["technique"]["config"]
        assert meta["size"]["size_frac"] < SIZE_LIMIT, meta["size"]
        assert cfg["calibration"] == CALIB_SPEC and "head_penalty" not in meta, "wrong calibration or a penalty"
        lb = linear_bpw(meta)
        assert lb["n"] == 200 and abs(lb["mean"] - mean) < 0.03, f"linears off target: {lb} vs {mean}"
        rel = meta["validation"]["rel_error_by_label"].get("ecsq")
        slim = {k: v for k, v in meta.items() if k not in ("entries",)}
        Path(p["meta"]).write_text(json.dumps(slim, indent=1))
        shutil.rmtree(p["restored"], ignore_errors=True)
        d = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {SPY10} decompress.py "
                       f"--model_name Qwen-3.5-4B --checkpoint_path {p['ck']} --output_path {p['restored']}",
                       p["log"], cwd=SUB10)
        tail(p["log"], 3)
        assert d["rc"] == 0, f"decompress failed; read {p['log']}"
        q = proxy(name, p["restored"], p["proxy"], p["log"])
        shutil.rmtree(p["restored"], ignore_errors=True)       # ~9 GB; the compressed artifact stays
        stage_push(st, [p["proxy"], p["meta"], str(p["recipe"]), str(p["cfg"]), p["clog"], p["log"]],
                   {"mode": mode, "mean_target": mean, "linear_bpw": lb, "size": meta["size"],
                    "ecsq_rel_error": rel, "compress_min": compress_min, "decompress_min": d["minutes"],
                    "proxy_min": q["minutes"]})

    return cand_paths, run_candidate


@app.cell
def _(MEAN_HI, ROUND1, cand_name, run_candidate):
    # round 1: the allocation question at MEAN_HI bpw
    for _m in ROUND1:
        run_candidate(_m, MEAN_HI, cand_name(_m, MEAN_HI))
    round1_done = True
    return (round1_done,)


@app.cell
def _(MEAN_HI, ROUND1, cand_name, fetch, json, math, round1_done):
    # the round-1 pick: lower mean per-trace kl_last256 (the P0.4 best HMMT predictor), paired
    assert round1_done


    def proxy_of(name):
        f = fetch(f"final_q1/q1_c_{name}/fin_q1_proxy_{name}.json", f"results/fin_q1_proxy_{name}.json")
        return json.loads(f.read_text())["models"][name]


    def paired(a, b, key):
        """Per-trace b - a on `key`, over traces both have."""
        common = sorted(set(a["per_trace"]) & set(b["per_trace"]))
        prs = [(a["per_trace"][k].get(key), b["per_trace"][k].get(key)) for k in common]
        prs = [(x, y) for x, y in prs if x is not None and y is not None]
        d = [y - x for x, y in prs]
        if not d:
            return None
        mu = sum(d) / len(d)
        sd = math.sqrt(sum((v - mu) ** 2 for v in d) / max(len(d) - 1, 1))
        return {"n": len(d), "a": sum(x for x, _ in prs) / len(d), "b": sum(y for _, y in prs) / len(d),
                "delta": mu, "se": sd / math.sqrt(len(d)), "b_lower": sum(v < 0 for v in d)}


    _a, _b = (proxy_of(cand_name(m, MEAN_HI)) for m in ROUND1)
    R1 = {k: paired(_a, _b, k) for k in ("kl", "kl_last256", "nll", "lq_think_end", "lq_im_end")}
    WIN_MODE = ROUND1[1] if R1["kl_last256"]["delta"] < 0 else ROUND1[0]
    print(f"round 1: {ROUND1[1]} - {ROUND1[0]} kl_last256 {R1['kl_last256']['delta']:+.5f} "
          f"+/- {R1['kl_last256']['se']:.5f} ({R1['kl_last256']['b_lower']}/{R1['kl_last256']['n']} traces lower); "
          f"kl {R1['kl']['delta']:+.5f} +/- {R1['kl']['se']:.5f}  -> rate curve with '{WIN_MODE}'")
    return R1, WIN_MODE, paired, proxy_of


@app.cell
def _(RATE_CURVE, WIN_MODE, cand_name, run_candidate):
    # round 2: the winning allocation at lower rates (room for the recovery adapter)
    for _r in RATE_CURVE:
        run_candidate(WIN_MODE, _r, cand_name(WIN_MODE, _r))
    round2_done = True
    return (round2_done,)


@app.cell
def _(
    HF,
    MEAN_HI,
    Path,
    R1,
    RATE_CURVE,
    ROUND1,
    TRAIN_REPO,
    UPLOAD_NAME,
    WIN_MODE,
    cand_name,
    cand_paths,
    fetch,
    json,
    paired,
    proxy_of,
    round2_done,
    stage_done,
    stage_info,
    stage_push,
):
    # stage q1_compare: one table, paired deltas, the allocation winner, the rate curve
    assert round2_done
    NAMES = [cand_name(m, MEAN_HI) for m in ROUND1] + [cand_name(WIN_MODE, r) for r in RATE_CURVE]
    PICK = cand_name(WIN_MODE, MEAN_HI)
    if not stage_done("q1_compare"):
        _ref = json.loads(fetch("final_q1/q1_ref20/fin_q1_proxy_ref20.json",
                                "results/fin_q1_proxy_ref20.json").read_text())["models"]["ref20"]
        _rows = {"ref20 (shipped 20%, penalty on)": (_ref, stage_info("q1_ref20")["size"]["size_frac"], None)}
        for _n in NAMES:
            _i = stage_info(f"q1_c_{_n}")
            _rows[_n] = (proxy_of(_n), _i["size"]["size_frac"], _i["linear_bpw"]["mean"])
        _md = ["# Q1: low-rate rot_ecsq recipes on A2 (10%), P1 proxy vs the A2 bf16 teacher", "",
               "No head penalty on the candidates; calibration = A2's (pinned). Token-weighted kl / nll_gap / "
               "agree; trace means for kl_last256 and the termination log-probs.", "",
               "| model | size | linear bpw | kl | kl_last256 | nll_gap | agree | lq </think> | lq <\\|im_end\\|> |",
               "|---|---|---|---|---|---|---|---|---|"]
        _f = lambda v, f=".4f": "-" if v is None else format(v, f)  # noqa: E731
        for _n, (_p, _s, _b) in _rows.items():
            _u = _p["summary"]
            _md.append(f"| {_n} | {100 * _s:.3f}% | {_f(_b, '.3f')} | {_f(_u['kl'])} | {_f(_u['kl_last256'])} | "
                       f"{_f(_u['nll_gap'])} | {_f(_u['agree'])} | {_f(_u['lq_think_end'], '.3f')} | "
                       f"{_f(_u['lq_im_end'], '.3f')} |")
        _md += ["", f"## Allocation at {MEAN_HI} bpw: {ROUND1[1]} - {ROUND1[0]} (paired per trace)", "",
                "| metric | " + ROUND1[0] + " | " + ROUND1[1] + " | delta +/- se | traces lower |", "|---|---|---|---|---|"]
        for _k, _v in R1.items():
            if _v:
                _md.append(f"| {_k} | {_v['a']:.5f} | {_v['b']:.5f} | {_v['delta']:+.5f} +/- {_v['se']:.5f} | "
                           f"{_v['b_lower']}/{_v['n']} |")
        _md += ["", f"## Rate curve ({WIN_MODE}), paired vs {PICK}", "",
                "| candidate | kl delta +/- se | kl_last256 delta +/- se |", "|---|---|---|"]
        _curve = {}
        for _r in RATE_CURVE:
            _n = cand_name(WIN_MODE, _r)
            _c = {k: paired(proxy_of(PICK), proxy_of(_n), k) for k in ("kl", "kl_last256")}
            _curve[_n] = _c
            _md.append(f"| {_n} | {_c['kl']['delta']:+.5f} +/- {_c['kl']['se']:.5f} | "
                       f"{_c['kl_last256']['delta']:+.5f} +/- {_c['kl_last256']['se']:.5f} |")
        _md += ["", f"**Allocation winner: {WIN_MODE}.** The base rate for recovery training is chosen once the "
                f"adapter's size is fixed (it ships inside the 9.75%): {PICK} leaves no room for one, so the "
                "curve above prices the bpw an adapter would take."]
        # artifacts are NOT stored by default (private quota; a rebuild from the pushed recipe is ~25 min)
        _art_ok = None
        if UPLOAD_NAME:
            _ck = cand_paths(UPLOAD_NAME)["ck"]
            try:
                if (_ck / "compression_config.json").exists() and \
                        not HF.file_exists(TRAIN_REPO, f"q1_artifacts/{UPLOAD_NAME}/compression_config.json"):
                    HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(_ck),
                                     path_in_repo=f"q1_artifacts/{UPLOAD_NAME}",
                                     commit_message=f"Q1 10% candidate {UPLOAD_NAME} (compressed, no head penalty)")
                _art_ok = HF.file_exists(TRAIN_REPO, f"q1_artifacts/{UPLOAD_NAME}/compression_config.json")
            except Exception as _e:  # noqa: BLE001 - a quota error must not lose the table
                print(f"artifact upload failed: {type(_e).__name__}: {_e}")
                _art_ok = False
            _md.append(f"Artifact {UPLOAD_NAME} -> {TRAIN_REPO}/q1_artifacts/: "
                       + ("stored" if _art_ok else "NOT stored (local copy lost or upload failed; rebuild it)"))
        Path("results/fin_q1_compare.md").write_text("\n".join(_md) + "\n")
        Path("results/fin_q1_compare.json").write_text(json.dumps(
            {"win_mode": WIN_MODE, "top": PICK, "round1": R1, "curve": _curve, "names": NAMES,
             "artifact": UPLOAD_NAME, "artifact_uploaded": _art_ok}, indent=1))
        stage_push("q1_compare", ["results/fin_q1_compare.md", "results/fin_q1_compare.json"],
                   {"win_mode": WIN_MODE, "top": PICK, "artifact": UPLOAD_NAME, "artifact_uploaded": _art_ok})
    else:
        print("q1_compare: done on HF, skipped")
    compare_done = True
    return (compare_done,)


@app.cell
def _(compare_done, stage_fetch):
    # summary - SEND BACK what this prints
    assert compare_done
    print(stage_fetch("q1_compare", "fin_q1_compare.md", "results/fin_q1_compare.md").read_text())
    return


if __name__ == "__main__":
    app.run()
