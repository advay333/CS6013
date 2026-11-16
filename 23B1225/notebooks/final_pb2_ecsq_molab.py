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
    # Final phase, Phase 2 step 2: the new codec (rot_ecsq) vs W08 S02

    **Why.** E3 measured, tensor by tensor, that a Hadamard rotation + per-row-step entropy-coded
    scalar quantisation has 0.30-0.72x the Hessian-weighted error of our GPTQ int g128 codes at the
    same entropy-coded bits. Tensor-local error is not model KL, and E3's baseline was plain GPTQ,
    not GPTQv2 + AWQ (what W08 S02 ships). This run is the whole-model check:

    * **W08 S02** (20%, 19.200%) vs **the same build with every decoder linear re-coded as rot_ecsq**
      at exactly the bytes W08 S02 spent on that tensor (recipe `a20_ecsq_eq.json`, made by
      `tools/make_ecsq_recipe.py` from W08 S02's own artifact; embedding + kept tensors unchanged);
    * scored by teacher-forced KL against base on the P1 HMMT proxy traces (kl, kl_last256,
      log q(`</think>`)) - the same proxy E6/E7 used.

    Codec: `Final/Compression_20/Submission01/{compression,decompression}/codecs/rot_ecsq.py`;
    kernel `gptqv2.gptqv2_ecsq`; driver `sequential.ecsq_candidates`; tests `tests/test_rot_ecsq.py`.

    | stage | what | time |
    |---|---|---|
    | `b2_w08s02_proxy` | restore W08 S02 as the graders would, proxy KL | ~20 min |
    | `b2_ecsq_eq` | compress (GPU, submission's bare venv like W08 S02; artifact -> private repo `b2_artifacts/ecsq_eq/` at once, reused on rerun), decompress (timed), proxy KL | ~1.5-2 h |
    | `b2_compare` | paired per-trace comparison | ~1 min |

    Stages live in the HF dataset dir `final_b2/<stage>/` with a `DONE.json`; a done stage is skipped
    (add its name to `FORCE` to redo it). Cells run in order through the `*_done` flags.

    **Before running:** add a cell `HF_TOKEN = "..."` (write access) - never put it in this file.
    **Send back** what the last cell (summary) prints.
    """)
    return


@app.cell
def _():
    # helpers + stages
    import json
    import os
    import shutil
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
    return FORCE, Path, json, os, run_logged, sh, shutil, sys, tail, time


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
    ECSQ_CFG = "compression/techniques/gptqv2/ecsq_eq_config.json"
    for _f in (SUB / "compression/codecs/rot_ecsq.py", SUB / "decompression/codecs/rot_ecsq.py",
               SUB / ECSQ_CFG, SUB / "compression/techniques/gptqv2/recipes/a20_ecsq_eq.json",
               WORK / "tools/make_ecsq_recipe.py"):
        assert _f.exists(), f"{_f} missing - push the Phase 2 step 2 commit first"

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    TRAIN_REPO = "advay333/23B1225-cs6013-train"
    STAGE_DIR = "final_b2"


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
        HF.create_commit(TRACES_REPO, ops, repo_type="dataset", commit_message=f"final B2 stage {name}")
        print(f"[stage] {name}: pushed {len(ops) - 1} files + DONE.json" + (f"; MISSING {missing}" if missing else ""))


    def stage_fetch(name, fname):
        return Path(hf_hub_download(TRACES_REPO, f"{STAGE_DIR}/{name}/{fname}", repo_type="dataset"))


    def fetch(repo_path, dest, repo=TRACES_REPO, repo_type="dataset"):
        """A file from HF to a local path (skipped if already there)."""
        dest = Path(dest)
        if not dest.exists():
            dest.write_bytes(Path(hf_hub_download(repo, repo_path, repo_type=repo_type)).read_bytes())
        return dest


    STAGES = ["b2_w08s02_proxy", "b2_ecsq_eq", "b2_compare"]
    print({s: ("DONE" if stage_done(s) else "todo") for s in STAGES})
    return (
        ECSQ_CFG,
        HF,
        REPO,
        STAGES,
        STAGE_DIR,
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
    # training venv + base + proxy cache
    UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
              "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q -U uv")
    TV = Path.home() / "venv_train"
    TPY = str(TV / "bin" / "python")
    if not Path(TPY).exists():
        sh(f"{UV_ENV} uv venv --python 3.12 {TV}", check=True)
        sh(f"{UV_ENV} uv pip install --python {TPY} --index-strategy unsafe-best-match "
           "--extra-index-url https://download.pytorch.org/whl/cu129 torch==2.11.0 "
           "transformers==5.16.1 accelerate==1.14.0 safetensors==0.8.0 huggingface-hub==1.29.0 "
           "tokenizers==0.23.1 numpy==2.2.6 pyyaml einops", check=True, quiet=True)
        sh(f"{UV_ENV} uv pip install --python {TPY} --no-deps fla-core flash-linear-attention", quiet=True)
    sh(f"{TPY} -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"")
    TENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    BASE = snapshot_download("Qwen/Qwen3.5-4B")
    CACHE = fetch("p1_artifacts/fin_p1_proxy_base.pt", "artifacts/fin_p1_proxy_base.pt", TRAIN_REPO, "model")
    print("base", BASE, "| proxy cache", CACHE, f"{CACHE.stat().st_size / 2 ** 20:.0f} MiB")


    def proxy(name, model_dir, out, log):
        r = run_logged(f"{TPY} evaluation/proxy_kl.py cand --cache {CACHE} --model {name}={model_dir} "
                       f"--out {out}", log, env=TENV)
        tail(log, 3)
        assert r["rc"] == 0, f"proxy failed; read {log}"
        return r

    return BASE, TENV, TPY, UV_ENV, proxy


@app.cell
def _(
    REPO,
    UV_ENV,
    WORK,
    proxy,
    run_logged,
    sh,
    snapshot_download,
    stage_done,
    stage_push,
    tail,
):
    # stage b2_w08s02_proxy
    W08_ROOT = WORK / "artifacts" / "b2_w08s02"
    W08_CK = W08_ROOT / "compressed"


    def restore_w08s02():
        """W08 S02 restored exactly as the graders would (its own uv venv, offline decompress)."""
        gh = "23B1225/Week08/Compression_20/Submission02"
        restored = W08_ROOT / "restored"
        if (restored / "config.json").exists():
            return restored
        sh(f"rm -rf {W08_ROOT}")
        W08_ROOT.mkdir(parents=True)
        sh(f"git archive origin/main {gh} | tar -x -C {W08_ROOT}", cwd=REPO, check=True)
        sub = W08_ROOT / gh
        snapshot_download("advay333/23B1225-Week08-Compression20-Submission02", local_dir=str(W08_CK))
        assert run_logged(f"{UV_ENV} bash -lc 'cd \"{sub}\" && uv sync'", "logs/fin_b2_uv_sync.log")["rc"] == 0
        r = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1 "
                       f"{sub / '.venv' / 'bin' / 'python'} decompress.py --model_name Qwen-3.5-4B "
                       f"--checkpoint_path {W08_CK} --output_path {restored}", "logs/fin_b2_w08s02.log", cwd=sub)
        tail("logs/fin_b2_w08s02.log", 5)
        assert r["rc"] == 0, "decompress failed; read logs/fin_b2_w08s02.log"
        return restored


    if not stage_done("b2_w08s02_proxy"):
        _r = proxy("w08s02", restore_w08s02(), "results/fin_b2_proxy_w08s02.json", "logs/fin_b2_w08s02.log")
        stage_push("b2_w08s02_proxy", ["results/fin_b2_proxy_w08s02.json", "logs/fin_b2_w08s02.log"],
                   {"minutes": _r["minutes"]})
    else:
        print("b2_w08s02_proxy: done on HF, skipped")
    w08_done = True
    return W08_CK, w08_done


@app.cell
def _(
    BASE,
    ECSQ_CFG,
    HF,
    Path,
    SUB,
    TENV,
    TPY,
    TRAIN_REPO,
    UV_ENV,
    W08_CK,
    WORK,
    fetch,
    json,
    os,
    proxy,
    run_logged,
    sh,
    shutil,
    snapshot_download,
    stage_done,
    stage_push,
    tail,
    w08_done,
):
    # stage b2_ecsq_eq
    # Compress + decompress run in the submission's BARE `uv sync` venv (no fla), as W08 S02 was
    # built (week07_run3e), so the A/B differs in the code only. The proxy uses the training venv.
    # A finished compress is uploaded at once (private repo b2_artifacts/ecsq_eq/) and REUSED on a
    # rerun (local first, then HF), so a decompress/proxy failure never costs the GPU build again.
    assert w08_done
    _art = "b2_artifacts/ecsq_eq"
    if not stage_done("b2_ecsq_eq"):
        if not (W08_CK / "compression_config.json").exists():
            snapshot_download("advay333/23B1225-Week08-Compression20-Submission02", local_dir=str(W08_CK))
        # The committed recipe must be what make_ecsq_recipe.py makes from W08 S02's artifact.
        _rec = SUB / "compression/techniques/gptqv2/recipes"
        sh(f"{TPY} tools/make_ecsq_recipe.py --base_recipe {_rec}/a20t1_rans.json "
           f"--meta {W08_CK}/compression_config.json --weights {W08_CK}/model.safetensors "
           f"--out results/fin_b2_recipe_check.json", check=True)
        _a = json.loads((_rec / "a20_ecsq_eq.json").read_text())
        _b = json.loads(Path("results/fin_b2_recipe_check.json").read_text())
        assert _a["rules"] == _b["rules"], "committed a20_ecsq_eq.json differs from W08 S02's artifact"

        # The submission's own venv: a bare uv sync, as eval.sh runs it (drop the uv.lock it writes).
        _had_lock = (SUB / "uv.lock").exists()
        sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True, quiet=True)
        if not _had_lock and (SUB / "uv.lock").exists():
            (SUB / "uv.lock").unlink()
        _spy = str(SUB / ".venv" / "bin" / "python")

        _root = WORK / "artifacts" / "b2_ecsq_eq"
        _ck, _out = _root / "compressed", _root / "restored"
        _clog, _log = "logs/fin_b2_ecsq_eq_compress.log", "logs/fin_b2_ecsq_eq.log"
        _rc = {"minutes": None, "reused": True}
        if not (_ck / "compression_config.json").exists() and \
                HF.file_exists(TRAIN_REPO, f"{_art}/compression_config.json"):
            _dl = _root / "dl"
            snapshot_download(TRAIN_REPO, allow_patterns=[f"{_art}/*"], local_dir=str(_dl),
                              token=os.environ["HF_TOKEN"])
            shutil.rmtree(_ck, ignore_errors=True)
            shutil.move(str(_dl / _art), str(_ck))
            shutil.rmtree(_dl, ignore_errors=True)
            print("compressed artifact reused from HF")
        if not (_ck / "compression_config.json").exists():
            shutil.rmtree(_ck, ignore_errors=True)
            _rc = run_logged(f"{_spy} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path {BASE} "
                             f"--output_path {_ck} --technique_config {ECSQ_CFG}", _clog, cwd=SUB, env=TENV)
            if _rc["rc"] != 0:
                tail(_clog, 60)
            assert _rc["rc"] == 0, f"compress failed; read {_clog}"
            HF.upload_folder(repo_id=TRAIN_REPO, folder_path=str(_ck), path_in_repo=_art,
                             commit_message="B2 rot_ecsq equal-bytes build (compressed artifact)")
            HF.upload_file(path_or_fileobj=_clog, path_in_repo=f"b2_artifacts/{Path(_clog).name}",
                           repo_id=TRAIN_REPO, commit_message="B2 compress log")
        elif not Path(_clog).exists() and HF.file_exists(TRAIN_REPO, f"b2_artifacts/{Path(_clog).name}"):
            fetch(f"b2_artifacts/{Path(_clog).name}", _clog, TRAIN_REPO, "model")
        if Path(_clog).exists():
            sh(f"grep -E 'ecsq total|WARNING' {_clog} | tail -6; grep -E '^\\[size\\]|post-save' {_clog} | tail -3")

        _meta = json.loads((_ck / "compression_config.json").read_text())
        _w8 = json.loads((W08_CK / "compression_config.json").read_text())
        print("size ecsq:", _meta["size"], "\nsize W08 S02:", _w8["size"])
        # A/B hygiene: same calibration data and kernel knobs; only the code (and AWQ) differ.
        _ka, _kb = _meta["technique"]["config"], _w8["technique"]["config"]
        for _k in ("calibration", "calib_batches", "calib_tokens", "alpha", "percdamp", "blocksize", "use_awq"):
            print(f"  {_k:<14} ecsq {_ka.get(_k)!r:<40} W08 S02 {_kb.get(_k)!r}")
        assert all(_ka.get(_k) == _kb.get(_k) for _k in ("calibration", "calib_tokens", "alpha")), \
            "calibration / alpha differ between the two builds - not an A/B of the code"

        shutil.rmtree(_out, ignore_errors=True)
        _rd = run_logged(f"env -u PYTHONHOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {_spy} decompress.py "
                         f"--model_name Qwen-3.5-4B --checkpoint_path {_ck} --output_path {_out}", _log, cwd=SUB)
        if _rd["rc"] != 0:
            tail(_log, 60)
        assert _rd["rc"] == 0, f"decompress failed; read {_log}"
        print(f"decompress {_rd['minutes']} min (W08 S02's: see logs/fin_b2_w08s02.log)")
        _rp = proxy("ecsq_eq", _out, "results/fin_b2_proxy_ecsq_eq.json", _log)
        shutil.copy(_ck / "compression_config.json", "results/fin_b2_ecsq_eq_meta.json")
        stage_push("b2_ecsq_eq", ["results/fin_b2_proxy_ecsq_eq.json", "results/fin_b2_ecsq_eq_meta.json",
                                  _clog, _log],
                   {"compress_min": _rc["minutes"], "decompress_min": _rd["minutes"], "proxy_min": _rp["minutes"],
                    "size": _meta["size"], "w08s02_size": _w8["size"], "artifact": f"{TRAIN_REPO}/{_art}"})
    else:
        print("b2_ecsq_eq: done on HF, skipped")
    ecsq_done = True
    return (ecsq_done,)


@app.cell
def _(
    Path,
    STAGE_DIR,
    ecsq_done,
    fetch,
    json,
    stage_done,
    stage_fetch,
    stage_push,
):
    # stage b2_compare
    import math

    assert ecsq_done


    def paired(a, b, key):
        """Per-trace b vs a on `key` (lower is better for KL; higher for log q)."""
        common = sorted(set(a["per_trace"]) & set(b["per_trace"]))
        pairs = [(a["per_trace"][k].get(key), b["per_trace"][k].get(key)) for k in common]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        d = [y - x for x, y in pairs]
        n = len(d)
        if n == 0:
            return None
        mean = sum(d) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in d) / max(n - 1, 1))
        return {"n": n, "a": sum(x for x, _ in pairs) / n, "b": sum(y for _, y in pairs) / n,
                "delta": mean, "se": sd / math.sqrt(n), "b_lower": sum(v < 0 for v in d)}


    if not stage_done("b2_compare"):
        _A = json.loads(fetch(f"{STAGE_DIR}/b2_w08s02_proxy/fin_b2_proxy_w08s02.json",
                              "results/fin_b2_proxy_w08s02.json").read_text())["models"]["w08s02"]
        _B = json.loads(fetch(f"{STAGE_DIR}/b2_ecsq_eq/fin_b2_proxy_ecsq_eq.json",
                              "results/fin_b2_proxy_ecsq_eq.json").read_text())["models"]["ecsq_eq"]
        _done = json.loads(stage_fetch("b2_ecsq_eq", "DONE.json").read_text())
        _lines = ["# B2: rot_ecsq (equal bytes per tensor) vs W08 S02, P1 HMMT proxy", "",
                  "W08 S02 = GPTQv2 + AWQ int3/int4 g128; ecsq_eq = GPTQv2 + rotation + ECSQ, no AWQ. "
                  "E3's 0.3-0.7x tensor error was measured against plain GPTQ.", "",
                  f"size: ecsq {_done['size']}  |  W08 S02 {_done['w08s02_size']}",
                  f"compress {_done['compress_min']} min, decompress {_done['decompress_min']} min", "",
                  "| metric | W08 S02 | ecsq_eq | delta (ecsq - W08) +/- se | traces where ecsq lower |",
                  "|---|---|---|---|---|"]
        _cmp = {}
        for _k in ("kl", "kl_last256", "nll", "lq_think_end", "lq_im_end"):
            _p = paired(_A, _B, _k)
            _cmp[_k] = _p
            if _p is None:
                _lines.append(f"| {_k} | - | - | no trace has it | - |")
                continue
            _lines.append(f"| {_k} | {_p['a']:.5f} | {_p['b']:.5f} | {_p['delta']:+.5f} +/- {_p['se']:.5f} "
                          f"| {_p['b_lower']}/{_p['n']} |")
        _lines += ["", "summaries (token-weighted):", "", "```",
                   "w08s02  " + json.dumps(_A["summary"]), "ecsq_eq " + json.dumps(_B["summary"]), "```"]
        Path("results/fin_b2_compare.md").write_text("\n".join(_lines) + "\n")
        Path("results/fin_b2_compare.json").write_text(json.dumps(_cmp, indent=1) + "\n")
        stage_push("b2_compare", ["results/fin_b2_compare.md", "results/fin_b2_compare.json"], {})
    else:
        print("b2_compare: done on HF, skipped")
    compare_done = True
    return (compare_done,)


@app.cell
def _(STAGES, compare_done, stage_done, stage_fetch):
    # summary - SEND BACK what this prints
    assert compare_done
    for _s in STAGES:
        print(_s, "DONE" if stage_done(_s) else "NOT DONE")
    if stage_done("b2_compare"):
        print(stage_fetch("b2_compare", "fin_b2_compare.md").read_text())
    if stage_done("b2_ecsq_eq"):
        _log = stage_fetch("b2_ecsq_eq", "fin_b2_ecsq_eq_compress.log").read_text(errors="replace").splitlines()
        print("\n".join(_l[:200] for _l in _log if "ecsq total" in _l or "WARNING" in _l)[-2000:])
        print("\n".join(_l[:200] for _l in _log if _l.startswith("[size]") or "post-save" in _l))
    # Everything is on HF (final_b2/<stage>/, artifact in the private repo). Nothing to commit from MoLab.
    return


if __name__ == "__main__":
    app.run()
