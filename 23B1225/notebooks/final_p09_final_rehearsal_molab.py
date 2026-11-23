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
    # Final phase, P0.9: both submissions through the graders' FINAL scripts, on HMMT November 2026

    **Why:** the last rehearsals (P0.7 / P0.8) ran the graders' older single-script `eval.sh`
    (apd10 `31e1a8d`). The final evaluation uses the two-phase scripts in
    `lavinianongbri/cs6013` `CS6013Fall_ProjectEvalFinalScript` (`ad04e90`, 2026-11-23): phase 1
    fetches (sparse GitHub clone, `hf download`, size, vision zeroing, the submission's own bare
    `uv sync`, CUDA-13 guard); phase 2 decompresses offline, serves with vLLM from a "conda" env and
    runs `evaluation/run_eval.py`. This notebook runs **those two scripts unmodified**, with both of our
    submissions as two rows of one CSV, on 28 HMMT November 2026 problems no build of ours ever saw.

    | cell | what | time (est.) |
    |---|---|---|
    | checks | GitHub `origin/main` has both folders; both HF repos public at the submitted commits | 1 min |
    | grader setup | clone `ad04e90`; add what the folder needs but does not ship (below) | 2 min |
    | phase 1 | `phase1_fetch.sh` for both rows (course venv, clone, download, measure, uv sync) | ~20 min |
    | dataset | `data/pools/final/hmmt_nov_2026.jsonl` -> the graders' dataset format; every gold answer must self-match under their matcher | 1 min |
    | phase 2 | `phase2_eval.sh` for both rows: offline decompress, vLLM, 28 problems x 1 sample (seed 42) | ~70 min |
    | summary | scores, size, parse, length, "Wait" rate; logs + outputs to HF `final_p09/` | 1 min |

    **What the final folder does not ship, and what stands in for it** (no script is edited):
    * `pyproject.toml` for the course venv: its `uv.lock` is apd10 `31e1a8d`'s project (vllm 0.22.0+cu129,
      torch 2.11 cu129, extra `cuda129`), so that `pyproject.toml` is copied next to it;
    * `evaluation/run_eval.py`: the repo's top-level one is a GPQA sample; the math one from apd10
      `31e1a8d` (same CLI: `--config --dataset --port --limit --max-new-tokens --max-concurrency`;
      the eval config is byte-identical) is copied in;
    * conda: a two-line `conda.sh` whose `conda activate <path>` sources `<path>/bin/activate`; both
      "conda envs" are the course venv. No Slurm: `eval.sh` only submits phase 2 as a job.
    * `LIMIT=28`: the Final scripts treat 0 as "no limit", but this `run_eval.py` would select 0 problems.

    **Expectations:** a pipeline check, not a score estimate: 28 problems x 1 sample is about +/-9
    points for the 20%; the 10% will land on 0-3 correct.

    **Before running:** cells `HF_TOKEN = "..."`, `GITHUB_USERNAME = "..."`, `GITHUB_TOKEN = "..."`.
    Run it AFTER the last push of both folders. **Send back** what the summary cell prints.
    """)
    return


@app.cell
def _():
    # helpers + knobs
    import csv
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    ROLL, LABEL, SUBN, GH_USER, BRANCH = "23B1225", "Final", "Submission01", "advay333", "main"
    TARGETS = ("20", "10")
    # the submitted checkpoints (HF commit ids); the run stops if either repo moved
    EXPECT_SHA = {"20": "3a1d0ca2ec659f9c26a60927ace9453844b27a10",
                  "10": "388c84bc6acb9072abd9a3dfa1ceb1bf39b7e437"}
    GRADER_URL, GRADER_REV = "https://github.com/lavinianongbri/cs6013.git", "ad04e90"
    APD10_URL, APD10_REV = "https://github.com/apd10/CS6013Fall_ProjectEval.git", "31e1a8d"
    POOL = "data/pools/final/hmmt_nov_2026.jsonl"
    N_PROBLEMS = 28
    TAG, STAGE_DIR = "p09_final_hmmt_nov26", "final_p09"
    PEN_TOKENS = ("Wait", " Wait", " wait")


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
        with open(log, "w") as f:
            p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                               stdout=f, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        print(f"(exit {p.returncode}, {mins:.1f} min)")
        return {"rc": p.returncode, "minutes": round(mins, 2)}


    def tail(log, n=40):
        for l in open(log, errors="replace").read().splitlines()[-n:]:
            print(l[:220])


    def kill_vllm():
        sh("pkill -f 'vllm.entrypoints' || true; pkill -f 'VLLM::EngineCore' || true", quiet=True)
        time.sleep(5)


    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    sh("free -g | head -2; df -h $HOME | tail -1")
    return (
        APD10_REV,
        APD10_URL,
        BRANCH,
        EXPECT_SHA,
        GH_USER,
        GRADER_REV,
        GRADER_URL,
        LABEL,
        N_PROBLEMS,
        PEN_TOKENS,
        POOL,
        Path,
        ROLL,
        STAGE_DIR,
        SUBN,
        TAG,
        TARGETS,
        csv,
        json,
        kill_vllm,
        os,
        run_logged,
        sh,
        shutil,
        tail,
    )


@app.cell
def _(
    BRANCH,
    EXPECT_SHA,
    HF_TOKEN,
    LABEL,
    POOL,
    Path,
    ROLL,
    SUBN,
    TARGETS,
    json,
    os,
    sh,
):
    # checks: what the graders will fetch is what we submitted
    REPO = Path.home() / "CS6013"
    if REPO.exists():
        sh("git fetch -q origin && git checkout -q main && git pull -q", cwd=REPO)
    else:
        sh(f"git clone https://github.com/advay333/CS6013.git {REPO}", check=True)
    WORK = REPO / "23B1225"
    os.chdir(WORK)
    for _d in ("logs", "results"):
        os.makedirs(_d, exist_ok=True)
    GH_COMMIT = sh(f"git rev-parse origin/{BRANCH}", cwd=REPO, quiet=True).strip().splitlines()[-1]
    print("GitHub origin/main:", GH_COMMIT)
    for _t in TARGETS:
        _ls = sh(f"git ls-tree --name-only origin/{BRANCH} {ROLL}/{LABEL}/Compression_{_t}/{SUBN}/", cwd=REPO,
                 quiet=True)
        _names = {l.rsplit("/", 1)[-1] for l in _ls.splitlines() if "/" in l}
        _need = {"compress.py", "decompress.py", "pyproject.toml", "README.md", "compression", "decompression"}
        assert _need <= _names, f"{_t}%: origin/main lacks {_need - _names}"
    assert (WORK / POOL).exists(), f"{POOL} missing: push tools/build_hmmt_nov26.py's output first"

    from huggingface_hub import CommitOperationAdd, HfApi

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    HF_INFO = {}
    for _t in TARGETS:
        _repo = f"advay333/{ROLL}-{LABEL}-Compression{_t}-{SUBN}"
        _i = HF.model_info(_repo)
        assert not _i.private, f"{_repo} is private: the graders cannot download it"
        assert _i.sha == EXPECT_SHA[_t], f"{_repo} head {_i.sha} != submitted {EXPECT_SHA[_t]}"
        HF_INFO[_t] = {"repo": _repo, "sha": _i.sha, "files": sorted(s.rfilename for s in _i.siblings)}
    print(json.dumps(HF_INFO, indent=1))
    return CommitOperationAdd, GH_COMMIT, HF, HF_INFO, TRACES_REPO, WORK


@app.cell
def _(APD10_REV, APD10_URL, GRADER_REV, GRADER_URL, Path, WORK, sh, shutil):
    # the graders' Final scripts, untouched, plus what the folder needs but does not ship
    UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
              "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
    sh("command -v uv >/dev/null || python -m pip install -q -U uv")
    _g = Path.home() / "cs6013_graders"
    if not _g.exists():
        sh(f"git clone -q {GRADER_URL} {_g}", check=True)
    sh(f"git fetch -q && git checkout -q {GRADER_REV}", cwd=_g, check=True)
    FIN = _g / "CS6013Fall_ProjectEvalFinalScript"
    _a = Path.home() / "CS6013Fall_ProjectEval"
    if not _a.exists():
        sh(f"git clone -q {APD10_URL} {_a}", check=True)
    sh(f"git fetch -q && git checkout -q {APD10_REV}", cwd=_a, check=True)
    for _src, _dst in ((_a / "pyproject.toml", FIN / "pyproject.toml"), (_a / "evaluation", FIN / "evaluation")):
        if _dst.is_dir():
            shutil.rmtree(_dst)
        elif _dst.exists():
            _dst.unlink()
        (shutil.copytree if _src.is_dir() else shutil.copy2)(_src, _dst)
    # the Final scripts themselves must be exactly the graders' (nothing above touches them)
    _mod = sh("git diff --name-only HEAD -- .", cwd=FIN, quiet=True).split()
    assert not _mod, f"tracked files of the graders' scripts differ from {GRADER_REV}: {_mod}"
    _cfg_same = (FIN / "configs/eval_config.yaml").read_bytes() == (_a / "configs/eval_config.yaml").read_bytes()
    print("eval_config.yaml identical to 31e1a8d:", _cfg_same)
    assert _cfg_same
    # conda shim: `conda activate <path>` = source <path>/bin/activate
    CONDA_BASE = Path.home() / "conda_shim"
    (CONDA_BASE / "etc/profile.d").mkdir(parents=True, exist_ok=True)
    (CONDA_BASE / "etc/profile.d/conda.sh").write_text(
        'conda() { if [ "$1" = activate ]; then source "$2/bin/activate"; else return 0; fi; }\n')
    WORKDIR = WORK / "artifacts" / "p09_workroot"
    print("graders' scripts:", FIN, "| work root:", WORKDIR)
    return CONDA_BASE, FIN, UV_ENV, WORKDIR


@app.cell
def _(
    BRANCH,
    FIN,
    GH_USER,
    GITHUB_TOKEN,
    GITHUB_USERNAME,
    HF_INFO,
    LABEL,
    ROLL,
    SUBN,
    TAG,
    TARGETS,
    UV_ENV,
    WORKDIR,
    json,
    os,
    run_logged,
    shutil,
    tail,
):
    # phase 1 (graders' phase1_fetch.sh, both rows): course venv, clone, download, size, uv sync
    CSV_NAME, RES_NAME = f"{TAG}.csv", f"{TAG}.results.csv"
    _rows = ["Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,HuggingFace URL,"
             "Are you submitting this model for Track 2? ,You must sign the honor code pledge for every submission. "]
    for _t in TARGETS:
        _rows.append(f"1/1/2026 0:00:00,x@iitb.ac.in,rehearsal,{ROLL},{_t}%,"
                     f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{ROLL}/{LABEL}/Compression_{_t}/{SUBN},"
                     f"https://huggingface.co/{HF_INFO[_t]['repo']},No,yes")
    (FIN / CSV_NAME).write_text("\n".join(_rows) + "\n", encoding="utf-8")
    (FIN / RES_NAME).unlink(missing_ok=True)
    shutil.rmtree(WORKDIR, ignore_errors=True)
    BASE_ENV = {k: v for k, v in os.environ.items()
                if k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH")}
    if "GITHUB_USERNAME" in globals():   # scratch cells; NEVER in this file
        BASE_ENV["GITHUB_USERNAME"], BASE_ENV["GITHUB_TOKEN"] = GITHUB_USERNAME, GITHUB_TOKEN
    assert BASE_ENV.get("GITHUB_USERNAME") and BASE_ENV.get("GITHUB_TOKEN"), \
        "add cells GITHUB_USERNAME = '...' and GITHUB_TOKEN = '...' first"
    BASE_ENV.update(SLACK_WEBHOOK_URL="", SLACK_LOG="0", WORK_ROOT=str(WORKDIR), UV_PYTHON_DOWNLOADS="automatic")
    _log = f"logs/{TAG}_phase1.log"
    _r = run_logged(f"{UV_ENV} bash phase1_fetch.sh {CSV_NAME} {RES_NAME} --interact", _log, cwd=FIN, env=BASE_ENV)
    tail(_log, 30)
    assert _r["rc"] == 0, f"phase 1 failed (exit {_r['rc']}); read {_log}"
    P1 = {}
    for _t in TARGETS:
        _p = next(WORKDIR.glob(f"{LABEL}/{ROLL}/Compression_{_t}/{SUBN}/phase1.json"), None)
        assert _p, f"{_t}%: no phase1.json"
        P1[_t] = json.loads(_p.read_text())
        assert P1[_t].get("status") == "ok", f"{_t}%: phase 1 {P1[_t]}"
    print(json.dumps(P1, indent=1))
    return BASE_ENV, CSV_NAME, P1, RES_NAME


@app.cell
def _(FIN, N_PROBLEMS, P1, POOL, WORK, json, sh):
    # dataset: the graders' format (as datasets/hmmt_feb_50), golds must self-match under their matcher
    assert P1
    CPY = FIN / ".venv" / "bin" / "python"
    _out = FIN / "datasets" / "hmmt_nov_2026"
    _script = WORK / "artifacts" / "_p09_dataset.py"
    _script.parent.mkdir(parents=True, exist_ok=True)
    _script.write_text(f'''
    import json, shutil, sys
    from pathlib import Path
    sys.path.insert(0, {str(FIN / "evaluation")!r})
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
    from common import answers_match
    ref = load_from_disk({str(FIN / "datasets" / "hmmt_feb_50")!r})["train"]
    rows = [json.loads(l) for l in open({str(WORK / POOL)!r}, encoding="utf-8") if l.strip()]
    cols = list(ref.features)
    ds = Dataset.from_list([{{c: r[c] for c in cols}} for r in rows], features=ref.features)
    out = Path({str(_out)!r})
    shutil.rmtree(out, ignore_errors=True)
    DatasetDict({{"train": ds}}).save_to_disk(str(out))
    back = load_dataset(str(out), split="train")      # exactly how run_eval.py loads it
    bad = [r["id"] for r in back if not answers_match(str(r["answer"]), str(r["answer"]))[0]]
    print(json.dumps({{"n": len(back), "features": list(back.features), "gold_self_match_fail": bad}}))
    ''')
    _o = sh(f"cd {FIN} && {CPY} {_script}", quiet=True)
    DS = json.loads([l for l in _o.splitlines() if l.startswith("{")][-1])
    print(DS)
    assert DS["n"] == N_PROBLEMS and not DS["gold_self_match_fail"], DS
    return CPY, DS


@app.cell
def _(
    BASE_ENV,
    CONDA_BASE,
    CPY,
    CSV_NAME,
    DS,
    FIN,
    N_PROBLEMS,
    RES_NAME,
    TAG,
    UV_ENV,
    csv,
    kill_vllm,
    os,
    run_logged,
    sh,
    tail,
):
    # phase 2 (graders' phase2_eval.sh, both rows): offline decompress -> vLLM -> run_eval, 28 x 1
    assert DS["n"] == N_PROBLEMS
    print(sh(f"{CPY} -c \"import torch, vllm; print('course venv: torch', torch.__version__, torch.version.cuda, "
             f"'vllm', vllm.__version__)\"", quiet=True))
    _cu13 = sorted({str(p.parent) for p in (FIN / ".venv").rglob("libcudart.so.13*")})
    _env = dict(BASE_ENV)
    _env.update(DATASET="datasets/hmmt_nov_2026", LIMIT=str(N_PROBLEMS), MAX_CONCURRENCY="30",
                CONDA_BASE=str(CONDA_BASE), VLLM_CONDA_ENV=str(FIN / ".venv"), EVAL_CONDA_ENV=str(FIN / ".venv"),
                LD_LIBRARY_PATH=os.pathsep.join(_cu13 + [os.environ.get("LD_LIBRARY_PATH", "")]))
    kill_vllm()
    _log = f"logs/{TAG}_phase2.log"
    _r = run_logged(f"{UV_ENV} bash phase2_eval.sh {CSV_NAME} {RES_NAME} --interact", _log, cwd=FIN, env=_env)
    tail(_log, 40)
    kill_vllm()
    ROWS = list(csv.DictReader(open(FIN / RES_NAME, encoding="utf-8"))) if (FIN / RES_NAME).exists() else []
    for _row in ROWS:
        print({k: _row.get(k) for k in ("compression_target", "status", "error", "accuracy", "num_correct",
                                       "num_examples", "parse_rate", "size_frac")})
    PHASE2 = {"rc": _r["rc"], "minutes": _r["minutes"], "cu13_dirs": len(_cu13)}
    return PHASE2, ROWS


@app.cell
def _(
    CommitOperationAdd,
    DS,
    FIN,
    GH_COMMIT,
    HF,
    HF_INFO,
    N_PROBLEMS,
    P1,
    PEN_TOKENS,
    PHASE2,
    Path,
    ROWS,
    STAGE_DIR,
    TAG,
    TARGETS,
    TRACES_REPO,
    json,
    shutil,
):
    # summary (SEND BACK) -> results/fin_p09_*.json, logs and outputs -> HF final_p09/
    RESULT = {"github_commit": GH_COMMIT, "hf": {t: HF_INFO[t]["sha"] for t in TARGETS}, "dataset": DS,
              "phase2": PHASE2, "graders_scripts": "lavinianongbri/cs6013 ad04e90 CS6013Fall_ProjectEvalFinalScript, "
              "unmodified; run_eval.py + pyproject.toml from apd10 31e1a8d (not shipped in the Final folder)",
              "targets": {}}
    _files = []
    for _t in TARGETS:
        _row = next((r for r in ROWS if str(r.get("compression_target", "")).strip("%") == _t), {})
        _o = {k: _row.get(k) for k in ("status", "error", "accuracy", "num_correct", "num_examples", "parse_rate",
                                      "size_frac")}
        _oj = FIN / (_row.get("output_json") or "_missing_")     # relative to the scripts folder
        if _oj.is_file():
            _preds = json.loads(_oj.read_text())["predictions"]
            _resp = [p["response"] or "" for p in _preds]
            _words = sum(len(r.split()) for r in _resp) or 1
            _o["mean_response_chars"] = round(sum(map(len, _resp)) / max(1, len(_resp)))
            _o["wait_per_10k_words"] = round(1e4 * sum(r.count(w) for r in _resp for w in PEN_TOKENS[:1]) / _words, 2)
            _o["correct_ids"] = [p["example_id"] for p in _preds if p["correct"]]
            _dst = Path(f"results/fint_{TAG}_{_t}.json")
            shutil.copy2(_oj, _dst)
            _files.append(_dst)
        _o["phase1_size_frac"] = P1[_t].get("size_frac")
        _o["score"] = round(100 * float(_o["accuracy"]), 1) if _o.get("accuracy") not in (None, "") else None
        RESULT["targets"][_t] = _o
    _ok = all(RESULT["targets"][t]["status"] == "ok" and str(RESULT["targets"][t]["num_examples"]) == str(N_PROBLEMS)
              for t in TARGETS)
    _ok &= float(RESULT["targets"]["20"]["size_frac"] or 1) < 0.20 and float(RESULT["targets"]["10"]["size_frac"] or 1) < 0.10
    RESULT["rehearsal_ok"] = _ok
    _out = Path(f"results/fin_{TAG}.json")
    _out.write_text(json.dumps(RESULT, indent=1) + "\n")
    _logs = [Path(f"logs/{TAG}_{s}.log") for s in ("phase1", "phase2")]
    _ph = sorted((FIN / "logs").rglob("*.log"))[-20:]
    HF.create_commit(TRACES_REPO, [CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{f.name}", path_or_fileobj=str(f))
                                   for f in [_out, *_files, *_logs, *_ph] if f.exists()],
                     repo_type="dataset", commit_message=f"final P0.9 rehearsal {TAG}")
    print(json.dumps(RESULT, indent=1))
    print("\nREHEARSAL OK" if _ok else "\nREHEARSAL PROBLEM - read the logs",
          "|", " | ".join(f"{t}%: {RESULT['targets'][t]['num_correct']}/{RESULT['targets'][t]['num_examples']} "
                          f"(size {RESULT['targets'][t]['size_frac']})" for t in TARGETS))
    return


if __name__ == "__main__":
    app.run()
