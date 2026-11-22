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
    # Final phase, P0.8: ship and rehearse the 10% submission (Q2: recovered rot_ecsq + penalty)

    **Why:** Q2 (`final_q2/`) built the 10% candidate: A2 at rot_ecsq flat 1.65 bpw, zero-byte
    recovery (per-row steps + norms, KL to A2), hesitation penalty fitted after recovery; 9.569%,
    proxy KL 0.188 vs A2 (the base build: 0.250; the midterm 10%, which scored 0: 1.20 vs base). It so
    far lives only in the private training repo. This notebook puts it in the public submission repo
    and runs it the way the graders will: GitHub folder + HF repo -> bare `uv sync` -> decompress with
    no network -> the graders' `eval.sh`.

    | cell | what | time (est.) |
    |---|---|---|
    | push | the Q2 artifact (training repo) -> `advay333/23B1225-Final-Compression10-Submission01`; file-by-file hash check; b, calibration and size read back from the shipped metadata | ~5 min |
    | offline decompress | `git archive origin/main` of `Final/Compression_10/Submission01`, bare `uv sync` (torch must be CUDA 12), `decompress.py` with the HF / transformers / uv offline flags | ~10 min |
    | eval.sh | graders' 31e1a8d `eval.sh` end to end on the midterm set (hmmt_feb_50, LIMIT 50, midterm vLLM knobs) | ~45-60 min |
    | summary | one JSON, pushed to HF `final_p08/` | 1 min |

    **The label.** As in P0.7: the graders' scripts accept only `WeekNN` / `Midsem`, so the eval cell
    runs a copy of `eval.sh` whose ONLY change is that the label `Final` is accepted (three string
    replacements, each asserted).

    **What to expect:** no HMMT number exists for any 10% build yet (Q1/Q2 were proxy-only). The goal is
    "clearly non-zero" (midterm 10%: 0; leader: 16). One 50-problem run has an SD of ~5-7 points.

    **Before running:** cells `HF_TOKEN = "..."` (write), `GITHUB_USERNAME = "..."`,
    `GITHUB_TOKEN = "..."` (eval.sh clones with them). **Send back** what the summary cell prints.
    """)
    return


@app.cell
def _():
    # helpers + knobs
    import csv
    import json
    import os
    import re
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    ROLL, LABEL, TARGET, SUBN = "23B1225", "Final", "10", "Submission01"
    GH_USER, BRANCH = "advay333", "main"
    GH_PATH = f"{ROLL}/{LABEL}/Compression_{TARGET}/{SUBN}"
    SUB_REPO = f"advay333/{ROLL}-{LABEL}-Compression{TARGET}-{SUBN}"
    SRC_REPO = "advay333/23B1225-cs6013-train"
    # the Q3 pick (final_q3/q3_decl, 2026-11-23): deeper recovery + penalty b=-5; was Q2's
    # q2_artifacts/final_rec_free_pen (b=-3)
    WINNER = "q3_artifacts/rec_deep_pen_b5"
    EXPECT_BIAS, EXPECT_CALIB = -5.0, "final_a2/calib/a2_calib_f153_c24k.jsonl"
    PUSH_SUBMISSION = True            # False = only check what is already in SUB_REPO
    TAG = f"p08_{LABEL.lower()}_{TARGET}_{SUBN.lower()}"
    STAGE_DIR = "final_p08"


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
        BRANCH,
        EXPECT_BIAS,
        EXPECT_CALIB,
        GH_PATH,
        GH_USER,
        LABEL,
        PUSH_SUBMISSION,
        Path,
        ROLL,
        SRC_REPO,
        STAGE_DIR,
        SUB_REPO,
        TAG,
        TARGET,
        WINNER,
        csv,
        json,
        kill_vllm,
        os,
        run_logged,
        sh,
        shutil,
        subprocess,
        tail,
    )


@app.cell
def _(HF_TOKEN, Path, os, sh):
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
    MID50 = WORK / "tests/fixtures/grader_midsem/datasets/hmmt_feb_50"
    assert (MID50 / "dataset_dict.json").exists(), "the vendored midterm set is missing"

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    if "HF_TOKEN" in globals():       # define in its own cell; NEVER in this file
        os.environ["HF_TOKEN"] = HF_TOKEN
    assert os.environ.get("HF_TOKEN"), "add a cell HF_TOKEN = '...' (write access) first"
    HF = HfApi(token=os.environ["HF_TOKEN"])
    TRACES_REPO = "advay333/23B1225-cs6013-traces"
    return (
        CommitOperationAdd,
        HF,
        MID50,
        REPO,
        TRACES_REPO,
        WORK,
        hf_hub_download,
        snapshot_download,
    )


@app.cell
def _(
    EXPECT_BIAS,
    EXPECT_CALIB,
    HF,
    PUSH_SUBMISSION,
    Path,
    SRC_REPO,
    SUB_REPO,
    WINNER,
    WORK,
    hf_hub_download,
    json,
    shutil,
    snapshot_download,
):
    # push: the winning artifact -> the submission repo (root), then check every file and the metadata
    def files_of(repo, prefix=""):
        """{relative path: (size, LFS sha256 or None, git blob id)} of a repo (under `prefix`)."""
        info = HF.model_info(repo, files_metadata=True)
        out = {}
        for s in info.siblings:
            if not s.rfilename.startswith(prefix) or s.rfilename == ".gitattributes":
                continue
            sha = (s.lfs.get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None)) \
                if s.lfs else None
            out[s.rfilename[len(prefix):]] = (s.size, sha, s.blob_id)
        return out, info.sha


    def same_file(name, a, b, dst_rev):
        """Equal content? Hashes when both sides store the file the same way (LFS or git); a small
        file stored differently on the two sides (the repos' .gitattributes differ) is compared by bytes."""
        if a is None or b is None or a[0] != b[0]:
            return False
        if bool(a[1]) == bool(b[1]):
            return a[1] == b[1] if a[1] else a[2] == b[2]
        _pa = hf_hub_download(SRC_REPO, f"{WINNER}/{name}")
        _pb = hf_hub_download(SUB_REPO, name, revision=dst_rev)
        return Path(_pa).read_bytes() == Path(_pb).read_bytes()


    _src, _ = files_of(SRC_REPO, WINNER + "/")
    assert "model.safetensors" in _src and "compression_config.json" in _src, f"{WINNER} incomplete on HF"
    _dst, _rev = files_of(SUB_REPO)
    if set(_dst) != set(_src) or not all(same_file(k, _src[k], _dst[k], _rev) for k in _src):
        assert PUSH_SUBMISSION, f"{SUB_REPO} differs from {WINNER} and PUSH_SUBMISSION is False"
        _dl = WORK / "artifacts" / "_p08_dl"
        shutil.rmtree(_dl, ignore_errors=True)
        snapshot_download(SRC_REPO, allow_patterns=[f"{WINNER}/*"], local_dir=str(_dl))
        _extra = sorted(set(_dst) - set(_src))
        HF.upload_folder(repo_id=SUB_REPO, folder_path=str(_dl / WINNER), delete_patterns=_extra or None,
                         commit_message="Final 10%: A2, rot_ecsq flat 1.65 bpw + zero-byte recovery, head penalty b=-5, 9.57% (Q3)")
        shutil.rmtree(_dl, ignore_errors=True)
        print(f"pushed {WINNER} -> {SUB_REPO}" + (f" (removed {_extra})" if _extra else ""))
    else:
        print(f"{SUB_REPO} already holds {WINNER}")
    _dst, SUB_SHA = files_of(SUB_REPO)
    _bad = {k: (_src.get(k), _dst.get(k)) for k in set(_src) | set(_dst)
            if not same_file(k, _src.get(k), _dst.get(k), SUB_SHA)}
    assert not _bad, f"submission repo != winning artifact: {_bad}"

    _meta = json.loads(Path(hf_hub_download(SUB_REPO, "compression_config.json", revision=SUB_SHA)).read_text())
    _hp = _meta["head_penalty"]
    _chk = {"bias": _hp["bias"], "calib_gptq": _meta["technique"]["config"]["calibration"],
            "calib_head": _hp["config"]["calibration"], "size_frac": _meta["size"]["size_frac"]}
    assert all(b == EXPECT_BIAS for b in _chk["bias"]), _chk
    assert _chk["calib_gptq"].endswith(EXPECT_CALIB) and _chk["calib_head"].endswith(EXPECT_CALIB), _chk
    assert _chk["size_frac"] < 0.0975, _chk
    assert "recovery" in _meta, "not the recovered build"
    PUSH_INFO = {"sub_repo": SUB_REPO, "sha": SUB_SHA, "files": len(_dst), "from": f"{SRC_REPO}/{WINNER}",
                 "model_sha256": _dst["model.safetensors"][1], **_chk}
    print(json.dumps(PUSH_INFO, indent=1))
    return PUSH_INFO, SUB_SHA


@app.cell
def _(Path, sh):
    # the graders' venv (31e1a8d): their eval.sh runs from it
    UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
              "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
    GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
    sh("command -v uv >/dev/null || python -m pip install -q -U uv")
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}", check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)


    def cu13_dirs():
        return sorted({str(p.parent) for p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})


    if not (GRADER_REPO / ".venv" / "bin" / "python").exists() or not cu13_dirs():
        sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True, quiet=True)
    CU13 = cu13_dirs()
    assert CU13, "libcudart.so.13 not found in the graders' venv"
    return CU13, GRADER_REPO, UV_ENV


@app.cell
def _(
    BRANCH,
    GH_PATH,
    PUSH_INFO,
    REPO,
    SUB_REPO,
    SUB_SHA,
    TAG,
    UV_ENV,
    WORK,
    json,
    run_logged,
    sh,
    shutil,
    snapshot_download,
    subprocess,
    tail,
):
    # offline decompress: the GitHub folder as pushed (origin/main), a bare `uv sync`, no network
    assert PUSH_INFO["sha"] == SUB_SHA
    _root = WORK / "artifacts" / TAG
    shutil.rmtree(_root, ignore_errors=True)
    _root.mkdir(parents=True)
    sh(f"git archive origin/{BRANCH} {GH_PATH} | tar -x -C {_root}", cwd=REPO, check=True)
    _sub = _root / GH_PATH
    _ck = snapshot_download(SUB_REPO, revision=SUB_SHA, local_dir=str(_root / "compressed"))
    _restored = _root / "restored"
    _r = run_logged(f"{UV_ENV} bash -lc 'cd \"{_sub}\" && uv sync'", f"logs/{TAG}_uv_sync.log")
    assert _r["rc"] == 0, f"bare uv sync failed; read logs/{TAG}_uv_sync.log"
    _spy = _sub / ".venv" / "bin" / "python"
    _cuda = sh(f"{_spy} -c \"import torch; print(torch.version.cuda)\"", quiet=True).strip().splitlines()[-1]
    print("submission torch CUDA build:", _cuda, "(must be 12.x)")
    # a network namespace if this interpreter may run in one (on MoLab the uv python usually may not);
    # the graders use only the offline flags, so the fallback is still faithful
    _netns = "unshare -rn " if subprocess.run(f"unshare -rn {_spy} -c pass", shell=True,
                                              capture_output=True).returncode == 0 else ""
    _off = "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1"
    _log = f"logs/{TAG}_offline_decompress.log"
    _d = run_logged(f"env -u PYTHONHOME {_off} {_netns}{_spy} decompress.py --model_name Qwen-3.5-4B "
                    f"--checkpoint_path {_ck} --output_path {_restored}", _log, cwd=_sub)
    tail(_log, 10)
    assert _d["rc"] == 0, f"decompress failed OFFLINE; read {_log}"
    _cfg = json.loads((_restored / "config.json").read_text())
    _untied = _cfg.get("tie_word_embeddings") is False
    _verified = "verified untied head" in open(_log).read()
    assert _untied and _verified, "restored head is tied or unverified: the penalty is not in it"
    DEC = {"uv_sync_min": _r["minutes"], "torch_cuda": _cuda, "cuda12": _cuda.startswith("12"),
           "network_namespace": bool(_netns), "decompress_min": _d["minutes"], "untied_head": _untied,
           "head_verified": _verified}
    assert DEC["cuda12"], f"submission torch is CUDA {_cuda}; the graders' driver needs 12.x"
    shutil.rmtree(_root, ignore_errors=True)      # eval.sh downloads and restores its own copy
    print(json.dumps(DEC, indent=1))
    return (DEC,)


@app.cell
def _(
    BRANCH,
    CU13,
    DEC,
    GH_PATH,
    GH_USER,
    GITHUB_TOKEN,
    GITHUB_USERNAME,
    GRADER_REPO,
    LABEL,
    MID50,
    ROLL,
    SUB_REPO,
    TAG,
    TARGET,
    csv,
    kill_vllm,
    os,
    run_logged,
    shutil,
    tail,
):
    # eval.sh (31e1a8d) end to end on the midterm set; the copy only accepts the label `Final`
    assert DEC["head_verified"]
    _src = (GRADER_REPO / "eval.sh").read_text()
    _reps = [(r'r"^([^/]+)/(Week\d{2})/', r'r"^([^/]+)/(Week\d{2}|' + LABEL + ')/'),
             (r'r"^(.+)-(Week\d{2})-Compression', r'r"^(.+)-(Week\d{2}|' + LABEL + ')-Compression'),
             ('expect_gh_week = f"Week{week_num}"', f'expect_gh_week = "{LABEL}"')]
    for _a, _b in _reps:
        assert _src.count(_a) == 1, f"eval.sh changed upstream: {_a!r} found {_src.count(_a)}x"
        _src = _src.replace(_a, _b)
    _script = GRADER_REPO / f"eval_{LABEL.lower()}.sh"
    _script.write_text(_src)
    _env = {_k: _v for _k, _v in os.environ.items()
            if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH")}
    if "GITHUB_USERNAME" in globals():   # scratch cells; NEVER in this file
        _env["GITHUB_USERNAME"], _env["GITHUB_TOKEN"] = GITHUB_USERNAME, GITHUB_TOKEN
    assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
        "add cells GITHUB_USERNAME = '...' and GITHUB_TOKEN = '...' first"
    _env.update(WEEK="8", DATASET=str(MID50), LIMIT="50", MAX_CONCURRENCY="30",
                VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_GPU_MEMORY_UTILIZATION="0.35",
                VLLM_MAX_NUM_SEQS="128", SLACK_WEBHOOK_URL="",
                LD_LIBRARY_PATH=os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")]))
    kill_vllm()
    _work = GRADER_REPO / f"eval_workdir_{TAG}"
    shutil.rmtree(_work, ignore_errors=True)
    _csv, _res = GRADER_REPO / f"{TAG}.csv", GRADER_REPO / f"{TAG}.results.csv"
    _res.unlink(missing_ok=True)
    _csv.write_text(
        "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,"
        "HuggingFace URL,Are you submitting this model for Track 2? ,"
        "You must sign the honor code pledge for every submission. \n"
        f"1/1/2026 0:00:00,x@iitb.ac.in,rehearsal,{ROLL},{TARGET}%,"
        f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{GH_PATH},https://huggingface.co/{SUB_REPO},"
        "No,yes\n", encoding="utf-8")
    _log = f"logs/{TAG}_evalsh.log"
    _r = run_logged(f"bash {_script.name} {_csv.name} {_res.name} --week 8 --interact", _log,
                    cwd=GRADER_REPO, env={**_env, "WORK_ROOT": str(_work)})
    tail(_log, 30)
    kill_vllm()
    _rows = list(csv.DictReader(open(_res, encoding="utf-8"))) if _res.exists() else []
    _row = _rows[-1] if _rows else {"status": "NO RESULT ROW"}
    try:
        _score = round(100 * float(_row.get("accuracy")), 1)
    except (TypeError, ValueError):
        _score = None
    _txt = open(_log, errors="replace").read()
    EV = {"status": _row.get("status"), "error": _row.get("error"), "size_frac": _row.get("size_frac"),
          "parse_rate": _row.get("parse_rate"), "num_correct": _row.get("num_correct"),
          "num_examples": _row.get("num_examples"), "score_seed42": _score, "minutes": _r["minutes"],
          "format_check_ok": "submissions valid" in _txt and "Format check failed" not in _txt}
    print(f"\neval.sh score (seed 42, midterm 50) = {_score}   size_frac = {EV['size_frac']}")
    return (EV,)


@app.cell
def _(
    CommitOperationAdd,
    DEC,
    EV,
    GH_PATH,
    HF,
    LABEL,
    PUSH_INFO,
    Path,
    STAGE_DIR,
    TAG,
    TRACES_REPO,
    json,
):
    # summary (SEND BACK) -> results/fin_<TAG>.json + logs to HF final_p08/
    RESULT = {"github": GH_PATH, "push": PUSH_INFO, "decompress": DEC, "evalsh": EV,
              "label_note": f"'{LABEL}' accepted by a patched eval.sh copy (graders' scripts take WeekNN/Midsem)"}
    _ok = (EV["status"] == "ok" and EV["score_seed42"] is not None and float(EV["size_frac"] or 1) < 0.10
           and DEC["cuda12"] and DEC["head_verified"])
    RESULT["rehearsal_ok"] = _ok
    _out = Path(f"results/fin_{TAG}.json")
    _out.write_text(json.dumps(RESULT, indent=1) + "\n")
    _files = [_out] + [Path(f"logs/{TAG}_{s}.log") for s in ("uv_sync", "offline_decompress", "evalsh")]
    HF.create_commit(TRACES_REPO, [CommitOperationAdd(path_in_repo=f"{STAGE_DIR}/{f.name}", path_or_fileobj=str(f))
                                   for f in _files if f.exists()],
                     repo_type="dataset", commit_message=f"final P0.8 rehearsal {TAG}")
    print(json.dumps(RESULT, indent=1))
    print("\nREHEARSAL OK" if _ok else "\nREHEARSAL PROBLEM - read the logs", "| score", EV["score_seed42"],
          "| size_frac", EV["size_frac"])
    return


if __name__ == "__main__":
    app.run()
