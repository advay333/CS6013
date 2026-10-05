# MoLab runbook - CS6013 Week 07, RUN 3E: the shipped 20% Track 1 build, Week07/Compression_20/Submission02.
#
# WHY (WEEK07_PLAN.md sections 4 and 5.2): Track 1 judges memory alone, so the
# integer codes can be entropy-coded (interleaved rANS, compression/codecs/
# rans.py): ~2.6 bits per int3 code and ~3.6-3.7 per int4 code instead of 3
# and 4. That pays for int4 on most of the model at the same 20% - a recipe
# allocated with entropy-coded costs (recipes/a20t1_rans.json, from Run 3B's
# MEASURED GPTQ entropy). Same technique (GPTQv2 + AWQ), pruned vocabulary and
# calibration (C + dev, pinned) as the Track 2 build; compress.py entropy-codes
# by default (ENTROPY_CODE = True), losslessly - the pipeline checks every
# tensor against the decompression decoder before validation.
#
# Built FROM THE COMMITTED DEFAULTS, exactly like Run 3D. Cell 2 also prices
# the recipe with Run 3B's measured entropy BEFORE the GPU run: the exact size
# is only known after GPTQ, and an artifact over 19.75% aborts in the size
# check after ~40 minutes of GPU.
#
# Then: decompress (timed - the rANS decode adds minutes on the graders' side)
# + coherence, proxy KL against Run 3B's C1 (Track 2's allocated build; Track 1
# should be clearly lower), README fill, preflight, upload (guarded), eval.sh
# (guarded), the form.
#
# Needs: HF_TOKEN (write) for the upload, GITHUB_USERNAME / GITHUB_TOKEN for
# eval.sh - all in a scratch cell, never in this file. GPU, the whole card.
# Time: ~40 min compress, ~10 decompress, ~5-15 proxy, ~25-35 eval.sh.
#
#   1   helpers
#   2   repo; defaults committed and pinned; size pre-check; Week01-06 untouched
#   3   environments: BARE uv sync of the submission (as eval.sh), graders' venv
#   4   tests
#   5   compress FROM DEFAULTS
#   6   decompress (timed) + coherence
#   7   proxy KL vs Run 3B's C1
#   8   fill the README
#   9   preflight
#   10  push (you)
#   11  upload (GUARDED)
#   12  FINAL VERIFICATION - graders' eval.sh (GUARDED)
#   13  the form
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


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


class GpuSampler(threading.Thread):
    """Poll nvidia-smi for peak memory while a long job runs."""

    def __init__(self, period=5.0):
        super().__init__(daemon=True)
        self.period, self.peak_mib, self._stop = period, 0, threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                    shell=True, text=True, capture_output=True).stdout.strip()
                self.peak_mib = max(self.peak_mib, max(int(x) for x in out.splitlines()))
            except Exception:
                pass
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        self.join(timeout=10)
        return self.peak_mib


def run_logged(cmd, log, cwd=None, env=None, sample_gpu=True):
    """Long jobs: everything to a log file, print only the tail."""
    print(f"$ {cmd}\n  (log: {log})")
    sampler = GpuSampler() if sample_gpu else None
    if sampler:
        sampler.start()
    t0 = time.time()
    with open(log, "a") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    peak = sampler.stop() if sampler else 0
    print(f"(exit {p.returncode}, {mins:.1f} min"
          + (f", peak GPU {peak / 1024:.1f} GiB)" if peak else ")"))
    return {"rc": p.returncode, "minutes": round(mins, 2), "peak_gib": round(peak / 1024, 2)}


def tail(log, n=40):
    for l in open(log, errors="replace").read().splitlines()[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv")


sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")      # needs ~25 GB free

# ---------------------------------------------------------------- cell 2: repo + guards
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
ART = WORK / "artifacts"
sh("git log -1 --oneline", cwd=REPO)

ROLL, WEEK, TARGET, SUBMISSION = "23B1225", "Week07", "20", "Submission02"
SUB = WORK / WEEK / f"Compression_{TARGET}" / SUBMISSION
OUTDIR = ART / "w07r3e_final20t1"
TECH = SUB / "compression" / "techniques" / "gptqv2"
DEFAULTS = json.loads((TECH / "default_config.json").read_text())
CALIB = json.loads(Path("results/w07r3_calib.json").read_text())

# The build must come from COMMITTED, PUSHED code and defaults.
_dirty = sh(f"git status --porcelain -- {SUB}", cwd=REPO, quiet=True).strip()
assert not _dirty, f"{SUB.name} has uncommitted changes - commit and push first:\n{_dirty}"
assert DEFAULTS["calibration"] == CALIB["spec_final"], \
    f"default calibration {DEFAULTS['calibration']!r} is not Run 3A's spec_final"
assert DEFAULTS["calib_samples"] == 64 and DEFAULTS["calib_seqlen"] == 32768, DEFAULTS
assert DEFAULTS["recipe"] == "recipes/a20t1_rans.json", DEFAULTS["recipe"]
assert 'ENTROPY_CODE = True' in (SUB / "compress.py").read_text(encoding="utf-8"), \
    "Submission02 must entropy-code by default"

# Size pre-check: price the recipe with the GPTQ code entropy MEASURED in Run 3B
# (C1 has both int3 and int4 GPTQv2+AWQ codes). Same calibration and technique,
# so the shipped codes should have nearly the same entropy; the limit leaves
# 0.25 points of slack under the pipeline's own 19.75%.
_ent = json.loads(Path("results/w07e_run3b_C1_alloc_entropy.json").read_text())
ENTROPY_SPEC = ",".join(f"{_l[3:]}={_d['entropy_per_code']:.4f}"
                        for _l, _d in _ent["by_label"].items() if _l in ("int3", "int4"))
print("measured GPTQ code entropy (Run 3B C1):", ENTROPY_SPEC, "- priced in cell 4")
assert DEFAULTS["use_awq"] is True and DEFAULTS["alpha"] == 0.25
assert not (SUB / "uv.lock").exists(), "uv.lock was dropped for Week07 (decision 10-04)"
# Every earlier submission is locked.
_locked = sh("git status --porcelain -- Week01 Week04 Week05 Week06", cwd=WORK, quiet=True).strip()
assert not _locked, f"a LOCKED submission folder has changes:\n{_locked}"
print("defaults:", {_k: DEFAULTS[_k] for _k in ("recipe", "calibration", "calib_samples",
                                                 "calib_seqlen", "use_awq", "alpha")})

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

# ---------------------------------------------------------------- cell 3: environments
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
sh(f"{sys.executable} -m pip install -q -U uv")
sh(f"{UV_ENV} uv python install 3.12", check=True)
# A BARE `uv sync`, exactly what eval.sh step 3 runs (no lock file: resolves fresh).
sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB, check=True)
# With no lock in the folder, a bare `uv sync` WRITES a new uv.lock (the
# graders' does too, in their clone). Week07 dropped uv.lock on purpose
# (decision 10-04): remove it so it can never be committed with the folder.
if (SUB / "uv.lock").exists():
    (SUB / "uv.lock").unlink()
    print("removed the uv.lock generated by uv sync (not part of the submission)")
SPY = str(SUB / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import sys, torch, transformers; print(sys.version.split()[0], "
   f"'| torch', torch.__version__, '| transformers', transformers.__version__, "
   f"'| cuda', torch.cuda.is_available())\"")
# Expect: 3.12.x | torch 2.11.0+cu129 | transformers 5.16.1 | cuda True

GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}",
           check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
assert CU13, "libcudart.so.13 not found in the graders' venv"


def kill_stale():
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


# ---------------------------------------------------------------- cell 4: tests
# The suite points at this folder. gptqmodel (dev-only oracle) is absent, so
# test_gptq_vs_reference and the reference block of test_gptqv2 skip.
for _test in ("test_codecs_roundtrip", "test_contracts", "test_validation", "test_packing",
              "test_pipeline_tiny", "test_grader_zeroing_compat", "test_rtn_equivalence",
              "test_gptq", "test_gptq_technique", "test_gptqv2", "test_gptqv2_technique",
              "test_awq", "test_affine_int_rows", "test_calibration_source",
              "test_fill_readme", "test_predict_budget", "test_size_check_matches_grader",
              "test_rans"):
    print(f"{_test:<32}", sh(f"HF_HUB_OFFLINE=1 {SPY} tests/{_test}.py 2>&1 | tail -1",
                             quiet=True).strip())

# Size pre-check (the submission venv has torch; marimo's Python may not).
_pre = sh(f"{SPY} tools/predict_budget.py --code {SUB} --awq --top 0 "
          f"--margin_pct 0.5 --entropy {ENTROPY_SPEC} --recipe {TECH / DEFAULTS['recipe']}",
          quiet=True)
print("\n".join(_l for _l in _pre.splitlines() if "SIZE" in _l or "PREDICTED" in _l))
assert "PREDICTED PASS" in _pre, "the Track 1 recipe does not fit 19.5% at the measured entropy"

# ---------------------------------------------------------------- cell 5: compress FROM DEFAULTS
# NO FLAGS beyond the three required ones: the artifact is what the defaults build.
#   tail -f ~/CS6013/23B1225/logs/w07r3e_compress.log
# Look for "[pipeline] entropy coding: ... MiB saved" before validation.
kill_stale()
if OUTDIR.exists():
    shutil.rmtree(OUTDIR)                 # never ship a mix of two runs
RUN = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                 f"--output_path {OUTDIR}/compressed", "logs/w07r3e_compress.log", cwd=SUB)
tail("logs/w07r3e_compress.log", 30)
assert RUN["rc"] == 0, "compress failed"
META = json.loads((OUTDIR / "compressed" / "compression_config.json").read_text())
Path("results/w07r3e_run.json").write_text(json.dumps(
    {**RUN, "size": META["size"], "technique": {k: v for k, v in META["technique"]["config"].items()
                                                if k != "recipe"},
     "summary": META["diagnostics"]["summary"]}, indent=1))
print("entropy coding:", json.dumps(META["diagnostics"].get("entropy_coding")))
print(f"size {100 * META['size']['size_frac']:.3f}%  calibration "
      f"{META['technique']['config']['calibration']}  batches "
      f"{META['technique']['config']['calib_batches']}")

# ---------------------------------------------------------------- cell 6: decompress + coherence
GEN = (
    "import sys, torch; from transformers import AutoTokenizer, AutoModelForImageTextToText\n"
    "tok = AutoTokenizer.from_pretrained(sys.argv[1])\n"
    "m = AutoModelForImageTextToText.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()\n"
    "msgs = [{'role': 'user', 'content': 'What is 17 * 23? Answer briefly.'}]\n"
    "enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,\n"
    "                              return_tensors='pt', return_dict=True)\n"
    "ids = enc['input_ids'].cuda()\n"
    "out = m.generate(ids, max_new_tokens=48, do_sample=False)\n"
    "print(repr(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))\n")
Path("logs/w07r3e_gen.py").write_text(GEN)
DEC = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B --checkpoint_path "
                 f"{OUTDIR}/compressed --output_path {OUTDIR}/restored",
                 "logs/w07r3e_decompress.log", cwd=SUB, sample_gpu=False)
tail("logs/w07r3e_decompress.log", 10)
assert DEC["rc"] == 0, "decompress failed"
print(f"decompress took {DEC['minutes']} min (Run 3B's packed artifacts: ~5 min)")
sh(f"{SPY} logs/w07r3e_gen.py {OUTDIR}/restored")
# Expect an answer containing 391. Gibberish means stop.

# ---------------------------------------------------------------- cell 7: proxy vs the Run 3B twin
# Same recipe, calibration pool + dev traces: KL should be close to the twin's
# (results/w07p_run3b.json). NOTE the dev traces are now IN the calibration,
# so this KL is no longer held out - a sanity check, not a measurement.
CACHE = ART / "w07r1_proxy_base.pt"
SEQS = ART / "w07r1_proxy_seqs.pt"
PROXY_ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
TRACES_REPO = "advay333/23B1225-cs6013-traces"
if not CACHE.exists():
    from huggingface_hub import hf_hub_download

    _dev = []
    for _i in range(2):
        _f = WORK / "results" / f"w07t_base_dev_s{_i}of2.json"
        if not _f.exists():
            shutil.copy(hf_hub_download(TRACES_REPO, f"week07_run1/{_f.name}",
                                        repo_type="dataset"), _f)
        _dev.append(str(_f))
    assert run_logged(f"{SPY} evaluation/proxy_kl.py prepare --results {' '.join(_dev)} "
                      f"--pools data/pools/dev_eval.jsonl --tokenizer Qwen/Qwen3.5-4B "
                      f"--per_problem 1 --token_budget 2000000 --out {SEQS}",
                      "logs/w07r3e_prepare.log", env=PROXY_ENV, sample_gpu=False)["rc"] == 0
    assert run_logged(f"{SPY} evaluation/proxy_kl.py base --model Qwen/Qwen3.5-4B --seqs {SEQS} "
                      f"--out {CACHE}", "logs/w07r3e_base.log", env=PROXY_ENV)["rc"] == 0
assert run_logged(f"{SPY} evaluation/proxy_kl.py cand --cache {CACHE} "
                  f"--model final20t1={OUTDIR}/restored --out results/w07p_run3e.json --resume",
                  "logs/w07r3e_proxy.log", env=PROXY_ENV)["rc"] == 0
_final = json.load(open("results/w07p_run3e.json"))["models"]["final20t1"]["summary"]
_twin_name = "C1_alloc"           # Track 2's allocated build: Track 1 should beat it
_twin = json.load(open("results/w07p_run3b.json"))["models"][_twin_name]["summary"] \
    if Path("results/w07p_run3b.json").exists() else None
print(f"final20t1 KL {_final['kl']:.5f}  lq</t> {_final['lq_think_end']:.3f}"
      + (f"   | Run 3B {_twin_name}: KL {_twin['kl']:.5f}  lq</t> {_twin['lq_think_end']:.3f}"
         if _twin else ""))

# ---------------------------------------------------------------- cell 8: fill the README
# Placeholders filled from the artifact's own metadata and this run's timings,
# never typed by hand. Commit the result (cell 10).
sh(f"{SPY} tools/fill_readme.py --readme {SUB}/README.md --compressed {OUTDIR}/compressed "
   f"--minutes {RUN['minutes']} --peak_gib {RUN['peak_gib']}", check=True)
sh(f"git diff --stat -- {SUB / 'README.md'}", cwd=REPO)

# ---------------------------------------------------------------- cell 9: preflight
# The graders' own naming rules (vendored eval.sh, 31e1a8d) on OUR paths, and
# "the defaults reproduce the artifact", before anything is published.
GH_USER = HF_USER = "advay333"
BRANCH = "main"
GH_SUBDIR_RE = re.compile(r"^([^/]+)/(Week\d{2})/(Compression_[^/]+)/(Submission\d{2})/?$")
HF_NAME_RE = re.compile(r"^(.+)-(Week\d{2})-Compression-?(\d+)-(Submission\d{2})$")
REQ_FILES = ("compress.py", "decompress.py", "pyproject.toml", "README.md",
             "compression/__init__.py", "decompression/__init__.py")
CKPT_ALLOWED = {
    "model.safetensors", "compression_config.json", "config.json",
    "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "chat_template.json", "tokenizer.model",
    "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json",
}
GH_SUB = f"{ROLL}/{WEEK}/Compression_{TARGET}/{SUBMISSION}"
HF_NAME = f"{ROLL}-{WEEK}-Compression{TARGET}-{SUBMISSION}"
URLS = {"gh_url": f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{GH_SUB}",
        "hf_url": f"https://huggingface.co/{HF_USER}/{HF_NAME}"}
_comp = OUTDIR / "compressed"
_problems = []
if not GH_SUBDIR_RE.match(GH_SUB):
    _problems.append(f"GitHub subdir fails the graders' regex: {GH_SUB}")
if not HF_NAME_RE.match(HF_NAME):
    _problems.append(f"HF name fails the graders' regex: {HF_NAME}")
for _r in REQ_FILES:
    if not (SUB / _r).is_file():
        _problems.append(f"missing {_r}")

_src = (SUB / "compress.py").read_text(encoding="utf-8")
if 'DEFAULT_TECHNIQUE = "gptqv2"' not in _src:
    _problems.append("compress.py DEFAULT_TECHNIQUE is not gptqv2")
if f"TARGET_PCT = {float(TARGET)}" not in _src:
    _problems.append(f"compress.py TARGET_PCT is not {float(TARGET)}")
_mc = META["technique"]["config"]
for _k in ("alpha", "percdamp", "blocksize", "use_awq", "awq_grid", "awq_exclude"):
    if _mc.get(_k) != DEFAULTS.get(_k):
        _problems.append(f"artifact {_k}={_mc.get(_k)!r} but default_config has "
                         f"{DEFAULTS.get(_k)!r} - the defaults would NOT reproduce this artifact")
if _mc.get("calibration") != DEFAULTS["calibration"]:
    _problems.append(f"artifact calibration {_mc.get('calibration')!r} != default "
                     f"{DEFAULTS['calibration']!r}")
if _mc.get("calib_batches") != DEFAULTS["calib_samples"]:
    _problems.append(f"artifact used {_mc.get('calib_batches')} calibration batches, "
                     f"default_config asks for {DEFAULTS['calib_samples']}")
if Path(_mc.get("recipe_path", "")).name != Path(DEFAULTS["recipe"]).name:
    _problems.append(f"artifact recipe {Path(_mc.get('recipe_path', '')).name} != "
                     f"default {Path(DEFAULTS['recipe']).name}")
_ec = META["diagnostics"].get("entropy_coding") or {}
if not _ec.get("bytes_saved"):
    _problems.append("no entropy coding recorded: this is not a Track 1 artifact")
_unwrapped = sorted(_n for _n, _e in META["entries"].items()
                    if _e["codec"] in ("affine_int", "affine_int_awq", "affine_int_rows"))
if _unwrapped:
    _problems.append(f"{len(_unwrapped)} integer entries were NOT entropy-coded, "
                     f"e.g. {_unwrapped[:3]}")
if (SUB / "uv.lock").exists():
    _problems.append("uv.lock present in the submission folder (Week07 ships none) - delete it")
if META["fallback_used"]:
    _problems.append("fallback_used is true: this is not the technique we think")
if 100 * META["size"]["size_frac"] > float(TARGET):
    _problems.append(f"OVER TARGET {100 * META['size']['size_frac']:.3f}%")
# Track 1: the pruned embedding is entropy-coded too, so it is stored as
# rans_affine_int_rows (the check inherited from 3D looked for the plain name).
_emb = META["entries"].get("model.language_model.embed_tokens.weight", {}).get("codec")
if _emb != "rans_affine_int_rows":
    _problems.append(f"embedding stored as {_emb!r}, expected rans_affine_int_rows "
                     f"(pruned vocabulary, entropy-coded)")

_chk = subprocess.run([SPY, "tools/fill_readme.py", "--readme", str(SUB / "README.md"),
                       "--compressed", str(_comp), "--check"], capture_output=True, text=True)
if _chk.returncode != 0:
    _problems.append("README: " + _chk.stdout.strip().replace("\n", " "))
_readme = (SUB / "README.md").read_text(encoding="utf-8")
if "Week 07, Submission 02, 20% compression target" not in _readme:
    _problems.append("README heading does not say Week 07, Submission 02, 20%")
if HF_NAME not in _readme:
    _problems.append("README does not link this submission's HF repo")

_names = {_x.name for _x in _comp.iterdir() if _x.is_file()}
if _names - CKPT_ALLOWED:
    _problems.append(f"checkpoint has files that do not belong: {sorted(_names - CKPT_ALLOWED)}")
for _need in ("model.safetensors", "compression_config.json", "config.json",
              "tokenizer_config.json", "preprocessor_config.json",
              "video_preprocessor_config.json"):
    if _need not in _names:
        _problems.append(f"checkpoint missing {_need}")

for _f in SUB.rglob("*"):
    if _f.is_file() and _f.suffix in (".py", ".json", ".toml", ".md") \
            and "calibration_data" not in str(_f) and ".venv" not in _f.parts:
        if re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}",
                     _f.read_text(encoding="utf-8", errors="replace")):
            _problems.append(f"POSSIBLE TOKEN in {_f.relative_to(SUB)}")

print(f"--- {WEEK}/Compression_{TARGET}/{SUBMISSION} ---")
print(f"  GitHub : {URLS['gh_url']}")
print(f"  HF     : {URLS['hf_url']}")
print(f"  size   : {100 * META['size']['size_frac']:.3f}%   AWQ chosen: "
      f"{META['diagnostics']['summary'].get('awq', {}).get('awq_chosen')} tensors")
for _p in _problems:
    print(f"  FAIL  {_p}")
PREFLIGHT_OK = not _problems
print("\nPREFLIGHT", "OK" if PREFLIGHT_OK else "FAILED - fix before publishing anything")
assert PREFLIGHT_OK, "preflight failed; nothing below should run"

# ---------------------------------------------------------------- cell 10: push (you)
# You commit and push, not this notebook. Commit:
#   23B1225/Week07/Compression_20/Submission02/README.md     (filled, cell 8)
#   23B1225/results/w07r3e_run.json, results/w07p_run3e.json, logs/w07r3e_*.log
# NOT: artifacts/ (not gitignored - never `git add -A`), anything under Week01-06.
sh("git status --porcelain", cwd=REPO)
print("Push before cell 12: the graders clone from GitHub, not from this disk.")

# ---------------------------------------------------------------- cell 11: upload (GUARDED)
# PUBLIC model repo, the compressed directory only - no README, no source.
DO_UPLOAD = False
if DO_UPLOAD:
    from huggingface_hub import HfApi

    _api = HfApi(token=os.environ.get("HF_TOKEN"))
    _repo = f"{HF_USER}/{HF_NAME}"
    _api.create_repo(_repo, repo_type="model", private=False, exist_ok=True)
    _api.upload_folder(folder_path=str(_comp), repo_id=_repo, repo_type="model",
                       commit_message=f"{WEEK} {TARGET}% GPTQv2+AWQ, pruned vocabulary, rANS (Track 1)")
    _files = set(_api.list_repo_files(_repo))
    _bad = sorted(_x for _x in _files if _x.split("/")[-1] not in CKPT_ALLOWED and not _x.startswith("."))
    print(f"uploaded {_repo}: {'clean' if not _bad else 'UNEXPECTED FILES ' + str(_bad)}")
    print("public:", not _api.repo_info(_repo).private)

# ---------------------------------------------------------------- cell 12: FINAL VERIFICATION - eval.sh (GUARDED)
# The graders' script against the real GitHub folder and HF repo: sparse clone,
# hf download, size, vision zeroing, BARE uv sync, decompress with the invalid
# model name, vLLM, eval. One target, its own fresh WORK_ROOT (eval.sh keys by
# roll). marimo's uv variables stripped; Google Form CSV headers; raw log tail.
DO_GRADER_EVAL = False
GRADER_RESULT = {}
if DO_GRADER_EVAL:
    import csv

    _env = {_k: _v for _k, _v in os.environ.items()
            if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT",
                          "PYTHONHOME", "PYTHONPATH")}
    for _k in ("GITHUB_USERNAME", "GITHUB_TOKEN"):
        if _k in globals():
            _env[_k] = globals()[_k]
    assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
        "set GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell first"
    _env.update(WEEK="7", LIMIT="30", MAX_CONCURRENCY="30", VLLM_USE_FLASHINFER_SAMPLER="0",
                VLLM_GPU_MEMORY_UTILIZATION="0.80", VLLM_MAX_NUM_SEQS="50",
                LD_LIBRARY_PATH=SERVER_ENV["LD_LIBRARY_PATH"],
                SLACK_WEBHOOK_URL=os.environ.get("SLACK_WEBHOOK_URL", ""))
    kill_stale()
    _tag = f"final_week07_s02_{TARGET}"
    _work = GRADER_REPO / f"eval_workdir_{_tag}"
    if _work.exists():
        shutil.rmtree(_work)
    _csv = GRADER_REPO / f"{_tag}.csv"
    _res = GRADER_REPO / f"{_tag}.results.csv"
    _res.unlink(missing_ok=True)
    _csv.write_text(
        "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,"
        "HuggingFace URL,Are you submitting this model for Track 2? ,"
        "You must sign the honor code pledge for every submission. \n"
        f"1/1/2026 0:00:00,x@iitb.ac.in,final,{ROLL},{TARGET}%,"
        f"{URLS['gh_url']},{URLS['hf_url']},No,yes\n", encoding="utf-8")
    _r = run_logged(f"bash eval.sh {_csv.name} {_res.name} --week 7 --interact",
                    f"logs/{_tag}_evalsh.log", cwd=GRADER_REPO,
                    env={**_env, "WORK_ROOT": str(_work)})
    tail(f"logs/{_tag}_evalsh.log", 60)            # no grep: print the raw tail
    _rows = list(csv.DictReader(open(_res, encoding="utf-8"))) if _res.exists() else []
    GRADER_RESULT = _rows[-1] if _rows else {"status": "NO RESULT ROW"}
    _ours = META["size"]["size_frac"]
    try:
        _theirs = float(GRADER_RESULT.get("size_frac", "nan"))
    except ValueError:
        _theirs = float("nan")
    _ok = GRADER_RESULT.get("status") == "ok" and abs(_theirs - _ours) < 5e-6
    print(f"\nstatus={GRADER_RESULT.get('status')!r}  accuracy={GRADER_RESULT.get('accuracy')}  "
          f"size_frac theirs={_theirs:.6f} ours={_ours:.6f}")
    if GRADER_RESULT.get("error"):
        print("error:", GRADER_RESULT["error"])
    print("FINAL VERIFICATION", "PASSED - safe to submit the form" if _ok
          else "FAILED - do NOT submit; read the log above")

# ---------------------------------------------------------------- cell 13: the form
print(f"\n=== Compression target {TARGET}% ===")
print(f"  Roll number      : {ROLL}")
print(f"  GitHub URL       : {URLS['gh_url']}")
print(f"  HuggingFace URL  : {URLS['hf_url']}")
print("  Track            : 1  (entropy-coded integer codes: a serial rANS decode before")
print("                     any GEMM, so NOT Track 2 - mark Track 2 = No on the form)")
print("  Honor pledge     : yes")
print("""
Before you submit, confirm:
  [ ] cell 9 printed PREFLIGHT OK
  [ ] cell 10: pushed, README filled, nothing under Week01-06 or artifacts/ committed
  [ ] cell 11: HF repo PUBLIC and clean
  [ ] cell 12 printed FINAL VERIFICATION PASSED
  [ ] the week / submission naming confirmed with the TAs (decision 10-04)
""")
