# MoLab runbook - CS6013 Week 06, PHASE 1 VALIDATION: GPTQv2 on the real model.
#
# This is NOT the submission run. It answers four questions that cannot be
# answered on a laptop, before Phase 2 (AWQ) is built on top of this code:
#
#   Q1  Does the two-stream driver survive the 4B at all?  It carries TWO
#       activation streams and a second [in, in] matrix per target. Estimated
#       peak ~22 GB of 96, but it has never run above a 4-layer toy model.
#   Q2  How long does it take?  Three forward passes per layer instead of two,
#       and with compare_v1 on, two kernel passes per tensor. GPTQ was ~6 min.
#   Q3  What errors does it actually produce?  The validation ceilings were
#       re-derived from corruption signatures and are deliberately loose. This
#       run prints the real per-label maxima so they can be tightened on
#       evidence instead of guessed downward.
#   Q4  DOES GPTQv2 BEAT GPTQ HERE?  `compare_v1` runs alpha=0 on the identical
#       Hessian and stream for every tensor, so this is a like-for-like reading,
#       cleaner than two separate runs. If v2 does not win, the agreed
#       contingency triggers: AWQ attaches to the `gptq` technique instead and
#       the gptqv2 folder is dropped.
#
# Order, each step gated on the one before:
#   A. environment    our submission venv (bare `uv sync`, as the graders run it)
#   B. tests          the suite, in that venv
#   C. 0.6B smoke     structural problems surface in ~2 min, not ~25
#   D. 4B GPTQv2 40%  the real run, timed, with peak GPU memory sampled
#   E. report         per-label errors, v2-vs-v1, size_frac  <- SEND THIS BACK
#   F. decompress     plus a coherence check; catches catastrophe cheaply
#   G. 20% int3       optional, same code different recipe. Tests the int3 path
#                     and the new int3 ceiling. Doubles GPU time; run it only if
#                     D and E look right.
#
# No eval here. The paired eval against the base model is the end-of-week run,
# once AWQ is in and there is a final candidate to score.
#
# marimo: pure Python, no `!`/`%`; every top-level name assigned in one cell only.

# ---------------------------------------------------------------- cell 1: helpers
import json
import os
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
    """Poll nvidia-smi for peak memory while a long job runs. Q1 needs a
    number, not a guess, and torch.cuda.max_memory_allocated is unavailable
    from here because the run is a separate process."""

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
    """Long jobs: everything to a log file, print only the tail. A 4B GPTQv2
    run prints thousands of lines; the notebook should not hold them."""
    print(f"$ {cmd}\n  (log: {log})")
    sampler = GpuSampler() if sample_gpu else None
    if sampler:
        sampler.start()
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                           stdout=f, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    peak = sampler.stop() if sampler else 0
    print(f"(exit {p.returncode}, {mins:.1f} min"
          + (f", peak GPU {peak / 1024:.1f} GiB)" if peak else ")"))
    return {"rc": p.returncode, "minutes": round(mins, 2), "peak_gib": round(peak / 1024, 2)}


def tail(log, n=60, grep=None):
    lines = open(log, errors="replace").read().splitlines()
    if grep:
        lines = [l for l in lines if any(g in l for g in grep)]
    for l in lines[-n:]:
        print(l[:220])


def gpu_free():
    sh("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader")


# Include every prefix the run uses, or a warning is invisible. That is how the
# missing-processor-configs bug hid for a whole week in Week05.
GREP = ("[pipeline]", "[size]", "[validation]", "[loading]", "[vision]", "[artifact]",
        "[calib-v2]", "[calib]", "[gptqv2] {", "[gptqv2] captured", "[rtn]", "    ",
        "done in", "Error", "error", "Traceback", "WARN")

sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("free -g | head -2; df -h $HOME | tail -1")

# ---------------------------------------------------------------- cell 2: repo
REPO = Path.home() / "CS6013"
if REPO.exists():
    sh("git pull", cwd=REPO)
else:
    sh(f"git clone https://github.com/advay333/CS6013.git {REPO}")
WORK = REPO / "23B1225"
SUB40 = WORK / "Week06" / "Compression_40" / "Submission01"
SUB20 = WORK / "Week06" / "Compression_20" / "Submission01"
os.chdir(WORK)
for _d in ("logs", "results", "artifacts"):
    os.makedirs(_d, exist_ok=True)
ART = WORK / "artifacts"          # checkpoints live here; never inside a submission
sh("git log -1 --oneline", cwd=REPO)

assert (SUB40 / "compression" / "techniques" / "gptqv2" / "gptqv2.py").exists(), \
    "Week06 gptqv2 technique missing - is the branch pushed?"
assert (SUB40 / "compression" / "techniques" / "gptqv2" / "calibration_data"
        / "math_traces.jsonl").exists(), "calibration traces missing from gptqv2"
print("Week06 folders and gptqv2 technique present")

if "HF_TOKEN" in globals():       # define in a scratch cell; NEVER in this file
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

# ---------------------------------------------------------------- cell 3: A. environment
# uv commands need marimo's own uv variables stripped, or uv resolves the wrong
# Python (see the Week05 calibration notebook).
UV_ENV = ("env -u VIRTUAL_ENV -u UV_PYTHON -u UV_PROJECT_ENVIRONMENT -u PYTHONHOME "
          "-u PYTHONPATH UV_PYTHON_DOWNLOADS=automatic")
sh(f"{sys.executable} -m pip install -q -U uv")
sh(f"{UV_ENV} uv python install 3.12", check=True)

# A BARE `uv sync`, exactly what the graders' eval.sh runs. This also re-checks
# that the Week06 pyproject still resolves in a fresh clone.
sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB40, check=True)
SPY = str(SUB40 / ".venv" / "bin" / "python")
sh(f"{SPY} -c \"import sys, torch, transformers, safetensors; print(sys.version.split()[0], "
   f"'| torch', torch.__version__, '| transformers', transformers.__version__, "
   f"'| cuda ok', torch.cuda.is_available())\"")
# Expect: 3.12.x | torch 2.11.0+cu129 | transformers 5.16.1 | cuda ok True

# ---------------------------------------------------------------- cell 4: B. tests
# gptqmodel is a development-only oracle and is deliberately NOT in the
# submission's pyproject, so test_gptq_vs_reference skips here and the
# reference block of test_gptqv2 skips. Everything else must say ALL PASS.
for _t in ("test_codecs_roundtrip", "test_contracts", "test_validation", "test_packing",
           "test_pipeline_tiny", "test_grader_zeroing_compat", "test_rtn_equivalence",
           "test_gptq", "test_gptq_technique", "test_gptqv2", "test_gptqv2_technique"):
    print(f"{_t:<28}", sh(f"{SPY} tests/{_t}.py 2>&1 | tail -1", quiet=True).strip())

# ---------------------------------------------------------------- cell 5: C. 0.6B smoke
# Qwen3-0.6B is not size-representative of the 4B, so the size assertion is
# disabled with --target_pct 0 (Week05 bug 11). What this catches is structural:
# the driver, the hooks, the two streams, the artifact, the round trip.
SMOKE = ART / "w06_smoke06"
_r = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3-0.6B --checkpoint_path none "
                f"--output_path {SMOKE}/compressed --technique gptqv2 --target_pct 0",
                "logs/w06_smoke06_v2_compress.log", cwd=SUB40)
tail("logs/w06_smoke06_v2_compress.log", 40, grep=GREP)
assert _r["rc"] == 0, "0.6B gptqv2 compress failed; read the log before going further"

_r = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B "
                f"--checkpoint_path {SMOKE}/compressed --output_path {SMOKE}/restored",
                "logs/w06_smoke06_v2_decompress.log", cwd=SUB40, sample_gpu=False)
tail("logs/w06_smoke06_v2_decompress.log", 15)
assert _r["rc"] == 0, "0.6B decompress failed"

# ---------------------------------------------------------------- cell 6: D. 4B GPTQv2 at 40%
# The real run. --technique gptqv2 is explicit: compress.py still defaults to
# gptq, because the default must reproduce whatever we finally submit and that
# is not decided until Phase 3.
#
# Watch it from a terminal:
#   tail -f ~/CS6013/23B1225/logs/w06_gptqv2_40_compress.log
#
# Per-layer lines look like:
#   [gptqv2] layer  7 mlp.down_proj   int8_g128  gptqv2  v2-rtn=-0.0132  v2-v1=-0.0041  asym=0.0213
# v2-v1 NEGATIVE means the asymmetry term helped on that tensor. asym is
# ||dXXT||/||H||: it must be 0.0000 on layer 0 and grow with depth.
V2_40 = ART / "w06_gptqv2_40"
RUN40 = run_logged(f"{SPY} compress.py --model_name Qwen/Qwen3.5-4B --checkpoint_path none "
                   f"--output_path {V2_40}/compressed --technique gptqv2",
                   "logs/w06_gptqv2_40_compress.log", cwd=SUB40)
tail("logs/w06_gptqv2_40_compress.log", 60, grep=GREP)
sh(f"du -sh {V2_40}/compressed; ls -la {V2_40}/compressed")
print(json.dumps(RUN40))

# ---------------------------------------------------------------- cell 7: E. the report
# THIS IS THE CELL TO SEND BACK. Everything Q1-Q4 needs, in one block.
def report(compressed, run_stats, label):
    meta = json.loads((Path(compressed) / "compression_config.json").read_text())
    diag, summary = meta["diagnostics"]["per_tensor"], meta["diagnostics"]["summary"]
    print(f"===== {label} =====")
    print(f"Q1 peak GPU   : {run_stats['peak_gib']} GiB")
    print(f"Q2 wall time  : {run_stats['minutes']} min")
    print(f"   size_frac  : {100 * meta['size']['size_frac']:.3f}%  "
          f"(target denominator {meta['size']['denominator_gib']} GiB)")
    print(f"   technique  : {meta['technique']['name']}  alpha "
          f"{meta['technique']['config'].get('alpha')}  "
          f"calib {meta['technique']['config'].get('calib_batches')} batches / "
          f"{meta['technique']['config'].get('calib_tokens'):,} tokens")

    print("\nQ3 relative reconstruction error by storage label (ceilings are loose "
          "on purpose; these are what to tighten them to):")
    for _lab, _s in meta["validation"]["rel_error_by_label"].items():
        print(f"     {_lab:<6} n={_s['n']:>4}  median {_s['median']:.4f}  "
              f"max {_s['max']:.4f}  ceiling {_s['ceiling']}  "
              f"headroom {_s['ceiling'] / max(_s['max'], 1e-9):.1f}x")

    print(f"\nQ4 GPTQv2 vs GPTQ, identical Hessians and streams: {summary.get('v2_minus_v1')}")
    print(f"   referee    : {summary['gptqv2_chosen']} tensors took GPTQv2, "
          f"{summary['rtn_chosen']} fell back to RTN, "
          f"{summary['gptqv2_exceptions']} exceptions")
    print(f"   asymmetry  : {summary.get('asymmetry')}")

    # Depth is the whole premise: dXXT is zero at layer 0 and should grow.
    _by_depth = {}
    for _k, _d in diag.items():
        if _d.get("asymmetry") is None:
            continue
        _i = int(_k.split("layers.")[1].split(".")[0])
        _by_depth.setdefault(_i, []).append(_d["asymmetry"])
    print("\n   asymmetry by layer (must be 0.0000 at layer 0 and grow with depth):")
    for _i in sorted(_by_depth):
        if _i % 4 == 0 or _i == max(_by_depth):
            _v = _by_depth[_i]
            print(f"     layer {_i:>2}  mean {sum(_v) / len(_v):.4f}  max {max(_v):.4f}")

    _wins = [(_d["gptqv2_score"] - _d["gptq_score"], _k) for _k, _d in diag.items()
             if _d.get("gptq_score") is not None and _d.get("gptqv2_score") is not None]
    if _wins:
        _wins.sort()
        print(f"\n   best 5 tensors for GPTQv2 (v2 - v1, negative is better):")
        for _delta, _k in _wins[:5]:
            print(f"     {_delta:+.5f}  {_k.replace('model.language_model.', '')}")
        # Layer 0 is necessarily +0.00000: dXXT is zero there, so v2 IS v1.
        # Excluding it makes the worst list say something.
        _deep = [(_delta, _k) for _delta, _k in _wins
                 if int(_k.split("layers.")[1].split(".")[0]) > 0]
        print(f"   worst 5 BEYOND layer 0 (layer 0 is exactly 0 by construction, "
              f"{sum(1 for d, _ in _wins if d == 0.0)} tensors):")
        for _delta, _k in _deep[-5:]:
            print(f"     {_delta:+.5f}  {_k.replace('model.language_model.', '')}")
        _hurt = sum(1 for _delta, _ in _deep if _delta > 0)
        print(f"   of {len(_deep)} tensors beyond layer 0: {len(_deep) - _hurt} improved, "
              f"{_hurt} got worse")
    return meta


META40 = report(V2_40 / "compressed", RUN40, "GPTQv2 40% (w4g64_mixed)")

# ---------------------------------------------------------------- cell 8: F. decompress + coherence
_r = run_logged(f"{SPY} decompress.py --model_name Qwen-3.5-4B "
                f"--checkpoint_path {V2_40}/compressed --output_path {V2_40}/restored",
                "logs/w06_gptqv2_40_decompress.log", cwd=SUB40)
tail("logs/w06_gptqv2_40_decompress.log", 20)
assert _r["rc"] == 0, "decompress failed"

# Cheap catastrophe check: a coherent answer, greedy, no thinking. This is not
# an eval - it catches "the model is destroyed", nothing subtler.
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
Path("logs/w06_gen.py").write_text(GEN)
sh(f"{SPY} logs/w06_gen.py {V2_40}/restored")
# Expect something containing 391. Gibberish here means stop and report.

# ---------------------------------------------------------------- cell 9: G. 20% int3 (optional)
# Same code, w3g128_flat.json instead, priced at 19.356%. Worth running because
# it exercises the int3 path and the int3 ceiling - the provisional 0.60 would
# have aborted a valid run, which is what prompted the whole ceiling rework.
# Doubles GPU time. Only run this once cell 7 looks right.
DO_20 = True

if DO_20:
    sh(f"{UV_ENV} uv sync --python 3.12", cwd=SUB20, check=True)
    SPY20 = str(SUB20 / ".venv" / "bin" / "python")
    V2_20 = ART / "w06_gptqv2_20"
    RUN20 = run_logged(f"{SPY20} compress.py --model_name Qwen/Qwen3.5-4B "
                       f"--checkpoint_path none --output_path {V2_20}/compressed "
                       f"--technique gptqv2", "logs/w06_gptqv2_20_compress.log", cwd=SUB20)
    tail("logs/w06_gptqv2_20_compress.log", 60, grep=GREP)
    report(V2_20 / "compressed", RUN20, "GPTQv2 20% (w3g128_flat)")
    _r = run_logged(f"{SPY20} decompress.py --model_name Qwen-3.5-4B "
                    f"--checkpoint_path {V2_20}/compressed --output_path {V2_20}/restored",
                    "logs/w06_gptqv2_20_decompress.log", cwd=SUB20)
    sh(f"{SPY20} logs/w06_gen.py {V2_20}/restored")

# ---------------------------------------------------------------- cell 10: what to send back
# Paste back, in this order:
#   1. cell 4  - the test lines (every one should say ALL PASS or SKIP)
#   2. cell 6  - the tail, especially [validation] and [size]
#   3. cell 7  - the whole report block. This is the important one.
#   4. cell 8  - the generated answer
#   5. cell 9  - if you ran it
#
# What each answer changes:
#   peak GPU near 96 GiB      -> the driver needs to hold fewer streams
#   wall time over ~45 min    -> set compare_v1 false for production runs
#   int4/int8 max well under  -> tighten the ceilings to ~2x the observed max
#     the ceiling
#   v2_minus_v1 median >= 0   -> GPTQv2 is not earning its keep on the real
#                                model. Contingency: AWQ attaches to the gptq
#                                technique and gptqv2 is dropped. Say so and
#                                Phase 2 changes target.
#   asymmetry 0 beyond layer 0-> the fp stream is contaminated; a real bug
print("Send back cells 4, 6, 7, 8 (and 9 if run).")


# =====================================================================
# SUBMISSION - Week 06, both targets, GPTQv2
# =====================================================================
# Everything above validated the technique. Everything below publishes it.
#
#   H. preflight    the graders' own naming and layout rules, run on OUR paths
#                   BEFORE anything is published. Costs seconds, and a naming
#                   violation is an automatic zero.
#   I-0. serving    the graders' venv and the vLLM helpers (slow uv sync;
#                   deliberately not at the top, cells 1-9 never serve)
#   I. eval         RECOMMENDED. Neither artifact has ever been scored. The 20%
#                   one is int3, a regime we have never evaluated at any size.
#                   See the note on the cell.
#   J. push         you commit and push; the cell only tells you what must be in.
#   K. upload       publishes both checkpoints to Hugging Face. Guarded.
#   L. rehearsal    the graders' real eval.sh against the real GitHub + HF.
#   M. form         what to paste into the Google Form.
#
# IRREVERSIBLE STEPS, in order: pushing, uploading, submitting the form.
# Max ONE submission per compression target per week, and no resubmission
# except to fix a run that scored 0 on a requirements violation. There is no
# second attempt at 20% this week if the first one is bad.

# ---------------------------------------------------------------- cell H: preflight
# The naming rules below are transcribed from the graders' eval.sh (vendored at
# tests/fixtures/grader/, commit 31e1a8d), not from the PDF, because their code
# is what actually runs:
#   GitHub subdir  ^([^/]+)/(Week\d{2})/(Compression_[^/]+)/(Submission\d{2})/?$
#   HF repo name   ^(.+)-(Week\d{2})-Compression-?(\d+)-(Submission\d{2})$
#                  so Compression40 and Compression-40 are valid, Compression_40 is NOT
#   layout         compress.py decompress.py pyproject.toml README.md
#                  compression/ decompression/ with __init__.py in both
import re

ROLL = "23B1225"
GH_USER = "advay333"
HF_USER = "advay333"
WEEK = "Week06"
SUBMISSION = "Submission01"
BRANCH = "main"

SUBMIT = {
    "40": {"sub": SUB40, "art": ART / "w06_gptqv2_40"},
    "20": {"sub": SUB20, "art": ART / "w06_gptqv2_20"},
}

GH_SUBDIR_RE = re.compile(r"^([^/]+)/(Week\d{2})/(Compression_[^/]+)/(Submission\d{2})/?$")
HF_NAME_RE = re.compile(r"^(.+)-(Week\d{2})-Compression-?(\d+)-(Submission\d{2})$")
REQ_FILES = ("compress.py", "decompress.py", "pyproject.toml", "README.md",
             "compression/__init__.py", "decompression/__init__.py")
REQ_DIRS = ("compression", "decompression")
# Exactly what belongs in a checkpoint: enough to load, decompress and evaluate,
# and nothing else. No README, no source, no notebooks, no logs.
CKPT_ALLOWED = {
    "model.safetensors", "compression_config.json", "config.json",
    "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "chat_template.json", "tokenizer.model",
    "preprocessor_config.json", "video_preprocessor_config.json",
    "processor_config.json",
}

PREFLIGHT_OK = True


def preflight(target, info):
    global PREFLIGHT_OK
    problems, notes = [], []
    sub, comp = info["sub"], info["art"] / "compressed"

    gh_subdir = f"{ROLL}/{WEEK}/Compression_{target}/{SUBMISSION}"
    gh_url = f"https://github.com/{GH_USER}/CS6013/tree/{BRANCH}/{gh_subdir}"
    hf_name = f"{ROLL}-{WEEK}-Compression{target}-{SUBMISSION}"
    hf_url = f"https://huggingface.co/{HF_USER}/{hf_name}"

    if not GH_SUBDIR_RE.match(gh_subdir):
        problems.append(f"GitHub subdir fails the graders' regex: {gh_subdir}")
    if not HF_NAME_RE.match(hf_name):
        problems.append(f"HF repo name fails the graders' regex: {hf_name}")

    if not sub.is_dir():
        problems.append(f"submission folder missing: {sub}")
    else:
        for _r in REQ_FILES:
            if not (sub / _r).is_file():
                problems.append(f"missing required file {_r}")
        for _r in REQ_DIRS:
            if not (sub / _r).is_dir():
                problems.append(f"missing required directory {_r}/")

    # The defaults must reproduce the submitted artifact with no extra flags.
    _src = (sub / "compress.py").read_text(encoding="utf-8") if (sub / "compress.py").is_file() else ""
    _tech = re.search(r'DEFAULT_TECHNIQUE = "([^"]+)"', _src)
    _pct = re.search(r"TARGET_PCT = ([\d.]+)", _src)
    if not _tech or _tech.group(1) != "gptqv2":
        problems.append(f"compress.py DEFAULT_TECHNIQUE is {_tech and _tech.group(1)!r}, "
                        f"but the artifact was built with gptqv2")
    if not _pct or float(_pct.group(1)) != float(target):
        problems.append(f"compress.py TARGET_PCT is {_pct and _pct.group(1)}, expected {target}")

    # No token may ever be committed.
    for _f in sub.rglob("*"):
        if _f.is_file() and _f.suffix in (".py", ".json", ".toml", ".md") \
                and "calibration_data" not in str(_f):
            _txt = _f.read_text(encoding="utf-8", errors="replace")
            if re.search(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}", _txt):
                problems.append(f"POSSIBLE TOKEN COMMITTED in {_f.relative_to(sub)}")

    if not comp.is_dir():
        problems.append(f"compressed checkpoint missing: {comp}")
    else:
        _names = {f.name for f in comp.iterdir() if f.is_file()}
        _extra = sorted(_names - CKPT_ALLOWED)
        if _extra:
            problems.append(f"checkpoint contains files that do not belong: {_extra}")
        for _need in ("model.safetensors", "compression_config.json", "config.json",
                      "tokenizer_config.json"):
            if _need not in _names:
                problems.append(f"checkpoint missing {_need}")
        if not (_names & {"chat_template.jinja", "chat_template.json"}):
            problems.append("checkpoint has no chat template")
        for _need in ("preprocessor_config.json", "video_preprocessor_config.json"):
            if _need not in _names:
                problems.append(f"checkpoint missing {_need} (Week05 bug 7)")

        _meta = json.loads((comp / "compression_config.json").read_text())
        _frac = 100 * _meta["size"]["size_frac"]
        if _frac > float(target):
            problems.append(f"OVER TARGET: {_frac:.3f}% > {target}%")
        notes.append(f"size_frac {_frac:.3f}% of {target}%  "
                     f"(margin {float(target) - _frac:.3f} points)")
        notes.append(f"technique {_meta['technique']['name']} "
                     f"alpha {_meta['technique']['config'].get('alpha')}")
        notes.append(f"fallback_used {_meta['fallback_used']}")
        if _meta["fallback_used"]:
            problems.append("fallback_used is true: this artifact is NOT the technique we think")

    print(f"\n--- Compression_{target} ---")
    print(f"  GitHub : {gh_url}")
    print(f"  HF     : {hf_url}")
    for _n in notes:
        print(f"  {_n}")
    if problems:
        PREFLIGHT_OK = False
        for _p in problems:
            print(f"  FAIL  {_p}")
    else:
        print("  PASS  naming, layout, defaults, checkpoint contents, size")
    return {"gh_url": gh_url, "hf_name": hf_name, "hf_url": hf_url}


URLS = {_t: preflight(_t, _i) for _t, _i in SUBMIT.items()}
print("\nPREFLIGHT", "OK" if PREFLIGHT_OK else "FAILED - fix before publishing anything")
assert PREFLIGHT_OK, "preflight failed; nothing below should run"

# ---------------------------------------------------------------- cell I-0: serving environment
# Cells 1-9 never served anything, so the graders' venv and the vLLM helpers are
# set up here rather than at the top: `uv sync --extra cuda129` is slow and the
# validation half of this notebook does not need it. Run this before cell I.
#
# The graders' venv has vLLM built for CUDA 13 while their torch is cu129;
# libcudart.so.13 lives inside the venv but not on the loader path, so the
# server process needs LD_LIBRARY_PATH pointed at it (Week05, section 7).
import requests

GRADER_REPO = Path.home() / "CS6013Fall_ProjectEval"
if not (GRADER_REPO / ".venv" / "bin" / "python").exists():
    if not GRADER_REPO.exists():
        sh(f"git clone https://github.com/apd10/CS6013Fall_ProjectEval.git {GRADER_REPO}",
           check=True)
    sh("git fetch -q && git checkout -q 31e1a8d", cwd=GRADER_REPO)
    sh(f"{UV_ENV} uv sync --python 3.12 --extra cuda129", cwd=GRADER_REPO, check=True)
GPY = str(GRADER_REPO / ".venv" / "bin" / "python")
CU13 = sorted({str(_p.parent) for _p in (GRADER_REPO / ".venv").rglob("libcudart.so.13*")})
SERVER_ENV = {"LD_LIBRARY_PATH": os.pathsep.join(CU13 + [os.environ.get("LD_LIBRARY_PATH", "")])}
print("graders' python:", GPY, "| CUDA 13 runtime:", CU13)
assert CU13, "libcudart.so.13 not found in the graders' venv; the server will not start"


def kill_stale():
    """Stale engines hold VRAM and the next server then fails to allocate."""
    sh("pkill -f 'vllm.entrypoints' || true")
    sh("pkill -f 'VLLM::EngineCore' || true")
    time.sleep(5)
    gpu_free()


def serve_like_graders(python, model, extra_env, port=8000, log="logs/w06_vllm.log",
                       gpu_util=0.80, max_num_seqs=64, wait_s=1800):
    """The graders' eval.sh launch line; only the memory knobs differ.
    --gpu-memory-utilization is a fraction of TOTAL VRAM; 0.80 is safe here."""
    cmd = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", "qwen-3.5-4b", "--tensor-parallel-size", "1",
           "--dtype", "bfloat16", "--max-model-len", "33000", "--language-model-only",
           "--port", str(port), "--gpu-memory-utilization", str(gpu_util),
           "--max-num-seqs", str(max_num_seqs)]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")   # FlashInfer JIT needs nvcc
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    env.update(extra_env)
    print(" ".join(cmd))
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for i in range(wait_s // 10):
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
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
    return p


def stop_server(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    time.sleep(5)
    print("server stopped")


# ---------------------------------------------------------------- cell I: eval first
# READ THIS BEFORE SKIPPING IT.
#
# Neither artifact has been scored. Week04 scored 1.6/10 on the leaderboard
# while scoring 0.77 on our local MATH-500, so local numbers do not predict the
# leaderboard - but they do catch a broken artifact, and "17 * 23 = 391" does
# not. The 40% artifact is a better-calibrated version of a recipe that scored
# 6.4/10, so its risk is low. THE 20% ARTIFACT IS DIFFERENT: int3 is a regime
# we have never evaluated at any size, the literature puts 3-bit at >7% loss on
# reasoning tasks, and there is no second 20% submission this week.
#
# ~35-45 min per target. Skip only if you are out of time and accept the risk.
DO_EVAL = True
EVAL_SETS = [("aime24", "aime24"), ("aime25", "aime25"), ("math500_hard", "math500hard")]
BASE_TRACES = {"aime24": "w05t_base_aime24", "aime25": "w05t_base_aime25",
               "math500_hard": "w05t_base_math500hard"}

if DO_EVAL:
    for _target, _info in SUBMIT.items():
        kill_stale()
        _server = serve_like_graders(GPY, _info["art"] / "restored", SERVER_ENV,
                                     log=f"logs/w06_vllm_{_target}.log")
        assert _server is not None, f"vLLM failed to serve the {_target}% model"
        for _ds, _short in EVAL_SETS:
            _tag = f"w06e_gptqv2{_target}_{_short}"
            sh(f"{GPY} tools/generate_traces.py --dataset {_ds} --samples 1 "
               f"--concurrency 64 --output results/{_tag}.json", quiet=True)
            _s = json.load(open(f"results/{_tag}.json"))["summary"]
            print(json.dumps({_k: _s[_k] for _k in
                              ("dataset", "n", "accuracy", "truncation_rate",
                               "mean_completion_tokens") if _k in _s}))
        stop_server(_server)

    # Paired against the base model's seed-42 traces from the Week05 calibration
    # run - the identical request. McNemar plus the termination-vs-reasoning
    # decomposition; independent-sample intervals would waste the pairing.
    for _target in SUBMIT:
        print(f"\n===== Compression_{_target} vs base =====")
        for _ds, _short in EVAL_SETS:
            _base = BASE_TRACES[_ds]
            _b = json.load(open(f"results/{_base}.json"))
            _b["records"] = [_r for _r in _b["records"] if _r["seed"] == 42]
            json.dump(_b, open(f"results/{_base}_seed42.json", "w"))
            sh(f"{GPY} evaluation/compare_runs.py results/{_base}_seed42.json "
               f"results/w06e_gptqv2{_target}_{_short}.json")

# STOP HERE and look at the numbers before going further. What to check:
#   accuracy vs base        40%: expect close. 20%: a real drop is expected;
#                           a collapse (near zero, or parse_rate << base) is not.
#   truncation_rate         our known failure mode. A large rise means the
#                           model is rambling and overrunning the 32K budget.
#   accuracy given parsed   if this holds and only parse_rate falls, the loss is
#                           termination, not reasoning - the Week04 signature.

# ---------------------------------------------------------------- cell J: push
# You commit and push, not this notebook. What has to be in the commit:
#   Week06/Compression_20/Submission01/   complete
#   Week06/Compression_40/Submission01/   complete
#   both compress.py with DEFAULT_TECHNIQUE = "gptqv2"   (checked in cell H)
# Nothing under Week05/ may change. Artifacts are never committed.
sh("git status --porcelain", cwd=REPO)
sh("git log -1 --oneline", cwd=REPO)
for _t, _i in SUBMIT.items():
    _rel = f"23B1225/{WEEK}/Compression_{_t}/{SUBMISSION}"
    print(f"Compression_{_t}: tracked files under {_rel}:",
          len(sh(f"git ls-files {_rel} | wc -l", cwd=REPO, quiet=True).strip().splitlines() or [0]))
print("\nPush before cell K: the graders clone from GitHub, not from this disk.")

# ---------------------------------------------------------------- cell K: upload (GUARDED)
# Publishing. Nothing runs until you set this yourself. The repos are PUBLIC by
# requirement. Upload only the compressed directory - no README, no source.
DO_UPLOAD = False

if DO_UPLOAD:
    from huggingface_hub import HfApi

    _api = HfApi(token=os.environ.get("HF_TOKEN"))
    for _target, _info in SUBMIT.items():
        _name = URLS[_target]["hf_name"]
        _repo = f"{HF_USER}/{_name}"
        _api.create_repo(_repo, repo_type="model", private=False, exist_ok=True)
        _api.upload_folder(folder_path=str(_info["art"] / "compressed"),
                           repo_id=_repo, repo_type="model",
                           commit_message=f"{WEEK} {_target}% GPTQv2")
        print(f"uploaded {_repo}")
        print("  files on the hub:", sorted(_api.list_repo_files(_repo)))
    # Re-read from the hub and confirm the graders will measure what we measured.
    for _target in SUBMIT:
        _repo = f"{HF_USER}/{URLS[_target]['hf_name']}"
        _files = set(HfApi().list_repo_files(_repo))
        _bad = sorted(f for f in _files if f.split("/")[-1] not in CKPT_ALLOWED
                      and not f.startswith("."))
        print(f"{_repo}: {'clean' if not _bad else 'UNEXPECTED FILES ' + str(_bad)}")

# ---------------------------------------------------------------- cell L: eval.sh rehearsal (GUARDED)
# The graders' own script, against the real GitHub folder and the real HF repo.
# The only check that exercises the whole chain the way they will: sparse clone,
# hf download, size measurement, vision zeroing, BARE `uv sync`, decompress with
# the invalid model name "Qwen-3.5-4B", vLLM, eval.
#
# Requires cells J and K: it reads from GitHub and Hugging Face, not from disk.
# Needs GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell, never in this file.
#
# TWO THINGS THAT ARE EASY TO GET WRONG, both learned the hard way:
#
# 1. STRIP MARIMO'S UV VARIABLES. eval.sh runs `uv sync --extra cuda129` itself.
#    With VIRTUAL_ENV / UV_PROJECT_ENVIRONMENT still pointing at marimo's
#    environment, uv resolves the wrong Python and exits 2; `set -e` then kills
#    eval.sh immediately after its [config] banner, with no other message.
#
# 2. THE INPUT CSV USES THE GOOGLE FORM HEADERS, not the lowercase ones in the
#    RESULTS csv. eval.sh reads the input with
#        norm.get("Roll no."), norm.get("Compression Target"),
#        norm.get("GitHub URL"), norm.get("HuggingFace URL")
#    and SILENTLY SKIPS any row whose GitHub/HF cell comes back empty - so a
#    snake_case header produces "Found 0 submissions" and a clean exit, which
#    looks like success. Watch for the "Found 2 submissions" line.
DO_GRADER_EVAL = False

if DO_GRADER_EVAL:
    _csv = GRADER_REPO / "rehearsal_week06.csv"
    _rows = "".join(
        f"1/1/2026 0:00:00,x@iitb.ac.in,rehearsal,{ROLL},{_t}%,"
        f"{URLS[_t]['gh_url']},{URLS[_t]['hf_url']},No,yes\n"
        for _t in sorted(SUBMIT, reverse=True))
    _csv.write_text(
        "Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,"
        "HuggingFace URL,Are you submitting this model for Track 2? ,"
        "You must sign the honor code pledge for every submission. \n" + _rows,
        encoding="utf-8")
    print(_csv.read_text())

    # marimo's uv variables must not reach eval.sh (see note 1 above).
    _env = {_k: _v for _k, _v in os.environ.items()
            if _k not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT",
                          "PYTHONHOME", "PYTHONPATH")}
    for _k in ("GITHUB_USERNAME", "GITHUB_TOKEN"):
        if _k in globals():
            _env[_k] = globals()[_k]
    assert _env.get("GITHUB_USERNAME") and _env.get("GITHUB_TOKEN"), \
        "set GITHUB_USERNAME / GITHUB_TOKEN in a scratch cell first"
    _env.update(WEEK="6", LIMIT="30", MAX_CONCURRENCY="30",
                VLLM_USE_FLASHINFER_SAMPLER="0",          # FlashInfer JIT needs nvcc
                VLLM_GPU_MEMORY_UTILIZATION="0.80",       # fraction of TOTAL VRAM
                VLLM_MAX_NUM_SEQS="50",
                LD_LIBRARY_PATH=SERVER_ENV["LD_LIBRARY_PATH"],
                SLACK_WEBHOOK_URL=os.environ.get("SLACK_WEBHOOK_URL", ""))

    _rc = run_logged("bash eval.sh rehearsal_week06.csv rehearsal_week06.results.csv "
                     "--week 6 --interact", "logs/w06_grader_evalsh.log",
                     cwd=GRADER_REPO, env=_env)
    # No grep. A narrow filter hid the real error the first time this ran, which
    # is the same way the missing-processor-configs bug hid in Week05.
    tail("logs/w06_grader_evalsh.log", 100)
    _res = GRADER_REPO / "rehearsal_week06.results.csv"
    if _res.exists():
        print("\n" + _res.read_text())

    # Both rows must read status=ok, and their size_frac must equal ours to the
    # digit: 0.368006 for 40%, 0.193560 for 20%. A mismatch means they are
    # measuring something we are not.

# ---------------------------------------------------------------- cell M: the form
# Nothing is submitted until the Google Form is. One submission per target per
# week; no duplicates; resubmission only to fix a run that scored 0 on a
# requirements violation.
for _target in sorted(SUBMIT, reverse=True):
    print(f"\n=== Compression target {_target}% ===")
    print(f"  Roll number      : {ROLL}")
    print(f"  GitHub URL       : {URLS[_target]['gh_url']}")
    print(f"  HuggingFace URL  : {URLS[_target]['hf_url']}")
    print(f"  Track            : 1 and 2  (weight-only uniform affine group")
    print(f"                     quantisation; no act-order permutation, no")
    print(f"                     sparsity indices, no codebooks)")
    print(f"  Honor pledge     : yes, per submission")
print("""
Before you submit, confirm:
  [ ] pushed, and the GitHub URL opens the SubmissionNN folder on the branch above
  [ ] both HF repos are PUBLIC and contain only the checkpoint files
  [ ] cell H printed PREFLIGHT OK
  [ ] cell L printed status=ok for both rows, with matching size_frac
  [ ] you looked at cell I's accuracy numbers and accept them
  [ ] nothing under Week05/ changed
""")
