#!/usr/bin/env python3
"""Vocabulary census: which embedding rows an English maths model actually needs.

    python tools/vocab_census.py                  # writes data/vocab/*

The tied embedding (= lm_head) is 248320 x 2560 = 636M params, 15% of what the
graders count. Qwen3.5's vocabulary is heavily multilingual; the hidden set is
English maths (user, 2026-10-01). Rows that English maths never touches can be
dropped from the artifact and restored as a fixed fill vector at decompression
(WEEK07_PLAN.md, Phase 2 / Phase 4). This tool decides WHICH rows to keep; it
does not decide the fill (that needs hidden states: MoLab Run 1).

Every embedding row is classified from the token's raw bytes (byte-level BPE):
  special    an added/special token (chat, thinking, vision, tool markers)
  ascii      every byte < 0x80
  latin_sym  valid UTF-8, every char in Latin / Greek / punctuation / maths /
             symbol blocks
  foreign    contains a char from any other script (CJK, Cyrillic, Arabic, ...)
  fragment   not valid UTF-8 on its own (a piece of a multi-byte character);
             classified by its lead byte: pieces of Latin/Greek/symbol
             characters (or with no lead byte at all) are frag_keep, pieces of
             other scripts are frag_foreign
  padding    rows beyond the tokenizer (248070..248319): never produced

Keep policies (all three written to data/vocab/keep_ids_<policy>.json):
  conservative  special + ascii + latin_sym + frag_keep + observed
  strict        special + ascii + Greek/maths/punctuation (no accented Latin
                letters) + frag_keep + observed
  usage         floor + observed + every id seen >= EXTRA_MIN_COUNT times in
                large English maths corpora (NuminaMath-1.5, an OpenR1-Math
                shard; pinned). floor = special + single-byte tokens + Greek/
                maths/punctuation. Half the vocabulary is ASCII (much of it
                code), so the rule-based policies keep 52-58% of rows; usage
                keeps ~25%.

"observed" = every token id that occurs when tokenising the problem pools, the
graders' prompt, the existing calibration traces, and every completion in
results/ (base AND compressed models). Observed ids are kept whatever their
class, and the census reports any observed id that the class rules alone would
have dropped - that list is the evidence the rules are safe.

Risk of the usage policy, measured leave-one-out: rebuild the keep set without
corpus C and count C's tokens that would hit a dropped row. That is the
estimate for text we have never seen - the hidden set's problems (input side)
and our models' future completions (output side).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "vocab"
EMBED_ROWS = 248320          # config text_config.vocab_size (embedding rows)
# The Week06 calibration traces. The gptqv2 copy was removed on 2026-10-04 (its
# default now downloads the Week07 pool from HF); the gptq technique's copy is
# byte-identical (sha256 76e1c2b5...), so the census inputs are unchanged.
CALIB = (ROOT / "Week07" / "Compression_20" / "Submission01" / "compression" / "techniques"
         / "gptq" / "calibration_data" / "math_traces.jsonl")

# Allowed code-point blocks for an English maths text (inclusive ranges).
_GREEK_MATH_PUNCT = [
    (0x0300, 0x036F),   # combining diacriticals (used by LaTeX-ish unicode)
    (0x0370, 0x03FF),   # Greek
    (0x2000, 0x206F),   # general punctuation
    (0x2070, 0x209F),   # super/subscripts
    (0x20A0, 0x20CF),   # currency
    (0x20D0, 0x20FF),   # combining marks for symbols
    (0x2100, 0x214F),   # letterlike
    (0x2150, 0x218F),   # number forms
    (0x2190, 0x21FF),   # arrows
    (0x2200, 0x22FF),   # mathematical operators
    (0x2300, 0x23FF),   # misc technical
    (0x2460, 0x24FF),   # enclosed alphanumerics
    (0x2500, 0x257F),   # box drawing
    (0x25A0, 0x25FF),   # geometric shapes
    (0x2600, 0x26FF),   # misc symbols
    (0x2700, 0x27BF),   # dingbats (check marks)
    (0x27C0, 0x27FF),   # misc maths A, supplemental arrows A
    (0x2900, 0x2AFF),   # supplemental arrows B, misc maths B, supplemental operators
    (0x2B00, 0x2BFF),   # misc symbols and arrows
    (0xFB00, 0xFB06),   # Latin ligatures (fi, fl)
    (0xFE00, 0xFE0F),   # variation selectors
    (0x1D400, 0x1D7FF),  # mathematical alphanumeric symbols
]
_LATIN_LETTERS = [
    (0x00A0, 0x00FF),   # Latin-1 supplement (incl. NBSP, degree, plus-minus, x, /)
    (0x0100, 0x024F),   # Latin extended A/B
    (0x0250, 0x02FF),   # IPA, spacing modifier letters
    (0x1E00, 0x1EFF),   # Latin extended additional
    (0x2C60, 0x2C7F), (0xA720, 0xA7FF),   # Latin extended C/D
]
# Latin-1 supplement characters that are maths/punctuation, kept even in strict.
_LATIN1_SYMBOLS = set(" °±²³·¹¼½¾×÷"
                      "¬§¶«»´¨¯µ")


def _in(cp: int, ranges) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def char_class(ch: str) -> str:
    cp = ord(ch)
    if cp < 0x80:
        return "ascii"
    if ch in _LATIN1_SYMBOLS or _in(cp, _GREEK_MATH_PUNCT):
        return "sym"
    if _in(cp, _LATIN_LETTERS):
        return "latin"
    return "foreign"


# UTF-8 lead bytes whose characters are all outside the allowed blocks.
#   D0-DF  U+0400-07FF  Cyrillic, Armenian, Hebrew, Arabic, Syriac, ...
#   E0     U+0800-0FFF  Indic, Thai, Tibetan, ...
#   E3-EE  U+3000-EFFF  CJK, Hangul, Yi, private use
#   F1-F4  planes 4-16
# Ambiguous leads (E1, E2, EF, F0) are kept: they also cover Latin extended,
# every maths/symbol block, ligatures and the maths alphanumerics.
_FOREIGN_LEADS = set(range(0xD0, 0xE0)) | {0xE0} | set(range(0xE3, 0xEF)) | set(range(0xF1, 0xF5))


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE alphabet (what Qwen's tokenizer.json uses)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def classify_token(raw: bytes) -> tuple[str, bool]:
    """(class, strict_ok). strict_ok is False only for accented-Latin letters."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        leads = [b for b in raw if b >= 0xC0]
        if any(b in _FOREIGN_LEADS for b in leads):
            return "frag_foreign", False
        return "frag_keep", True
    classes = {char_class(c) for c in text}
    if "foreign" in classes:
        return "foreign", False
    if classes <= {"ascii"}:
        return "ascii", True
    return "latin_sym", "latin" not in classes


def find_tokenizer() -> Path:
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/tokenizer.json"))
    if not hits:
        raise SystemExit("Qwen3.5-4B tokenizer.json not in the HF cache")
    return Path(hits[0])


# ------------------------------------------------------------------ corpora
def corpus_texts() -> dict[str, list[str]]:
    """Every text we can tokenise, grouped by where it came from."""
    import yaml

    out: dict[str, list[str]] = {}
    instr = yaml.safe_load((ROOT / "tests" / "fixtures" / "grader" / "eval_config.yaml")
                           .read_text(encoding="utf-8"))["math_instruction"]
    out["grader_prompt"] = [instr + "\n\nProblem:\n"]
    for pool in ("dev_eval", "train"):
        rows = [json.loads(line) for line in (ROOT / "data" / "pools" / f"{pool}.jsonl")
                .read_text(encoding="utf-8").splitlines() if line.strip()]
        out[f"{pool}_problems"] = [r["problem"] + "\n" + r["answer"] for r in rows]
    if CALIB.is_file():
        out["calibration_traces"] = [json.loads(l)["text"] for l in
                                     CALIB.read_text(encoding="utf-8").splitlines() if l.strip()]
    base, comp = [], []
    for f in sorted((ROOT / "results").glob("*.json")):
        # Week07+ traces (w07t_*) enter ONLY through --traces. They live in
        # results/ when synced locally, and the dev ones must never count as
        # "observed": pruning is measured on them (a first v2 run did exactly
        # that and was discarded).
        if f.name.startswith("w07t_"):
            continue
        try:
            recs = json.loads(f.read_text(encoding="utf-8")).get("records", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        texts = [r["text"] for r in recs if isinstance(r, dict) and r.get("text")]
        (base if "base" in f.name or "baseline" in f.name else comp).extend(texts)
    out["base_completions"] = base
    out["compressed_completions"] = comp
    return out


# Large English maths corpora, pinned. Ids seen at least EXTRA_MIN_COUNT times
# here are kept by the usage policy even if our own corpora never produced them:
# they cover the long tail of words a hidden problem might use.
EXTRA = [
    ("numinamath_1.5", "AI-MO/NuminaMath-1.5", "1b05109f9e5c1ad06c0663519502416c30b300f8",
     [f"data/train-0000{i}-of-00003.parquet" for i in range(3)], ("problem", "solution")),
    ("openr1_math_shard0", "open-r1/OpenR1-Math-220k", "e4e141ec9dea9f8326f4d347be56105859b2bd68",
     ["data/train-00000-of-00010.parquet"], ("problem", "generations")),
]
EXTRA_MIN_COUNT = 2


def extra_corpora():
    """(name, texts) per external corpus; non-English texts dropped with the
    same test the problem pools use."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, str(ROOT / "tools"))
    from build_pools import _FOREIGN

    for name, repo, rev, files, cols in EXTRA:
        texts = []
        for f in files:
            table = pq.read_table(hf_hub_download(repo, f, repo_type="dataset", revision=rev),
                                  columns=list(cols))
            for row in table.to_pylist():
                for c in cols:
                    v = row[c]
                    for t in (v if isinstance(v, list) else [v]):
                        if t and not _FOREIGN.search(t):
                            texts.append(t)
        yield name, texts


def encode_counts(tok, items: list[str], keep_sets: bool) -> tuple[Counter, list[set]]:
    c: Counter = Counter()
    sets = []
    for i in range(0, len(items), 512):
        for enc in tok.encode_batch(items[i:i + 512], add_special_tokens=False):
            c.update(enc.ids)
            if keep_sets:
                sets.append(set(enc.ids))
    return c, sets


def report_corpus(name: str, items: list[str], c: Counter) -> dict:
    print(f"[vocab] {name:<24} {len(items):>8} texts {sum(c.values()):>13,} tokens "
          f"{len(c):>7,} distinct ids", flush=True)
    return {"texts": len(items), "tokens": sum(c.values()), "distinct": len(c)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no_extra", action="store_true", help="skip the large external corpora")
    ap.add_argument("--traces", nargs="*", default=[],
                    help="extra base-model trace files (generate_traces output), e.g. the Run 1A "
                         "TRAIN shards; added as the corpus run1_train_completions. Never the dev "
                         "traces: pruning is measured on those")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok_path = find_tokenizer()
    tok = Tokenizer.from_file(str(tok_path))
    n_tok = tok.get_vocab_size(with_added_tokens=True)
    added = tok.get_added_tokens_decoder()
    inv = {v: k for k, v in bytes_to_unicode().items()}

    cls: dict[int, str] = {}
    strict_ok: dict[int, bool] = {}
    vocab = tok.get_vocab(with_added_tokens=False)
    for s, i in vocab.items():
        raw = bytes(inv[c] for c in s)
        cls[i], strict_ok[i] = classify_token(raw)
    for i in added:
        cls[i], strict_ok[i] = "special", True
    for i in range(n_tok, EMBED_ROWS):
        cls[i], strict_ok[i] = "padding", False
    missing = [i for i in range(EMBED_ROWS) if i not in cls]
    if missing:
        raise SystemExit(f"{len(missing)} ids unclassified, e.g. {missing[:5]}")

    def single_byte(i):
        t = tok.id_to_token(i)
        return t is not None and len(t) == 1 and cls[i] != "special"

    # Always kept, whatever usage says: chat/thinking markers, the 256 byte
    # tokens (any text can still be spelled), and Greek / maths / punctuation.
    floor = {i for i, k in cls.items() if k == "special" or single_byte(i)
             or (k == "latin_sym" and strict_ok[i])}

    in_domain = corpus_texts()
    if a.traces:
        in_domain["run1_train_completions"] = [
            r["text"] for f in a.traces
            for r in json.loads(Path(f).read_text(encoding="utf-8"))["records"]
            if r.get("text") and not r.get("skipped")]
    counts: dict[str, Counter] = {}
    per_text: dict[str, list[set]] = {}
    per_corpus = {}
    for name, items in in_domain.items():
        counts[name], per_text[name] = encode_counts(tok, items, keep_sets=name.endswith("problems"))
        per_corpus[name] = report_corpus(name, items, counts[name])
    extra_counts: Counter = Counter()
    if not a.no_extra:
        for name, items in extra_corpora():
            c, _ = encode_counts(tok, items, keep_sets=False)
            extra_counts.update(c)
            per_corpus[name] = report_corpus(name, items, c)
    extra_ids = {i for i, n in extra_counts.items() if n >= EXTRA_MIN_COUNT}

    observed: Counter = Counter()
    for c in counts.values():
        observed.update(c)
    obs = set(observed)

    rule_cons = {i for i, k in cls.items() if k in ("special", "ascii", "latin_sym", "frag_keep")}
    rule_strict = {i for i, k in cls.items()
                   if k in ("special", "ascii", "frag_keep") or (k == "latin_sym" and strict_ok[i])}
    keep = {"conservative": sorted(rule_cons | obs), "strict": sorted(rule_strict | obs),
            "usage": sorted(floor | obs | extra_ids)}

    # Leave-one-out: had corpus C been unseen, how much of it would have hit a
    # dropped row under the usage policy? The honest estimate of the risk for
    # text we have never seen (the hidden set, and our own future completions).
    loo = {}
    for name in counts:
        others: Counter = Counter()
        for other, c in counts.items():
            if other != name:
                others.update(c)
        kept = floor | set(others) | extra_ids
        c = counts[name]
        miss = {i: n for i, n in c.items() if i not in kept}
        entry = {"tokens": sum(c.values()), "missed_tokens": sum(miss.values()),
                 "missed_rate": sum(miss.values()) / max(1, sum(c.values())),
                 "missed_distinct": len(miss),
                 "top_missed": [(tok.id_to_token(i), n) for i, n in
                                sorted(miss.items(), key=lambda kv: -kv[1])[:15]]}
        if per_text[name]:
            entry["texts"] = len(per_text[name])
            entry["texts_affected"] = sum(1 for ids in per_text[name] if ids - kept)
        loo[name] = entry

    def outside(rule):
        ids = sorted(obs - rule, key=lambda i: -observed[i])
        return [{"id": i, "class": cls[i], "count": observed[i],
                 "token": tok.id_to_token(i)} for i in ids]

    by_class = Counter(cls.values())
    census = {
        "tokenizer": str(tok_path.parent.name),
        "embedding_rows": EMBED_ROWS, "tokenizer_size": n_tok, "special_tokens": len(added),
        "rows_by_class": dict(sorted(by_class.items())),
        "corpora": per_corpus,
        "extra_min_count": EXTRA_MIN_COUNT,
        "floor_rows": len(floor),
        "observed_distinct_ids": len(obs),
        "observed_by_class": dict(Counter(cls[i] for i in obs)),
        "extra_ids": len(extra_ids), "extra_ids_not_observed": len(extra_ids - obs),
        "observed_outside_rules": {"conservative": outside(rule_cons)[:200],
                                   "strict": outside(rule_strict)[:200]},
        "leave_one_out_usage": loo,
        "kept_rows": {k: len(v) for k, v in keep.items()},
        "dropped_rows": {k: EMBED_ROWS - len(v) for k, v in keep.items()},
        "kept_fraction": {k: round(len(v) / EMBED_ROWS, 4) for k, v in keep.items()},
        "params_removed": {k: (EMBED_ROWS - len(v)) * 2560 for k, v in keep.items()},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "census.json").write_text(json.dumps(census, indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8", newline="\n")
    for k, ids in keep.items():
        (out / f"keep_ids_{k}.json").write_text(
            json.dumps({"policy": k, "rows": EMBED_ROWS, "kept": len(ids), "ids": ids}) + "\n",
            encoding="utf-8", newline="\n")
    print(json.dumps({k: census[k] for k in ("rows_by_class", "floor_rows", "observed_distinct_ids",
                                              "extra_ids", "extra_ids_not_observed",
                                              "kept_rows", "kept_fraction")}, indent=1))
    for name, e in loo.items():
        aff = f", texts affected {e['texts_affected']}/{e['texts']}" if "texts" in e else ""
        print(f"[vocab] leave-one-out {name:<24} missed {e['missed_tokens']:>7,} of "
              f"{e['tokens']:>11,} tokens ({100 * e['missed_rate']:.4f}%){aff}  "
              f"top {e['top_missed'][:6]}")


if __name__ == "__main__":
    sys.exit(main())
