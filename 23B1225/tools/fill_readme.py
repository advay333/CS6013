#!/usr/bin/env python3
"""Fill a submission README's measured values from the artifact that ships.

A README states what the checkpoint measures - its size against the graders'
baseline, its on-disk size, and what compress.py cost to run. Those numbers
exist only after the real run, so the committed README carries placeholders:

    {{SIZE_FRAC}}  {{TEXT_GIB}}  {{TOTAL_GIB}}  {{COMPRESS_MIN}}  {{PEAK_GIB}}

and this tool replaces them from the artifact's own compression_config.json
(size) and the run's measured stats (time, memory). Numbers are never typed in
by hand, so they cannot drift from what was actually uploaded.

    python tools/fill_readme.py --readme <SubmissionNN/README.md> \
        --compressed <artifact/compressed> --minutes 12.4 --peak_gib 21.9
    python tools/fill_readme.py --readme ... --compressed ... --check

--check fills nothing. It fails if any placeholder remains, or if the size the
README states differs from the size the artifact measures. The submission
notebook's preflight runs it before anything is published.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_GIB = 1024 ** 3
PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")


def values_from(meta: dict, minutes: float | None, peak_gib: float | None) -> dict:
    size = meta["size"]
    v = {
        "SIZE_FRAC": f"{100 * size['size_frac']:.3f}",
        "TEXT_GIB": f"{size['text_bytes'] / _GIB:.4f}",
        "TOTAL_GIB": f"{(size['text_bytes'] + size['vision_bytes']) / _GIB:.2f}",
    }
    if minutes is not None:
        v["COMPRESS_MIN"] = f"{minutes:.1f}"
    if peak_gib is not None:
        v["PEAK_GIB"] = f"{peak_gib:.1f}"
    return v


# Where each value sits once filled, so a filled README can be turned back into
# the template. That makes fill() idempotent: re-running after a new compression
# replaces the old run's numbers instead of finding nothing to fill.
_FILLED = (
    (re.compile(r"\*\*[0-9]+\.[0-9]+%\*\* of the 8\.0585 GiB text baseline"),
     "**{{SIZE_FRAC}}%** of the 8.0585 GiB text baseline"),
    (re.compile(r"\| Text tensors \| [0-9]+\.[0-9]+ GiB"), "| Text tensors | {{TEXT_GIB}} GiB"),
    (re.compile(r"\| Weights file on disk \| about [0-9]+\.[0-9]+ GiB"),
     "| Weights file on disk | about {{TOTAL_GIB}} GiB"),
    (re.compile(r"\| `compress\.py` \| about [0-9]+\.[0-9]+ minutes, [0-9]+\.[0-9]+ GiB peak GPU memory \|"),
     "| `compress.py` | about {{COMPRESS_MIN}} minutes, {{PEAK_GIB}} GiB peak GPU memory |"),
    (re.compile(r"(the shipped checkpoint\s+measures )[0-9]+\.[0-9]+%\."), r"\1{{SIZE_FRAC}}%."),
)


def templatize(text: str) -> str:
    """Turn previously filled values back into placeholders."""
    for pattern, placeholder in _FILLED:
        text = pattern.sub(placeholder, text)
    return text


def fill(text: str, meta: dict, minutes: float | None = None,
         peak_gib: float | None = None) -> str:
    text = templatize(text)
    v = values_from(meta, minutes, peak_gib)
    missing = sorted(set(PLACEHOLDER.findall(text)) - set(v))
    if missing:
        raise ValueError(f"no value supplied for {missing}; pass --minutes / --peak_gib")
    return PLACEHOLDER.sub(lambda m: v[m.group(1)], text)


def check(text: str, meta: dict) -> list[str]:
    """Problems that must block publishing; empty means the README is honest."""
    problems = []
    left = sorted(set(PLACEHOLDER.findall(text)))
    if left:
        problems.append(f"unfilled placeholders {left}")
    want = f"{100 * meta['size']['size_frac']:.3f}"
    stated = set(re.findall(r"\*\*([0-9]+\.[0-9]+)%\*\* of the 8\.0585 GiB", text))
    stated |= set(re.findall(r"measures\s+([0-9]+\.[0-9]+)%", text))
    if not stated:
        problems.append("README states no size_frac")
    elif stated != {want}:
        problems.append(f"README states size_frac {sorted(stated)}, the artifact measures {want}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readme", required=True)
    ap.add_argument("--compressed", required=True, help="the compressed checkpoint directory")
    ap.add_argument("--minutes", type=float, default=None, help="compress.py wall time")
    ap.add_argument("--peak_gib", type=float, default=None, help="compress.py peak GPU memory")
    ap.add_argument("--check", action="store_true", help="verify only; change nothing")
    a = ap.parse_args()

    readme = Path(a.readme)
    meta = json.loads((Path(a.compressed) / "compression_config.json").read_text(encoding="utf-8"))
    text = readme.read_text(encoding="utf-8")

    if not a.check:
        text = fill(text, meta, a.minutes, a.peak_gib)
        readme.write_text(text, encoding="utf-8")
        print(f"filled {readme}")
    problems = check(text, meta)
    for p in problems:
        print(f"  FAIL  {p}")
    if not problems:
        print(f"  PASS  {readme.parent.name}: README states {100 * meta['size']['size_frac']:.3f}%, "
              f"matching the artifact; no placeholders left")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
