"""tools/fill_readme.py on the real Week07 Submission01 README templates.

The README is a submission file, so its numbers must come from the artifact
that ships, and preflight must refuse to publish one that still has
placeholders or disagrees with the artifact. Both halves are tested here on the
actual templates, not a toy string.

    python tests/test_fill_readme.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "fill_readme.py"

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def load():
    spec = importlib.util.spec_from_file_location("fill_readme", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fill_readme"] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_meta(size_frac: float) -> dict:
    text = int(size_frac * 8.0585 * 1024 ** 3)
    return {"size": {"size_frac": text / 1024 ** 3 / 8.0585, "text_bytes": text,
                     "vision_bytes": 667_028_480}}


def test_templates():
    fr = load()
    for target, frac in (("20", 0.19371), ("10", 0.09871)):
        path = _ROOT / "Week08" / f"Compression_{target}" / "Submission01" / "README.md"
        # The shipped READMEs are filled after their build; the template is what
        # templatize() recovers (the same text the build filled).
        template = load().templatize(path.read_text(encoding="utf-8"))
        meta = fake_meta(frac)
        print(f"\nCompression_{target}/Submission01 template:")

        left = sorted(set(fr.PLACEHOLDER.findall(template)))
        check(set(left) == {"SIZE_FRAC", "TEXT_GIB", "TOTAL_GIB", "COMPRESS_MIN", "PEAK_GIB"},
              f"template carries exactly the five placeholders: {left}")
        check(bool(fr.check(template, meta)),
              f"check() REFUSES the unfilled template: {fr.check(template, meta)}")

        try:
            fr.fill(template, meta)            # no minutes / peak supplied
            check(False, "fill() without run stats should refuse")
        except ValueError:
            check(True, "fill() refuses when the run stats are missing")

        filled = fr.fill(template, meta, minutes=12.34, peak_gib=21.87)
        check(fr.check(filled, meta) == [],
              "a filled README passes check() against its own artifact")
        want = f"{100 * meta['size']['size_frac']:.3f}"
        check(filled.count(f"{want}%") == 2,
              f"size_frac {want}% appears in both places it is stated")
        check("about 12.3 minutes, 21.9 GiB peak" in filled, "run stats filled and rounded")

        other = fake_meta(frac + 0.001)
        check(any("artifact measures" in p for p in fr.check(filled, other)),
              "check() catches a README whose size disagrees with the artifact")

        # Re-running after a new compression must REPLACE the old numbers.
        refilled = fr.fill(filled, other, minutes=15.0, peak_gib=22.5)
        check(fr.check(refilled, other) == [] and "about 15.0 minutes, 22.5 GiB peak" in refilled,
              "fill() is idempotent: a filled README re-fills with the new run's numbers")
        check(fr.templatize(filled) == template,
              "templatize() turns a filled README back into the exact template")


if __name__ == "__main__":
    test_templates()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
