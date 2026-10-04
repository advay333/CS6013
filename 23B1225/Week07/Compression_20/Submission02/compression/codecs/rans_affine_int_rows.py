"""`affine_int_rows` with its packed codes rANS-coded (Track 1 only).

The pipeline's entropy-coding step converts every `affine_int_rows` entry a technique
produced into this codec (`wrap`); the other fields pass through untouched.
See `rans.py`. Mirrors `decompression/codecs/rans_affine_int_rows.py`, whose decoder
rebuilds the exact `qweight` bytes and calls the unchanged `affine_int_rows` decoder.
"""

from __future__ import annotations

import sys

from . import affine_int_rows as INNER
from . import rans
from ._common import check_payload

NAME = "rans_affine_int_rows"
INNER_NAME = INNER.NAME
FIELDS, REQUIRED_PARAMS, ALLOWED_DTYPES = rans.wrapped_layout(INNER)

_SELF = sys.modules[__name__]


def wrap(tensors: dict, params: dict, steps: int = rans.DEFAULT_STEPS) -> tuple[dict, dict]:
    """A `affine_int_rows` payload -> this codec's payload. Returns (tensors, params)."""
    check_payload(INNER, tensors, params)
    out, p = rans.wrap(INNER, tensors, params, steps=steps)
    check_payload(_SELF, out, p)
    return out, p
