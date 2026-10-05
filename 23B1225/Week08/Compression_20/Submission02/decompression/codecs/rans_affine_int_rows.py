"""Decoder: `affine_int_rows` with its packed codes rANS-coded (Track 1 only).

See `rans.py`. Rebuilds the exact `qweight` bytes, then decodes with the
unchanged `affine_int_rows` decoder. Mirrors `compression/codecs/rans_affine_int_rows.py`.
"""

from __future__ import annotations

import sys

import torch

from . import affine_int_rows as INNER
from . import rans
from ._common import check_payload

NAME = "rans_affine_int_rows"
FIELDS, REQUIRED_PARAMS, ALLOWED_DTYPES = rans.wrapped_layout(INNER)

_SELF = sys.modules[__name__]


@torch.no_grad()
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    return INNER.decode(rans.inner_tensors(INNER, tensors, params), params)
