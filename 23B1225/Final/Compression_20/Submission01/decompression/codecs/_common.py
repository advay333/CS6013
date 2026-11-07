"""Payload checks shared by the decoders in this package.

Duplicated from `compression/codecs/_common.py`: `decompression/` must not
import from `compression/`.
"""

from __future__ import annotations


def check_payload(codec, tensors: dict, params: dict) -> None:
    """Raise ValueError if a payload is missing a field or a parameter, or
    carries a field in a dtype the codec does not allow."""
    missing_f = [f for f in codec.FIELDS if f not in tensors]
    extra_f = [f for f in tensors if f not in codec.FIELDS]
    missing_p = [p for p in codec.REQUIRED_PARAMS if p not in params]
    if missing_f or extra_f or missing_p:
        raise ValueError(
            f"codec '{codec.NAME}': missing fields {missing_f}, unexpected "
            f"fields {extra_f}, missing params {missing_p}")
    for f in codec.FIELDS:
        if tensors[f].dtype not in codec.ALLOWED_DTYPES[f]:
            raise ValueError(
                f"codec '{codec.NAME}': field '{f}' has dtype {tensors[f].dtype}, "
                f"allowed {codec.ALLOWED_DTYPES[f]}")
