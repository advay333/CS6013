"""Storage codecs: how an encoded tensor is laid out in bytes.

A codec is independent of the technique that chose the values. RTN and GPTQ
both emit `affine_int`; they differ only in which integer codes they pick.

Every codec here has a mirror in `decompression/codecs/` with the same NAME,
FIELDS and REQUIRED_PARAMS. Adding a codec means adding it to BOTH registries
in the same change, with a round-trip test.

Codec module interface:
    NAME             str, the key recorded in compression_config.json
    FIELDS           tuple of stored tensor field names
    REQUIRED_PARAMS  tuple of parameter names the decoder needs
    ALLOWED_DTYPES   field -> tuple of torch dtypes that may be stored
"""

from __future__ import annotations

from . import (affine_int, affine_int_awq, affine_int_rows, rans_affine_int, rans_affine_int_awq,
               rans_affine_int_rows, raw, rot_ecsq, ternary)

ENCODERS = {m.NAME: m for m in (raw, affine_int, affine_int_awq, affine_int_rows, ternary,
                                rans_affine_int, rans_affine_int_awq, rans_affine_int_rows,
                                rot_ecsq)}

# Entropy coding (Track 1): inner codec name -> its rans_ wrapper.
RANS_OF = {m.INNER_NAME: m for m in (rans_affine_int, rans_affine_int_awq, rans_affine_int_rows)}
