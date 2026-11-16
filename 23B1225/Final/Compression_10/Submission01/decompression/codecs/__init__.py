"""Storage decoders, one per codec the compressor can emit.

Mirrors `compression/codecs/` by NAME, FIELDS and REQUIRED_PARAMS, but imports
nothing from it. A codec present in the compressor and missing here means the
graders' decompress run fails, so compression-time validation checks every
entry's codec against DECODERS before anything is saved.

Decoder module interface:
    NAME, FIELDS, REQUIRED_PARAMS, ALLOWED_DTYPES
    decode(tensors, params) -> torch.Tensor in the codec's natural dtype
        (float32 for affine_int, the stored dtype for raw). The final dtype
        is the restorer's decision, not the codec's.
"""

from __future__ import annotations

from . import (affine_int, affine_int_awq, affine_int_rows, rans_affine_int, rans_affine_int_awq,
               rans_affine_int_rows, raw, rot_ecsq, ternary)

DECODERS = {m.NAME: m for m in (raw, affine_int, affine_int_awq, affine_int_rows, ternary,
                                rans_affine_int, rans_affine_int_awq, rans_affine_int_rows,
                                rot_ecsq)}
