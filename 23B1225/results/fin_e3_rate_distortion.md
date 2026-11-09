# E3 rate-distortion of weight codes (real tensors, GPTQ feedback)

Hessians: 130,272 tokens of base HMMT traces. Error = tr(E H E^T)/tr(W H W^T), geometric mean over the family's tensors, at equal bits per weight (all side information counted). Lower is better.

## entropy-coded rate

**linear_attn.in_proj_qkv**
- 2.0 bpw: had_ecsq 0.0107, ecsq 0.0107 (1.01x), had_lloyd_row 0.0135 (1.27x), lloyd_row 0.0156 (1.46x), nf 0.0201 (1.88x), had_gptq_int 0.0220 (2.07x)
- 2.5 bpw: had_ecsq_rd 0.0048, had_ecsq 0.0050 (1.04x), ecsq 0.0050 (1.05x), had_vq4 0.0063 (1.33x), vq4 0.0065 (1.36x), had_lloyd_row 0.0071 (1.48x)
- 3.0 bpw: had_ecsq 0.0024, ecsq 0.0024 (1.01x), had_vq4 0.0033 (1.38x), vq4 0.0034 (1.41x), had_gptq_int 0.0034 (1.41x), gptq_int 0.0035 (1.45x)
- 3.5 bpw: had_ecsq 0.0012, ecsq 0.0012 (1.01x), had_gptq_int 0.0016 (1.37x), gptq_int 0.0017 (1.42x), nf 0.0018 (1.55x), vq2 0.0020 (1.66x)

**linear_attn.out_proj**
- 2.0 bpw: had_ecsq 0.0213, had_lloyd_row 0.0250 (1.18x), had_gptq_int 0.0464 (2.18x), ecsq 0.0473 (2.22x), lloyd_row 0.0561 (2.63x), nf 0.0784 (3.68x)
- 2.5 bpw: had_ecsq_rd 0.0095, had_ecsq 0.0099 (1.04x), had_lloyd_row 0.0125 (1.32x), had_vq4 0.0128 (1.35x), had_gptq_int 0.0163 (1.72x), vq4 0.0176 (1.86x)
- 3.0 bpw: had_ecsq 0.0047, had_vq4 0.0066 (1.40x), had_gptq_int 0.0067 (1.41x), vq4 0.0092 (1.95x), ecsq 0.0112 (2.38x), nf 0.0155 (3.27x)
- 3.5 bpw: had_ecsq 0.0023, had_gptq_int 0.0032 (1.37x), ecsq 0.0056 (2.40x), nf 0.0076 (3.27x), vq2 0.0077 (3.30x), gptq_int 0.0078 (3.35x)

**mlp.gate_proj**
- 2.0 bpw: had_ecsq 0.0101, ecsq 0.0102 (1.00x), had_lloyd_row 0.0120 (1.19x), lloyd_row 0.0136 (1.34x), nf 0.0189 (1.87x), had_gptq_int 0.0210 (2.07x)
- 2.5 bpw: had_ecsq_rd 0.0045, had_ecsq 0.0047 (1.05x), ecsq 0.0047 (1.05x), had_vq4 0.0060 (1.32x), vq4 0.0061 (1.34x), had_lloyd_row 0.0063 (1.39x)
- 3.0 bpw: had_ecsq 0.0023, ecsq 0.0023 (1.00x), had_vq4 0.0031 (1.37x), vq4 0.0032 (1.39x), had_gptq_int 0.0032 (1.41x), gptq_int 0.0033 (1.43x)
- 3.5 bpw: had_ecsq 0.0011, ecsq 0.0011 (1.00x), had_gptq_int 0.0015 (1.37x), gptq_int 0.0016 (1.40x), nf 0.0017 (1.53x), vq2 0.0018 (1.64x)

**mlp.down_proj**
- 2.0 bpw: had_ecsq 0.0273, had_lloyd_row 0.0311 (1.14x), ecsq 0.0358 (1.31x), lloyd_row 0.0416 (1.52x), had_gptq_int 0.0551 (2.02x), nf 0.0618 (2.26x)
- 2.5 bpw: had_ecsq_rd 0.0121, had_ecsq 0.0126 (1.04x), had_lloyd_row 0.0155 (1.28x), had_vq4 0.0155 (1.28x), ecsq 0.0166 (1.37x), vq4 0.0172 (1.41x)
- 3.0 bpw: had_ecsq 0.0061, ecsq 0.0079 (1.31x), had_vq4 0.0080 (1.32x), had_gptq_int 0.0082 (1.35x), vq4 0.0089 (1.48x), gptq_int 0.0111 (1.83x)
- 3.5 bpw: had_ecsq 0.0030, ecsq 0.0039 (1.31x), had_gptq_int 0.0039 (1.32x), gptq_int 0.0053 (1.79x), nf 0.0057 (1.93x), vq2 0.0058 (1.97x)

**self_attn.q_proj**
- 2.0 bpw: had_ecsq 0.0035, ecsq 0.0036 (1.03x), had_lloyd_row 0.0042 (1.21x), lloyd_row 0.0051 (1.45x), nf 0.0070 (2.00x), had_gptq_int 0.0073 (2.08x)
- 2.5 bpw: had_ecsq_rd 0.0016, had_ecsq 0.0016 (1.03x), ecsq 0.0017 (1.07x), had_vq4 0.0021 (1.33x), vq4 0.0022 (1.38x), had_lloyd_row 0.0022 (1.39x)
- 3.0 bpw: had_ecsq 0.0008, ecsq 0.0008 (1.03x), had_vq4 0.0011 (1.38x), had_gptq_int 0.0011 (1.41x), vq4 0.0011 (1.44x), gptq_int 0.0012 (1.52x)
- 3.5 bpw: had_ecsq 0.0004, ecsq 0.0004 (1.03x), had_gptq_int 0.0005 (1.37x), gptq_int 0.0006 (1.48x), nf 0.0006 (1.61x), vq2 0.0007 (1.80x)

**self_attn.o_proj**
- 2.0 bpw: had_ecsq 0.0128, had_lloyd_row 0.0143 (1.12x), ecsq 0.0211 (1.65x), lloyd_row 0.0257 (2.01x), had_gptq_int 0.0263 (2.05x), nf 0.0337 (2.64x)
- 2.5 bpw: had_ecsq_rd 0.0057, had_ecsq 0.0059 (1.04x), had_lloyd_row 0.0071 (1.25x), had_vq4 0.0073 (1.28x), vq4 0.0089 (1.57x), had_gptq_int 0.0093 (1.63x)
- 3.0 bpw: had_ecsq 0.0029, had_vq4 0.0038 (1.31x), had_gptq_int 0.0038 (1.33x), vq4 0.0045 (1.59x), ecsq 0.0049 (1.71x), nf 0.0064 (2.24x)
- 3.5 bpw: had_ecsq 0.0014, had_gptq_int 0.0018 (1.29x), ecsq 0.0024 (1.72x), nf 0.0031 (2.23x), gptq_int 0.0032 (2.31x), vq2 0.0042 (2.97x)

## fixed-length rate

**linear_attn.in_proj_qkv**
- 2.5 bpw: had_vq4 0.0065, vq4 0.0067 (1.03x), had_lloyd_row 0.0080 (1.23x), lloyd_row 0.0091 (1.40x), had_gptq_int 0.0153 (2.35x), gptq_int 0.0160 (2.45x)
- 3.0 bpw: had_vq4 0.0034, vq4 0.0035 (1.02x), had_lloyd_row 0.0043 (1.28x), lloyd_row 0.0050 (1.48x), had_gptq_int 0.0064 (1.89x), nf 0.0064 (1.91x)
- 3.5 bpw: vq2 0.0021, nf 0.0027 (1.26x), had_gptq_int 0.0029 (1.36x), gptq_int 0.0030 (1.42x), rtn_int 0.0145 (6.86x)

**linear_attn.out_proj**
- 2.5 bpw: had_vq4 0.0132, had_lloyd_row 0.0146 (1.11x), vq4 0.0183 (1.39x), had_gptq_int 0.0317 (2.41x), lloyd_row 0.0321 (2.43x), gptq_int 0.0697 (5.29x)
- 3.0 bpw: had_vq4 0.0068, had_lloyd_row 0.0077 (1.13x), vq4 0.0094 (1.40x), had_gptq_int 0.0127 (1.88x), lloyd_row 0.0175 (2.59x), nf 0.0268 (3.96x)
- 3.5 bpw: had_gptq_int 0.0057, vq2 0.0083 (1.46x), nf 0.0113 (2.00x), gptq_int 0.0141 (2.49x), rtn_int 0.0355 (6.27x)

**mlp.gate_proj**
- 2.5 bpw: had_vq4 0.0061, vq4 0.0062 (1.02x), had_lloyd_row 0.0072 (1.17x), lloyd_row 0.0083 (1.36x), had_gptq_int 0.0146 (2.38x), gptq_int 0.0150 (2.44x)
- 3.0 bpw: had_vq4 0.0032, vq4 0.0032 (1.02x), had_lloyd_row 0.0039 (1.22x), lloyd_row 0.0046 (1.44x), nf 0.0060 (1.89x), had_gptq_int 0.0060 (1.90x)
- 3.5 bpw: vq2 0.0020, nf 0.0025 (1.27x), had_gptq_int 0.0027 (1.38x), gptq_int 0.0028 (1.42x), rtn_int 0.0110 (5.56x)

**mlp.down_proj**
- 2.5 bpw: had_vq4 0.0160, had_lloyd_row 0.0177 (1.11x), vq4 0.0177 (1.11x), lloyd_row 0.0246 (1.54x), had_gptq_int 0.0381 (2.39x), gptq_int 0.0514 (3.22x)
- 3.0 bpw: had_vq4 0.0082, vq4 0.0092 (1.12x), had_lloyd_row 0.0093 (1.13x), lloyd_row 0.0132 (1.61x), had_gptq_int 0.0155 (1.90x), nf 0.0204 (2.50x)
- 3.5 bpw: vq2 0.0063, had_gptq_int 0.0069 (1.11x), nf 0.0085 (1.36x), gptq_int 0.0097 (1.54x), rtn_int 0.0265 (4.21x)

**self_attn.q_proj**
- 2.5 bpw: had_vq4 0.0021, vq4 0.0022 (1.05x), had_lloyd_row 0.0025 (1.18x), lloyd_row 0.0032 (1.49x), had_gptq_int 0.0050 (2.35x), gptq_int 0.0055 (2.55x)
- 3.0 bpw: had_vq4 0.0011, vq4 0.0012 (1.04x), had_lloyd_row 0.0014 (1.23x), lloyd_row 0.0018 (1.62x), had_gptq_int 0.0021 (1.88x), nf 0.0022 (1.99x)
- 3.5 bpw: vq2 0.0007, nf 0.0009 (1.22x), had_gptq_int 0.0009 (1.26x), gptq_int 0.0010 (1.38x), rtn_int 0.0074 (9.91x)

**self_attn.o_proj**
- 2.5 bpw: had_vq4 0.0075, had_lloyd_row 0.0083 (1.12x), vq4 0.0093 (1.24x), lloyd_row 0.0144 (1.93x), had_gptq_int 0.0179 (2.40x), gptq_int 0.0305 (4.08x)
- 3.0 bpw: had_vq4 0.0038, had_lloyd_row 0.0044 (1.14x), vq4 0.0047 (1.21x), had_gptq_int 0.0072 (1.88x), lloyd_row 0.0077 (2.02x), nf 0.0114 (2.98x)
- 3.5 bpw: had_gptq_int 0.0032, vq2 0.0045 (1.39x), nf 0.0048 (1.49x), gptq_int 0.0060 (1.88x), rtn_int 0.0298 (9.26x)

## raw points (per tensor)

| tensor | config | bpw entropy | bpw fixed | rel err |
|---|---|---|---|---|
| layers.4.linear_attn.in_proj_qkv | rtn_int2 | 1.858 | 2.141 | 0.19870 |
| layers.4.linear_attn.in_proj_qkv | gptq_int2 | 1.860 | 2.141 | 0.04370 |
| layers.4.linear_attn.in_proj_qkv | had_gptq_int2 | 1.867 | 2.141 | 0.04255 |
| layers.4.linear_attn.in_proj_qkv | nf2 | 1.538 | 2.125 | 0.06641 |
| layers.4.linear_attn.in_proj_qkv | rtn_int3 | 2.739 | 3.148 | 0.04716 |
| layers.4.linear_attn.in_proj_qkv | gptq_int3 | 2.739 | 3.148 | 0.00749 |
| layers.4.linear_attn.in_proj_qkv | had_gptq_int3 | 2.747 | 3.148 | 0.00724 |
| layers.4.linear_attn.in_proj_qkv | nf3 | 2.824 | 3.125 | 0.00709 |
| layers.4.linear_attn.in_proj_qkv | rtn_int4 | 3.783 | 4.156 | 0.01127 |
| layers.4.linear_attn.in_proj_qkv | gptq_int4 | 3.784 | 4.156 | 0.00161 |
| layers.4.linear_attn.in_proj_qkv | had_gptq_int4 | 3.791 | 4.156 | 0.00156 |
| layers.4.linear_attn.in_proj_qkv | nf4 | 3.935 | 4.125 | 0.00144 |
| layers.4.linear_attn.in_proj_qkv | lloyd_row2 | 1.976 | 2.025 | 0.02330 |
| layers.4.linear_attn.in_proj_qkv | had_lloyd_row2 | 1.954 | 2.025 | 0.02051 |
| layers.4.linear_attn.in_proj_qkv | lloyd_row3 | 2.953 | 3.050 | 0.00658 |
| layers.4.linear_attn.in_proj_qkv | had_lloyd_row3 | 2.931 | 3.050 | 0.00589 |
| layers.4.linear_attn.in_proj_qkv | ecsq_a1.6 | 1.555 | nan | 0.03294 |
| layers.4.linear_attn.in_proj_qkv | had_ecsq_a1.6 | 1.556 | nan | 0.03274 |
| layers.4.linear_attn.in_proj_qkv | ecsq_a1.0 | 2.130 | nan | 0.01292 |
| layers.4.linear_attn.in_proj_qkv | had_ecsq_a1.0 | 2.130 | nan | 0.01280 |
| layers.4.linear_attn.in_proj_qkv | ecsq_a0.6 | 2.818 | nan | 0.00466 |
| layers.4.linear_attn.in_proj_qkv | had_ecsq_a0.6 | 2.819 | nan | 0.00461 |
| layers.4.linear_attn.in_proj_qkv | ecsq_a0.35 | 3.577 | nan | 0.00159 |
| layers.4.linear_attn.in_proj_qkv | had_ecsq_a0.35 | 3.578 | nan | 0.00157 |
| layers.4.linear_attn.in_proj_qkv | had_ecsq_rd_a1.0 | 2.011 | nan | 0.01431 |
| layers.4.linear_attn.in_proj_qkv | had_ecsq_rd_a0.6 | 2.768 | nan | 0.00484 |
| layers.4.linear_attn.in_proj_qkv | vq2_k64 | 3.054 | 3.125 | 0.00484 |
| layers.4.linear_attn.in_proj_qkv | vq2_k256 | 4.086 | 4.125 | 0.00139 |
| layers.4.linear_attn.in_proj_qkv | vq4_k256 | 2.099 | 2.126 | 0.01604 |
| layers.4.linear_attn.in_proj_qkv | vq4_k4096 | 3.122 | 3.138 | 0.00421 |
| layers.4.linear_attn.in_proj_qkv | vq8_k4096 | 1.641 | 1.650 | 0.02943 |
| layers.4.linear_attn.in_proj_qkv | rvq8_k256x2 | 2.126 | 2.128 | 0.01746 |
| layers.4.linear_attn.in_proj_qkv | had_vq4_k256 | 2.100 | 2.126 | 0.01584 |
| layers.4.linear_attn.in_proj_qkv | had_vq4_k4096 | 3.123 | 3.138 | 0.00416 |
| layers.4.linear_attn.out_proj | rtn_int2 | 1.847 | 2.141 | 0.21883 |
| layers.4.linear_attn.out_proj | gptq_int2 | 1.853 | 2.141 | 0.10251 |
| layers.4.linear_attn.out_proj | had_gptq_int2 | 1.869 | 2.141 | 0.05355 |
| layers.4.linear_attn.out_proj | nf2 | 1.531 | 2.125 | 0.14668 |
| layers.4.linear_attn.out_proj | rtn_int3 | 2.730 | 3.148 | 0.04467 |
| layers.4.linear_attn.out_proj | gptq_int3 | 2.731 | 3.148 | 0.01890 |
| layers.4.linear_attn.out_proj | had_gptq_int3 | 2.748 | 3.148 | 0.00854 |
| layers.4.linear_attn.out_proj | nf3 | 2.815 | 3.125 | 0.01691 |
| layers.4.linear_attn.out_proj | rtn_int4 | 3.775 | 4.156 | 0.01015 |
| layers.4.linear_attn.out_proj | gptq_int4 | 3.775 | 4.156 | 0.00417 |
| layers.4.linear_attn.out_proj | had_gptq_int4 | 3.792 | 4.156 | 0.00181 |
| layers.4.linear_attn.out_proj | nf4 | 3.925 | 4.125 | 0.00347 |
| layers.4.linear_attn.out_proj | lloyd_row2 | 1.972 | 2.016 | 0.04940 |
| layers.4.linear_attn.out_proj | had_lloyd_row2 | 1.943 | 2.016 | 0.02408 |
| layers.4.linear_attn.out_proj | lloyd_row3 | 2.944 | 3.031 | 0.01416 |
| layers.4.linear_attn.out_proj | had_lloyd_row3 | 2.884 | 3.031 | 0.00646 |
| layers.4.linear_attn.out_proj | ecsq_a1.6 | 1.559 | nan | 0.07828 |
| layers.4.linear_attn.out_proj | had_ecsq_a1.6 | 1.575 | nan | 0.03851 |
| layers.4.linear_attn.out_proj | ecsq_a1.0 | 2.130 | nan | 0.03184 |
| layers.4.linear_attn.out_proj | had_ecsq_a1.0 | 2.137 | nan | 0.01505 |
| layers.4.linear_attn.out_proj | ecsq_a0.6 | 2.816 | nan | 0.01183 |
| layers.4.linear_attn.out_proj | had_ecsq_a0.6 | 2.820 | nan | 0.00542 |
| layers.4.linear_attn.out_proj | ecsq_a0.35 | 3.574 | nan | 0.00409 |
| layers.4.linear_attn.out_proj | had_ecsq_a0.35 | 3.577 | nan | 0.00184 |
| layers.4.linear_attn.out_proj | had_ecsq_rd_a1.0 | 2.017 | nan | 0.01689 |
| layers.4.linear_attn.out_proj | had_ecsq_rd_a0.6 | 2.769 | nan | 0.00570 |
| layers.4.linear_attn.out_proj | vq2_k64 | 3.049 | 3.125 | 0.00925 |
| layers.4.linear_attn.out_proj | vq2_k256 | 4.085 | 4.126 | 0.00269 |
| layers.4.linear_attn.out_proj | vq4_k256 | 2.096 | 2.127 | 0.02599 |
| layers.4.linear_attn.out_proj | vq4_k4096 | 3.134 | 3.150 | 0.00675 |
| layers.4.linear_attn.out_proj | vq8_k4096 | 1.664 | 1.675 | 0.04226 |
| layers.4.linear_attn.out_proj | rvq8_k256x2 | 2.127 | 2.131 | 0.02830 |
| layers.4.linear_attn.out_proj | had_vq4_k256 | 2.101 | 2.127 | 0.01911 |
| layers.4.linear_attn.out_proj | had_vq4_k4096 | 3.134 | 3.150 | 0.00487 |
| layers.4.mlp.gate_proj | rtn_int2 | 1.860 | 2.141 | 0.24653 |
| layers.4.mlp.gate_proj | gptq_int2 | 1.862 | 2.141 | 0.04917 |
| layers.4.mlp.gate_proj | had_gptq_int2 | 1.867 | 2.141 | 0.04834 |
| layers.4.mlp.gate_proj | nf2 | 1.543 | 2.125 | 0.07467 |
| layers.4.mlp.gate_proj | rtn_int3 | 2.741 | 3.148 | 0.03850 |
| layers.4.mlp.gate_proj | gptq_int3 | 2.741 | 3.148 | 0.00828 |
| layers.4.mlp.gate_proj | had_gptq_int3 | 2.747 | 3.148 | 0.00815 |
| layers.4.mlp.gate_proj | nf3 | 2.825 | 3.125 | 0.00787 |
| layers.4.mlp.gate_proj | rtn_int4 | 3.785 | 4.156 | 0.00857 |
| layers.4.mlp.gate_proj | gptq_int4 | 3.786 | 4.156 | 0.00178 |
| layers.4.mlp.gate_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00175 |
| layers.4.mlp.gate_proj | nf4 | 3.936 | 4.125 | 0.00159 |
| layers.4.mlp.gate_proj | lloyd_row2 | 1.967 | 2.025 | 0.02497 |
| layers.4.mlp.gate_proj | had_lloyd_row2 | 1.950 | 2.025 | 0.02227 |
| layers.4.mlp.gate_proj | lloyd_row3 | 2.960 | 3.050 | 0.00726 |
| layers.4.mlp.gate_proj | had_lloyd_row3 | 2.919 | 3.050 | 0.00631 |
| layers.4.mlp.gate_proj | ecsq_a1.6 | 1.561 | nan | 0.03673 |
| layers.4.mlp.gate_proj | had_ecsq_a1.6 | 1.559 | nan | 0.03658 |
| layers.4.mlp.gate_proj | ecsq_a1.0 | 2.131 | nan | 0.01435 |
| layers.4.mlp.gate_proj | had_ecsq_a1.0 | 2.131 | nan | 0.01429 |
| layers.4.mlp.gate_proj | ecsq_a0.6 | 2.819 | nan | 0.00516 |
| layers.4.mlp.gate_proj | had_ecsq_a0.6 | 2.819 | nan | 0.00515 |
| layers.4.mlp.gate_proj | ecsq_a0.35 | 3.577 | nan | 0.00176 |
| layers.4.mlp.gate_proj | had_ecsq_a0.35 | 3.578 | nan | 0.00175 |
| layers.4.mlp.gate_proj | had_ecsq_rd_a1.0 | 2.010 | nan | 0.01589 |
| layers.4.mlp.gate_proj | had_ecsq_rd_a0.6 | 2.768 | nan | 0.00540 |
| layers.4.mlp.gate_proj | vq2_k64 | 3.065 | 3.125 | 0.00538 |
| layers.4.mlp.gate_proj | vq2_k256 | 4.087 | 4.125 | 0.00157 |
| layers.4.mlp.gate_proj | vq4_k256 | 2.098 | 2.126 | 0.01773 |
| layers.4.mlp.gate_proj | vq4_k4096 | 3.121 | 3.136 | 0.00468 |
| layers.4.mlp.gate_proj | vq8_k4096 | 1.638 | 1.647 | 0.03253 |
| layers.4.mlp.gate_proj | rvq8_k256x2 | 2.125 | 2.128 | 0.01926 |
| layers.4.mlp.gate_proj | had_vq4_k256 | 2.100 | 2.126 | 0.01764 |
| layers.4.mlp.gate_proj | had_vq4_k4096 | 3.122 | 3.136 | 0.00465 |
| layers.4.mlp.down_proj | rtn_int2 | 1.853 | 2.141 | 0.22565 |
| layers.4.mlp.down_proj | gptq_int2 | 1.855 | 2.141 | 0.09392 |
| layers.4.mlp.down_proj | had_gptq_int2 | 1.866 | 2.141 | 0.08339 |
| layers.4.mlp.down_proj | nf2 | 1.525 | 2.125 | 0.14192 |
| layers.4.mlp.down_proj | rtn_int3 | 2.736 | 3.148 | 0.04198 |
| layers.4.mlp.down_proj | gptq_int3 | 2.736 | 3.148 | 0.01579 |
| layers.4.mlp.down_proj | had_gptq_int3 | 2.746 | 3.148 | 0.01380 |
| layers.4.mlp.down_proj | nf3 | 2.815 | 3.125 | 0.01490 |
| layers.4.mlp.down_proj | rtn_int4 | 3.781 | 4.156 | 0.00915 |
| layers.4.mlp.down_proj | gptq_int4 | 3.781 | 4.156 | 0.00339 |
| layers.4.mlp.down_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00295 |
| layers.4.mlp.down_proj | nf4 | 3.927 | 4.125 | 0.00301 |
| layers.4.mlp.down_proj | lloyd_row2 | 1.931 | 2.007 | 0.04303 |
| layers.4.mlp.down_proj | had_lloyd_row2 | 1.938 | 2.007 | 0.03795 |
| layers.4.mlp.down_proj | lloyd_row3 | 2.855 | 3.014 | 0.01196 |
| layers.4.mlp.down_proj | had_lloyd_row3 | 2.866 | 3.014 | 0.01041 |
| layers.4.mlp.down_proj | ecsq_a1.6 | 1.568 | nan | 0.06879 |
| layers.4.mlp.down_proj | had_ecsq_a1.6 | 1.569 | nan | 0.06233 |
| layers.4.mlp.down_proj | ecsq_a1.0 | 2.132 | nan | 0.02690 |
| layers.4.mlp.down_proj | had_ecsq_a1.0 | 2.133 | nan | 0.02436 |
| layers.4.mlp.down_proj | ecsq_a0.6 | 2.816 | nan | 0.00968 |
| layers.4.mlp.down_proj | had_ecsq_a0.6 | 2.817 | nan | 0.00877 |
| layers.4.mlp.down_proj | ecsq_a0.35 | 3.572 | nan | 0.00329 |
| layers.4.mlp.down_proj | had_ecsq_a0.35 | 3.574 | nan | 0.00298 |
| layers.4.mlp.down_proj | had_ecsq_rd_a1.0 | 2.019 | nan | 0.02705 |
| layers.4.mlp.down_proj | had_ecsq_rd_a0.6 | 2.768 | nan | 0.00920 |
| layers.4.mlp.down_proj | vq2_k64 | 3.041 | 3.125 | 0.00993 |
| layers.4.mlp.down_proj | vq2_k256 | 4.082 | 4.125 | 0.00288 |
| layers.4.mlp.down_proj | vq4_k256 | 2.096 | 2.126 | 0.03161 |
| layers.4.mlp.down_proj | vq4_k4096 | 3.121 | 3.136 | 0.00829 |
| layers.4.mlp.down_proj | vq8_k4096 | 1.637 | 1.647 | 0.05696 |
| layers.4.mlp.down_proj | rvq8_k256x2 | 2.124 | 2.128 | 0.03453 |
| layers.4.mlp.down_proj | had_vq4_k256 | 2.100 | 2.126 | 0.03027 |
| layers.4.mlp.down_proj | had_vq4_k4096 | 3.120 | 3.136 | 0.00789 |
| layers.16.linear_attn.in_proj_qkv | rtn_int2 | 1.850 | 2.141 | 0.12685 |
| layers.16.linear_attn.in_proj_qkv | gptq_int2 | 1.852 | 2.141 | 0.03996 |
| layers.16.linear_attn.in_proj_qkv | had_gptq_int2 | 1.866 | 2.141 | 0.03803 |
| layers.16.linear_attn.in_proj_qkv | nf2 | 1.523 | 2.125 | 0.05975 |
| layers.16.linear_attn.in_proj_qkv | rtn_int3 | 2.731 | 3.148 | 0.02699 |
| layers.16.linear_attn.in_proj_qkv | gptq_int3 | 2.731 | 3.148 | 0.00695 |
| layers.16.linear_attn.in_proj_qkv | had_gptq_int3 | 2.747 | 3.148 | 0.00656 |
| layers.16.linear_attn.in_proj_qkv | nf3 | 2.812 | 3.125 | 0.00656 |
| layers.16.linear_attn.in_proj_qkv | rtn_int4 | 3.776 | 4.156 | 0.00611 |
| layers.16.linear_attn.in_proj_qkv | gptq_int4 | 3.776 | 4.156 | 0.00150 |
| layers.16.linear_attn.in_proj_qkv | had_gptq_int4 | 3.791 | 4.156 | 0.00141 |
| layers.16.linear_attn.in_proj_qkv | nf4 | 3.923 | 4.125 | 0.00133 |
| layers.16.linear_attn.in_proj_qkv | lloyd_row2 | 1.976 | 2.025 | 0.02282 |
| layers.16.linear_attn.in_proj_qkv | had_lloyd_row2 | 1.969 | 2.025 | 0.02022 |
| layers.16.linear_attn.in_proj_qkv | lloyd_row3 | 2.949 | 3.050 | 0.00655 |
| layers.16.linear_attn.in_proj_qkv | had_lloyd_row3 | 2.949 | 3.050 | 0.00578 |
| layers.16.linear_attn.in_proj_qkv | ecsq_a1.6 | 1.547 | nan | 0.02947 |
| layers.16.linear_attn.in_proj_qkv | had_ecsq_a1.6 | 1.549 | nan | 0.02927 |
| layers.16.linear_attn.in_proj_qkv | ecsq_a1.0 | 2.126 | nan | 0.01162 |
| layers.16.linear_attn.in_proj_qkv | had_ecsq_a1.0 | 2.127 | nan | 0.01146 |
| layers.16.linear_attn.in_proj_qkv | ecsq_a0.6 | 2.816 | nan | 0.00419 |
| layers.16.linear_attn.in_proj_qkv | had_ecsq_a0.6 | 2.817 | nan | 0.00412 |
| layers.16.linear_attn.in_proj_qkv | ecsq_a0.35 | 3.575 | nan | 0.00143 |
| layers.16.linear_attn.in_proj_qkv | had_ecsq_a0.35 | 3.577 | nan | 0.00140 |
| layers.16.linear_attn.in_proj_qkv | had_ecsq_rd_a1.0 | 2.009 | nan | 0.01277 |
| layers.16.linear_attn.in_proj_qkv | had_ecsq_rd_a0.6 | 2.768 | nan | 0.00433 |
| layers.16.linear_attn.in_proj_qkv | vq2_k64 | 3.034 | 3.125 | 0.00463 |
| layers.16.linear_attn.in_proj_qkv | vq2_k256 | 4.080 | 4.125 | 0.00130 |
| layers.16.linear_attn.in_proj_qkv | vq4_k256 | 2.096 | 2.126 | 0.01486 |
| layers.16.linear_attn.in_proj_qkv | vq4_k4096 | 3.121 | 3.138 | 0.00390 |
| layers.16.linear_attn.in_proj_qkv | vq8_k4096 | 1.640 | 1.650 | 0.02667 |
| layers.16.linear_attn.in_proj_qkv | rvq8_k256x2 | 2.125 | 2.128 | 0.01605 |
| layers.16.linear_attn.in_proj_qkv | had_vq4_k256 | 2.100 | 2.126 | 0.01428 |
| layers.16.linear_attn.in_proj_qkv | had_vq4_k4096 | 3.123 | 3.138 | 0.00377 |
| layers.16.linear_attn.out_proj | rtn_int2 | 1.840 | 2.141 | 0.29947 |
| layers.16.linear_attn.out_proj | gptq_int2 | 1.845 | 2.141 | 0.14428 |
| layers.16.linear_attn.out_proj | had_gptq_int2 | 1.867 | 2.141 | 0.10520 |
| layers.16.linear_attn.out_proj | nf2 | 1.517 | 2.125 | 0.19993 |
| layers.16.linear_attn.out_proj | rtn_int3 | 2.721 | 3.148 | 0.06573 |
| layers.16.linear_attn.out_proj | gptq_int3 | 2.723 | 3.148 | 0.02889 |
| layers.16.linear_attn.out_proj | had_gptq_int3 | 2.747 | 3.148 | 0.01724 |
| layers.16.linear_attn.out_proj | nf3 | 2.806 | 3.125 | 0.02499 |
| layers.16.linear_attn.out_proj | rtn_int4 | 3.767 | 4.156 | 0.01524 |
| layers.16.linear_attn.out_proj | gptq_int4 | 3.768 | 4.156 | 0.00659 |
| layers.16.linear_attn.out_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00368 |
| layers.16.linear_attn.out_proj | nf4 | 3.916 | 4.125 | 0.00519 |
| layers.16.linear_attn.out_proj | lloyd_row2 | 1.974 | 2.016 | 0.07085 |
| layers.16.linear_attn.out_proj | had_lloyd_row2 | 1.932 | 2.016 | 0.04699 |
| layers.16.linear_attn.out_proj | lloyd_row3 | 2.926 | 3.031 | 0.02051 |
| layers.16.linear_attn.out_proj | had_lloyd_row3 | 2.869 | 3.031 | 0.01311 |
| layers.16.linear_attn.out_proj | ecsq_a1.6 | 1.540 | nan | 0.11119 |
| layers.16.linear_attn.out_proj | had_ecsq_a1.6 | 1.566 | nan | 0.07724 |
| layers.16.linear_attn.out_proj | ecsq_a1.0 | 2.121 | nan | 0.04680 |
| layers.16.linear_attn.out_proj | had_ecsq_a1.0 | 2.133 | nan | 0.03019 |
| layers.16.linear_attn.out_proj | ecsq_a0.6 | 2.811 | nan | 0.01817 |
| layers.16.linear_attn.out_proj | had_ecsq_a0.6 | 2.818 | nan | 0.01087 |
| layers.16.linear_attn.out_proj | ecsq_a0.35 | 3.570 | nan | 0.00636 |
| layers.16.linear_attn.out_proj | had_ecsq_a0.35 | 3.576 | nan | 0.00370 |
| layers.16.linear_attn.out_proj | had_ecsq_rd_a1.0 | 2.006 | nan | 0.03365 |
| layers.16.linear_attn.out_proj | had_ecsq_rd_a0.6 | 2.765 | nan | 0.01142 |
| layers.16.linear_attn.out_proj | vq2_k64 | 3.036 | 3.125 | 0.01834 |
| layers.16.linear_attn.out_proj | vq2_k256 | 4.075 | 4.126 | 0.00646 |
| layers.16.linear_attn.out_proj | vq4_k256 | 2.094 | 2.127 | 0.04747 |
| layers.16.linear_attn.out_proj | vq4_k4096 | 3.134 | 3.150 | 0.01372 |
| layers.16.linear_attn.out_proj | vq8_k4096 | 1.662 | 1.675 | 0.07575 |
| layers.16.linear_attn.out_proj | rvq8_k256x2 | 2.127 | 2.131 | 0.05023 |
| layers.16.linear_attn.out_proj | had_vq4_k256 | 2.101 | 2.127 | 0.03740 |
| layers.16.linear_attn.out_proj | had_vq4_k4096 | 3.134 | 3.150 | 0.00978 |
| layers.16.mlp.gate_proj | rtn_int2 | 1.855 | 2.141 | 0.10998 |
| layers.16.mlp.gate_proj | gptq_int2 | 1.857 | 2.141 | 0.03768 |
| layers.16.mlp.gate_proj | had_gptq_int2 | 1.866 | 2.141 | 0.03666 |
| layers.16.mlp.gate_proj | nf2 | 1.533 | 2.125 | 0.05613 |
| layers.16.mlp.gate_proj | rtn_int3 | 2.735 | 3.148 | 0.02000 |
| layers.16.mlp.gate_proj | gptq_int3 | 2.735 | 3.148 | 0.00649 |
| layers.16.mlp.gate_proj | had_gptq_int3 | 2.747 | 3.148 | 0.00629 |
| layers.16.mlp.gate_proj | nf3 | 2.819 | 3.125 | 0.00616 |
| layers.16.mlp.gate_proj | rtn_int4 | 3.780 | 4.156 | 0.00436 |
| layers.16.mlp.gate_proj | gptq_int4 | 3.780 | 4.156 | 0.00140 |
| layers.16.mlp.gate_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00135 |
| layers.16.mlp.gate_proj | nf4 | 3.930 | 4.125 | 0.00125 |
| layers.16.mlp.gate_proj | lloyd_row2 | 1.947 | 2.025 | 0.02035 |
| layers.16.mlp.gate_proj | had_lloyd_row2 | 1.949 | 2.025 | 0.01814 |
| layers.16.mlp.gate_proj | lloyd_row3 | 2.953 | 3.050 | 0.00617 |
| layers.16.mlp.gate_proj | had_lloyd_row3 | 2.914 | 3.050 | 0.00513 |
| layers.16.mlp.gate_proj | ecsq_a1.6 | 1.551 | nan | 0.02827 |
| layers.16.mlp.gate_proj | had_ecsq_a1.6 | 1.551 | nan | 0.02816 |
| layers.16.mlp.gate_proj | ecsq_a1.0 | 2.128 | nan | 0.01108 |
| layers.16.mlp.gate_proj | had_ecsq_a1.0 | 2.128 | nan | 0.01101 |
| layers.16.mlp.gate_proj | ecsq_a0.6 | 2.817 | nan | 0.00399 |
| layers.16.mlp.gate_proj | had_ecsq_a0.6 | 2.818 | nan | 0.00396 |
| layers.16.mlp.gate_proj | ecsq_a0.35 | 3.576 | nan | 0.00136 |
| layers.16.mlp.gate_proj | had_ecsq_a0.35 | 3.577 | nan | 0.00135 |
| layers.16.mlp.gate_proj | had_ecsq_rd_a1.0 | 2.009 | nan | 0.01222 |
| layers.16.mlp.gate_proj | had_ecsq_rd_a0.6 | 2.767 | nan | 0.00415 |
| layers.16.mlp.gate_proj | vq2_k64 | 3.037 | 3.125 | 0.00424 |
| layers.16.mlp.gate_proj | vq2_k256 | 4.091 | 4.125 | 0.00123 |
| layers.16.mlp.gate_proj | vq4_k256 | 2.097 | 2.126 | 0.01385 |
| layers.16.mlp.gate_proj | vq4_k4096 | 3.120 | 3.136 | 0.00366 |
| layers.16.mlp.gate_proj | vq8_k4096 | 1.638 | 1.647 | 0.02504 |
| layers.16.mlp.gate_proj | rvq8_k256x2 | 2.125 | 2.128 | 0.01498 |
| layers.16.mlp.gate_proj | had_vq4_k256 | 2.100 | 2.126 | 0.01355 |
| layers.16.mlp.gate_proj | had_vq4_k4096 | 3.122 | 3.136 | 0.00360 |
| layers.16.mlp.down_proj | rtn_int2 | 1.835 | 2.141 | 0.24374 |
| layers.16.mlp.down_proj | gptq_int2 | 1.837 | 2.141 | 0.12817 |
| layers.16.mlp.down_proj | had_gptq_int2 | 1.866 | 2.141 | 0.10799 |
| layers.16.mlp.down_proj | nf2 | 1.485 | 2.125 | 0.18504 |
| layers.16.mlp.down_proj | rtn_int3 | 2.715 | 3.148 | 0.04589 |
| layers.16.mlp.down_proj | gptq_int3 | 2.715 | 3.148 | 0.02216 |
| layers.16.mlp.down_proj | had_gptq_int3 | 2.747 | 3.148 | 0.01812 |
| layers.16.mlp.down_proj | nf3 | 2.792 | 3.125 | 0.02017 |
| layers.16.mlp.down_proj | rtn_int4 | 3.761 | 4.156 | 0.00996 |
| layers.16.mlp.down_proj | gptq_int4 | 3.761 | 4.156 | 0.00476 |
| layers.16.mlp.down_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00388 |
| layers.16.mlp.down_proj | nf4 | 3.902 | 4.125 | 0.00410 |
| layers.16.mlp.down_proj | lloyd_row2 | 1.920 | 2.007 | 0.05787 |
| layers.16.mlp.down_proj | had_lloyd_row2 | 1.934 | 2.007 | 0.04893 |
| layers.16.mlp.down_proj | lloyd_row3 | 2.833 | 3.014 | 0.01649 |
| layers.16.mlp.down_proj | had_lloyd_row3 | 2.861 | 3.014 | 0.01361 |
| layers.16.mlp.down_proj | ecsq_a1.6 | 1.553 | nan | 0.09198 |
| layers.16.mlp.down_proj | had_ecsq_a1.6 | 1.562 | nan | 0.08174 |
| layers.16.mlp.down_proj | ecsq_a1.0 | 2.125 | nan | 0.03607 |
| layers.16.mlp.down_proj | had_ecsq_a1.0 | 2.130 | nan | 0.03192 |
| layers.16.mlp.down_proj | ecsq_a0.6 | 2.812 | nan | 0.01298 |
| layers.16.mlp.down_proj | had_ecsq_a0.6 | 2.816 | nan | 0.01150 |
| layers.16.mlp.down_proj | ecsq_a0.35 | 3.571 | nan | 0.00442 |
| layers.16.mlp.down_proj | had_ecsq_a0.35 | 3.574 | nan | 0.00391 |
| layers.16.mlp.down_proj | had_ecsq_rd_a1.0 | 2.014 | nan | 0.03536 |
| layers.16.mlp.down_proj | had_ecsq_rd_a0.6 | 2.767 | nan | 0.01205 |
| layers.16.mlp.down_proj | vq2_k64 | 3.046 | 3.125 | 0.01355 |
| layers.16.mlp.down_proj | vq2_k256 | 4.091 | 4.125 | 0.00408 |
| layers.16.mlp.down_proj | vq4_k256 | 2.094 | 2.126 | 0.04188 |
| layers.16.mlp.down_proj | vq4_k4096 | 3.118 | 3.136 | 0.01113 |
| layers.16.mlp.down_proj | vq8_k4096 | 1.636 | 1.647 | 0.07391 |
| layers.16.mlp.down_proj | rvq8_k256x2 | 2.124 | 2.128 | 0.04566 |
| layers.16.mlp.down_proj | had_vq4_k256 | 2.100 | 2.126 | 0.03933 |
| layers.16.mlp.down_proj | had_vq4_k4096 | 3.120 | 3.136 | 0.01034 |
| layers.28.linear_attn.in_proj_qkv | rtn_int2 | 1.856 | 2.141 | 0.06493 |
| layers.28.linear_attn.in_proj_qkv | gptq_int2 | 1.857 | 2.141 | 0.01540 |
| layers.28.linear_attn.in_proj_qkv | had_gptq_int2 | 1.867 | 2.141 | 0.01478 |
| layers.28.linear_attn.in_proj_qkv | nf2 | 1.532 | 2.125 | 0.02333 |
| layers.28.linear_attn.in_proj_qkv | rtn_int3 | 2.738 | 3.148 | 0.01125 |
| layers.28.linear_attn.in_proj_qkv | gptq_int3 | 2.738 | 3.148 | 0.00260 |
| layers.28.linear_attn.in_proj_qkv | had_gptq_int3 | 2.747 | 3.148 | 0.00247 |
| layers.28.linear_attn.in_proj_qkv | nf3 | 2.820 | 3.125 | 0.00246 |
| layers.28.linear_attn.in_proj_qkv | rtn_int4 | 3.783 | 4.156 | 0.00244 |
| layers.28.linear_attn.in_proj_qkv | gptq_int4 | 3.783 | 4.156 | 0.00056 |
| layers.28.linear_attn.in_proj_qkv | had_gptq_int4 | 3.791 | 4.156 | 0.00053 |
| layers.28.linear_attn.in_proj_qkv | nf4 | 3.931 | 4.125 | 0.00050 |
| layers.28.linear_attn.in_proj_qkv | lloyd_row2 | 1.943 | 2.025 | 0.00812 |
| layers.28.linear_attn.in_proj_qkv | had_lloyd_row2 | 1.939 | 2.025 | 0.00709 |
| layers.28.linear_attn.in_proj_qkv | lloyd_row3 | 2.930 | 3.050 | 0.00239 |
| layers.28.linear_attn.in_proj_qkv | had_lloyd_row3 | 2.899 | 3.050 | 0.00198 |
| layers.28.linear_attn.in_proj_qkv | ecsq_a1.6 | 1.560 | nan | 0.01120 |
| layers.28.linear_attn.in_proj_qkv | had_ecsq_a1.6 | 1.563 | nan | 0.01117 |
| layers.28.linear_attn.in_proj_qkv | ecsq_a1.0 | 2.131 | nan | 0.00439 |
| layers.28.linear_attn.in_proj_qkv | had_ecsq_a1.0 | 2.133 | nan | 0.00437 |
| layers.28.linear_attn.in_proj_qkv | ecsq_a0.6 | 2.817 | nan | 0.00158 |
| layers.28.linear_attn.in_proj_qkv | had_ecsq_a0.6 | 2.820 | nan | 0.00157 |
| layers.28.linear_attn.in_proj_qkv | ecsq_a0.35 | 3.575 | nan | 0.00054 |
| layers.28.linear_attn.in_proj_qkv | had_ecsq_a0.35 | 3.578 | nan | 0.00054 |
| layers.28.linear_attn.in_proj_qkv | had_ecsq_rd_a1.0 | 2.014 | nan | 0.00486 |
| layers.28.linear_attn.in_proj_qkv | had_ecsq_rd_a0.6 | 2.769 | nan | 0.00165 |
| layers.28.linear_attn.in_proj_qkv | vq2_k64 | 3.054 | 3.125 | 0.00171 |
| layers.28.linear_attn.in_proj_qkv | vq2_k256 | 4.086 | 4.125 | 0.00050 |
| layers.28.linear_attn.in_proj_qkv | vq4_k256 | 2.098 | 2.126 | 0.00557 |
| layers.28.linear_attn.in_proj_qkv | vq4_k4096 | 3.120 | 3.138 | 0.00145 |
| layers.28.linear_attn.in_proj_qkv | vq8_k4096 | 1.641 | 1.650 | 0.01012 |
| layers.28.linear_attn.in_proj_qkv | rvq8_k256x2 | 2.126 | 2.128 | 0.00602 |
| layers.28.linear_attn.in_proj_qkv | had_vq4_k256 | 2.100 | 2.126 | 0.00540 |
| layers.28.linear_attn.in_proj_qkv | had_vq4_k4096 | 3.122 | 3.138 | 0.00141 |
| layers.28.linear_attn.out_proj | rtn_int2 | 1.834 | 2.141 | 0.32859 |
| layers.28.linear_attn.out_proj | gptq_int2 | 1.840 | 2.141 | 0.13545 |
| layers.28.linear_attn.out_proj | had_gptq_int2 | 1.871 | 2.141 | 0.04019 |
| layers.28.linear_attn.out_proj | nf2 | 1.495 | 2.125 | 0.18720 |
| layers.28.linear_attn.out_proj | rtn_int3 | 2.712 | 3.148 | 0.07208 |
| layers.28.linear_attn.out_proj | gptq_int3 | 2.714 | 3.148 | 0.02498 |
| layers.28.linear_attn.out_proj | had_gptq_int3 | 2.748 | 3.148 | 0.00625 |
| layers.28.linear_attn.out_proj | nf3 | 2.793 | 3.125 | 0.02026 |
| layers.28.linear_attn.out_proj | rtn_int4 | 3.757 | 4.156 | 0.01599 |
| layers.28.linear_attn.out_proj | gptq_int4 | 3.758 | 4.156 | 0.00541 |
| layers.28.linear_attn.out_proj | had_gptq_int4 | 3.792 | 4.156 | 0.00132 |
| layers.28.linear_attn.out_proj | nf4 | 3.902 | 4.125 | 0.00413 |
| layers.28.linear_attn.out_proj | lloyd_row2 | 1.988 | 2.016 | 0.05477 |
| layers.28.linear_attn.out_proj | had_lloyd_row2 | 1.937 | 2.016 | 0.01803 |
| layers.28.linear_attn.out_proj | lloyd_row3 | 2.984 | 3.031 | 0.01642 |
| layers.28.linear_attn.out_proj | had_lloyd_row3 | 2.877 | 3.031 | 0.00472 |
| layers.28.linear_attn.out_proj | ecsq_a1.6 | 1.548 | nan | 0.09868 |
| layers.28.linear_attn.out_proj | had_ecsq_a1.6 | 1.576 | nan | 0.02764 |
| layers.28.linear_attn.out_proj | ecsq_a1.0 | 2.125 | nan | 0.03974 |
| layers.28.linear_attn.out_proj | had_ecsq_a1.0 | 2.138 | nan | 0.01079 |
| layers.28.linear_attn.out_proj | ecsq_a0.6 | 2.813 | nan | 0.01449 |
| layers.28.linear_attn.out_proj | had_ecsq_a0.6 | 2.820 | nan | 0.00389 |
| layers.28.linear_attn.out_proj | ecsq_a0.35 | 3.571 | nan | 0.00494 |
| layers.28.linear_attn.out_proj | had_ecsq_a0.35 | 3.577 | nan | 0.00132 |
| layers.28.linear_attn.out_proj | had_ecsq_rd_a1.0 | 2.013 | nan | 0.01233 |
| layers.28.linear_attn.out_proj | had_ecsq_rd_a0.6 | 2.767 | nan | 0.00412 |
| layers.28.linear_attn.out_proj | vq2_k64 | 3.034 | 3.125 | 0.01183 |
| layers.28.linear_attn.out_proj | vq2_k256 | 4.089 | 4.126 | 0.00388 |
| layers.28.linear_attn.out_proj | vq4_k256 | 2.088 | 2.127 | 0.02187 |
| layers.28.linear_attn.out_proj | vq4_k4096 | 3.132 | 3.150 | 0.00500 |
| layers.28.linear_attn.out_proj | vq8_k4096 | 1.659 | 1.675 | 0.02642 |
| layers.28.linear_attn.out_proj | rvq8_k256x2 | 2.122 | 2.131 | 0.02102 |
| layers.28.linear_attn.out_proj | had_vq4_k256 | 2.102 | 2.127 | 0.01421 |
| layers.28.linear_attn.out_proj | had_vq4_k4096 | 3.136 | 3.150 | 0.00357 |
| layers.28.mlp.gate_proj | rtn_int2 | 1.855 | 2.141 | 0.04532 |
| layers.28.mlp.gate_proj | gptq_int2 | 1.857 | 2.141 | 0.01205 |
| layers.28.mlp.gate_proj | had_gptq_int2 | 1.866 | 2.141 | 0.01171 |
| layers.28.mlp.gate_proj | nf2 | 1.528 | 2.125 | 0.01818 |
| layers.28.mlp.gate_proj | rtn_int3 | 2.738 | 3.148 | 0.00841 |
| layers.28.mlp.gate_proj | gptq_int3 | 2.738 | 3.148 | 0.00204 |
| layers.28.mlp.gate_proj | had_gptq_int3 | 2.746 | 3.148 | 0.00197 |
| layers.28.mlp.gate_proj | nf3 | 2.818 | 3.125 | 0.00194 |
| layers.28.mlp.gate_proj | rtn_int4 | 3.783 | 4.156 | 0.00182 |
| layers.28.mlp.gate_proj | gptq_int4 | 3.783 | 4.156 | 0.00044 |
| layers.28.mlp.gate_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00042 |
| layers.28.mlp.gate_proj | nf4 | 3.930 | 4.125 | 0.00039 |
| layers.28.mlp.gate_proj | lloyd_row2 | 1.884 | 2.025 | 0.00631 |
| layers.28.mlp.gate_proj | had_lloyd_row2 | 1.935 | 2.025 | 0.00535 |
| layers.28.mlp.gate_proj | lloyd_row3 | 2.886 | 3.050 | 0.00179 |
| layers.28.mlp.gate_proj | had_lloyd_row3 | 2.893 | 3.050 | 0.00151 |
| layers.28.mlp.gate_proj | ecsq_a1.6 | 1.560 | nan | 0.00890 |
| layers.28.mlp.gate_proj | had_ecsq_a1.6 | 1.561 | nan | 0.00888 |
| layers.28.mlp.gate_proj | ecsq_a1.0 | 2.131 | nan | 0.00348 |
| layers.28.mlp.gate_proj | had_ecsq_a1.0 | 2.132 | nan | 0.00347 |
| layers.28.mlp.gate_proj | ecsq_a0.6 | 2.818 | nan | 0.00125 |
| layers.28.mlp.gate_proj | had_ecsq_a0.6 | 2.819 | nan | 0.00125 |
| layers.28.mlp.gate_proj | ecsq_a0.35 | 3.576 | nan | 0.00043 |
| layers.28.mlp.gate_proj | had_ecsq_a0.35 | 3.578 | nan | 0.00043 |
| layers.28.mlp.gate_proj | had_ecsq_rd_a1.0 | 2.008 | nan | 0.00385 |
| layers.28.mlp.gate_proj | had_ecsq_rd_a0.6 | 2.767 | nan | 0.00131 |
| layers.28.mlp.gate_proj | vq2_k64 | 3.053 | 3.125 | 0.00135 |
| layers.28.mlp.gate_proj | vq2_k256 | 4.086 | 4.125 | 0.00039 |
| layers.28.mlp.gate_proj | vq4_k256 | 2.098 | 2.126 | 0.00434 |
| layers.28.mlp.gate_proj | vq4_k4096 | 3.121 | 3.136 | 0.00115 |
| layers.28.mlp.gate_proj | vq8_k4096 | 1.638 | 1.647 | 0.00782 |
| layers.28.mlp.gate_proj | rvq8_k256x2 | 2.125 | 2.128 | 0.00467 |
| layers.28.mlp.gate_proj | had_vq4_k256 | 2.100 | 2.126 | 0.00424 |
| layers.28.mlp.gate_proj | had_vq4_k4096 | 3.122 | 3.136 | 0.00112 |
| layers.28.mlp.down_proj | rtn_int2 | 1.854 | 2.141 | 0.25313 |
| layers.28.mlp.down_proj | gptq_int2 | 1.856 | 2.141 | 0.07441 |
| layers.28.mlp.down_proj | had_gptq_int2 | 1.867 | 2.141 | 0.04238 |
| layers.28.mlp.down_proj | nf2 | 1.526 | 2.125 | 0.11048 |
| layers.28.mlp.down_proj | rtn_int3 | 2.736 | 3.148 | 0.04729 |
| layers.28.mlp.down_proj | gptq_int3 | 2.736 | 3.148 | 0.01289 |
| layers.28.mlp.down_proj | had_gptq_int3 | 2.747 | 3.148 | 0.00674 |
| layers.28.mlp.down_proj | nf3 | 2.817 | 3.125 | 0.01233 |
| layers.28.mlp.down_proj | rtn_int4 | 3.781 | 4.156 | 0.01041 |
| layers.28.mlp.down_proj | gptq_int4 | 3.781 | 4.156 | 0.00278 |
| layers.28.mlp.down_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00143 |
| layers.28.mlp.down_proj | nf4 | 3.928 | 4.125 | 0.00252 |
| layers.28.mlp.down_proj | lloyd_row2 | 1.958 | 2.007 | 0.03756 |
| layers.28.mlp.down_proj | had_lloyd_row2 | 1.967 | 2.007 | 0.02030 |
| layers.28.mlp.down_proj | lloyd_row3 | 2.920 | 3.014 | 0.01104 |
| layers.28.mlp.down_proj | had_lloyd_row3 | 2.915 | 3.014 | 0.00534 |
| layers.28.mlp.down_proj | ecsq_a1.6 | 1.597 | nan | 0.06173 |
| layers.28.mlp.down_proj | had_ecsq_a1.6 | 1.589 | nan | 0.03406 |
| layers.28.mlp.down_proj | ecsq_a1.0 | 2.146 | nan | 0.02422 |
| layers.28.mlp.down_proj | had_ecsq_a1.0 | 2.142 | nan | 0.01331 |
| layers.28.mlp.down_proj | ecsq_a0.6 | 2.822 | nan | 0.00872 |
| layers.28.mlp.down_proj | had_ecsq_a0.6 | 2.821 | nan | 0.00479 |
| layers.28.mlp.down_proj | ecsq_a0.35 | 3.575 | nan | 0.00297 |
| layers.28.mlp.down_proj | had_ecsq_a0.35 | 3.575 | nan | 0.00163 |
| layers.28.mlp.down_proj | had_ecsq_rd_a1.0 | 2.026 | nan | 0.01494 |
| layers.28.mlp.down_proj | had_ecsq_rd_a0.6 | 2.771 | nan | 0.00504 |
| layers.28.mlp.down_proj | vq2_k64 | 3.052 | 3.125 | 0.00708 |
| layers.28.mlp.down_proj | vq2_k256 | 4.092 | 4.125 | 0.00224 |
| layers.28.mlp.down_proj | vq4_k256 | 2.096 | 2.126 | 0.01863 |
| layers.28.mlp.down_proj | vq4_k4096 | 3.119 | 3.136 | 0.00485 |
| layers.28.mlp.down_proj | vq8_k4096 | 1.637 | 1.647 | 0.03037 |
| layers.28.mlp.down_proj | rvq8_k256x2 | 2.125 | 2.128 | 0.02004 |
| layers.28.mlp.down_proj | had_vq4_k256 | 2.100 | 2.126 | 0.01530 |
| layers.28.mlp.down_proj | had_vq4_k4096 | 3.122 | 3.136 | 0.00388 |
| layers.3.self_attn.q_proj | rtn_int2 | 1.857 | 2.141 | 0.04356 |
| layers.3.self_attn.q_proj | gptq_int2 | 1.859 | 2.141 | 0.00434 |
| layers.3.self_attn.q_proj | had_gptq_int2 | 1.866 | 2.141 | 0.00411 |
| layers.3.self_attn.q_proj | nf2 | 1.537 | 2.125 | 0.00694 |
| layers.3.self_attn.q_proj | rtn_int3 | 2.738 | 3.148 | 0.00872 |
| layers.3.self_attn.q_proj | gptq_int3 | 2.738 | 3.148 | 0.00074 |
| layers.3.self_attn.q_proj | had_gptq_int3 | 2.747 | 3.148 | 0.00070 |
| layers.3.self_attn.q_proj | nf3 | 2.823 | 3.125 | 0.00071 |
| layers.3.self_attn.q_proj | rtn_int4 | 3.783 | 4.156 | 0.00187 |
| layers.3.self_attn.q_proj | gptq_int4 | 3.783 | 4.156 | 0.00016 |
| layers.3.self_attn.q_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00015 |
| layers.3.self_attn.q_proj | nf4 | 3.934 | 4.125 | 0.00014 |
| layers.3.self_attn.q_proj | lloyd_row2 | 1.930 | 2.025 | 0.00238 |
| layers.3.self_attn.q_proj | had_lloyd_row2 | 1.939 | 2.025 | 0.00200 |
| layers.3.self_attn.q_proj | lloyd_row3 | 2.945 | 3.050 | 0.00075 |
| layers.3.self_attn.q_proj | had_lloyd_row3 | 2.915 | 3.050 | 0.00057 |
| layers.3.self_attn.q_proj | ecsq_a1.6 | 1.553 | nan | 0.00322 |
| layers.3.self_attn.q_proj | had_ecsq_a1.6 | 1.553 | nan | 0.00317 |
| layers.3.self_attn.q_proj | ecsq_a1.0 | 2.128 | nan | 0.00127 |
| layers.3.self_attn.q_proj | had_ecsq_a1.0 | 2.129 | nan | 0.00124 |
| layers.3.self_attn.q_proj | ecsq_a0.6 | 2.817 | nan | 0.00046 |
| layers.3.self_attn.q_proj | had_ecsq_a0.6 | 2.818 | nan | 0.00045 |
| layers.3.self_attn.q_proj | ecsq_a0.35 | 3.576 | nan | 0.00016 |
| layers.3.self_attn.q_proj | had_ecsq_a0.35 | 3.578 | nan | 0.00015 |
| layers.3.self_attn.q_proj | had_ecsq_rd_a1.0 | 2.015 | nan | 0.00139 |
| layers.3.self_attn.q_proj | had_ecsq_rd_a0.6 | 2.770 | nan | 0.00047 |
| layers.3.self_attn.q_proj | vq2_k64 | 3.060 | 3.125 | 0.00050 |
| layers.3.self_attn.q_proj | vq2_k256 | 4.085 | 4.125 | 0.00014 |
| layers.3.self_attn.q_proj | vq4_k256 | 2.099 | 2.126 | 0.00161 |
| layers.3.self_attn.q_proj | vq4_k4096 | 3.121 | 3.138 | 0.00042 |
| layers.3.self_attn.q_proj | vq8_k4096 | 1.641 | 1.650 | 0.00294 |
| layers.3.self_attn.q_proj | rvq8_k256x2 | 2.126 | 2.128 | 0.00175 |
| layers.3.self_attn.q_proj | had_vq4_k256 | 2.101 | 2.126 | 0.00155 |
| layers.3.self_attn.q_proj | had_vq4_k4096 | 3.123 | 3.138 | 0.00040 |
| layers.3.self_attn.o_proj | rtn_int2 | 1.836 | 2.141 | 0.15704 |
| layers.3.self_attn.o_proj | gptq_int2 | 1.842 | 2.141 | 0.04008 |
| layers.3.self_attn.o_proj | had_gptq_int2 | 1.871 | 2.141 | 0.02139 |
| layers.3.self_attn.o_proj | nf2 | 1.499 | 2.125 | 0.05895 |
| layers.3.self_attn.o_proj | rtn_int3 | 2.713 | 3.148 | 0.03248 |
| layers.3.self_attn.o_proj | gptq_int3 | 2.715 | 3.148 | 0.00714 |
| layers.3.self_attn.o_proj | had_gptq_int3 | 2.749 | 3.148 | 0.00333 |
| layers.3.self_attn.o_proj | nf3 | 2.794 | 3.125 | 0.00611 |
| layers.3.self_attn.o_proj | rtn_int4 | 3.759 | 4.156 | 0.00720 |
| layers.3.self_attn.o_proj | gptq_int4 | 3.759 | 4.156 | 0.00154 |
| layers.3.self_attn.o_proj | had_gptq_int4 | 3.792 | 4.156 | 0.00070 |
| layers.3.self_attn.o_proj | nf4 | 3.904 | 4.125 | 0.00124 |
| layers.3.self_attn.o_proj | lloyd_row2 | 1.980 | 2.016 | 0.01777 |
| layers.3.self_attn.o_proj | had_lloyd_row2 | 1.939 | 2.016 | 0.00955 |
| layers.3.self_attn.o_proj | lloyd_row3 | 2.978 | 3.031 | 0.00523 |
| layers.3.self_attn.o_proj | had_lloyd_row3 | 2.883 | 3.031 | 0.00254 |
| layers.3.self_attn.o_proj | ecsq_a1.6 | 1.542 | nan | 0.03189 |
| layers.3.self_attn.o_proj | had_ecsq_a1.6 | 1.564 | nan | 0.01624 |
| layers.3.self_attn.o_proj | ecsq_a1.0 | 2.122 | nan | 0.01278 |
| layers.3.self_attn.o_proj | had_ecsq_a1.0 | 2.132 | nan | 0.00635 |
| layers.3.self_attn.o_proj | ecsq_a0.6 | 2.812 | nan | 0.00463 |
| layers.3.self_attn.o_proj | had_ecsq_a0.6 | 2.818 | nan | 0.00228 |
| layers.3.self_attn.o_proj | ecsq_a0.35 | 3.571 | nan | 0.00157 |
| layers.3.self_attn.o_proj | had_ecsq_a0.35 | 3.576 | nan | 0.00078 |
| layers.3.self_attn.o_proj | had_ecsq_rd_a1.0 | 2.007 | nan | 0.00713 |
| layers.3.self_attn.o_proj | had_ecsq_rd_a0.6 | 2.765 | nan | 0.00240 |
| layers.3.self_attn.o_proj | vq2_k64 | 3.042 | 3.125 | 0.00338 |
| layers.3.self_attn.o_proj | vq2_k256 | 4.088 | 4.126 | 0.00099 |
| layers.3.self_attn.o_proj | vq4_k256 | 2.091 | 2.127 | 0.00852 |
| layers.3.self_attn.o_proj | vq4_k4096 | 3.133 | 3.150 | 0.00218 |
| layers.3.self_attn.o_proj | vq8_k4096 | 1.662 | 1.675 | 0.01362 |
| layers.3.self_attn.o_proj | rvq8_k256x2 | 2.125 | 2.131 | 0.00904 |
| layers.3.self_attn.o_proj | had_vq4_k256 | 2.102 | 2.127 | 0.00749 |
| layers.3.self_attn.o_proj | had_vq4_k4096 | 3.135 | 3.150 | 0.00189 |
| layers.27.self_attn.q_proj | rtn_int2 | 1.846 | 2.141 | 0.09954 |
| layers.27.self_attn.q_proj | gptq_int2 | 1.850 | 2.141 | 0.02444 |
| layers.27.self_attn.q_proj | had_gptq_int2 | 1.867 | 2.141 | 0.02209 |
| layers.27.self_attn.q_proj | nf2 | 1.518 | 2.125 | 0.03738 |
| layers.27.self_attn.q_proj | rtn_int3 | 2.730 | 3.148 | 0.01802 |
| layers.27.self_attn.q_proj | gptq_int3 | 2.731 | 3.148 | 0.00412 |
| layers.27.self_attn.q_proj | had_gptq_int3 | 2.747 | 3.148 | 0.00363 |
| layers.27.self_attn.q_proj | nf3 | 2.808 | 3.125 | 0.00384 |
| layers.27.self_attn.q_proj | rtn_int4 | 3.776 | 4.156 | 0.00396 |
| layers.27.self_attn.q_proj | gptq_int4 | 3.776 | 4.156 | 0.00088 |
| layers.27.self_attn.q_proj | had_gptq_int4 | 3.791 | 4.156 | 0.00078 |
| layers.27.self_attn.q_proj | nf4 | 3.919 | 4.125 | 0.00077 |
| layers.27.self_attn.q_proj | lloyd_row2 | 1.922 | 2.025 | 0.01295 |
| layers.27.self_attn.q_proj | had_lloyd_row2 | 1.944 | 2.025 | 0.01047 |
| layers.27.self_attn.q_proj | lloyd_row3 | 2.877 | 3.050 | 0.00379 |
| layers.27.self_attn.q_proj | had_lloyd_row3 | 2.899 | 3.050 | 0.00287 |
| layers.27.self_attn.q_proj | ecsq_a1.6 | 1.572 | nan | 0.01684 |
| layers.27.self_attn.q_proj | had_ecsq_a1.6 | 1.577 | nan | 0.01621 |
| layers.27.self_attn.q_proj | ecsq_a1.0 | 2.136 | nan | 0.00663 |
| layers.27.self_attn.q_proj | had_ecsq_a1.0 | 2.139 | nan | 0.00634 |
| layers.27.self_attn.q_proj | ecsq_a0.6 | 2.818 | nan | 0.00239 |
| layers.27.self_attn.q_proj | had_ecsq_a0.6 | 2.822 | nan | 0.00228 |
| layers.27.self_attn.q_proj | ecsq_a0.35 | 3.574 | nan | 0.00081 |
| layers.27.self_attn.q_proj | had_ecsq_a0.35 | 3.579 | nan | 0.00078 |
| layers.27.self_attn.q_proj | had_ecsq_rd_a1.0 | 2.028 | nan | 0.00709 |
| layers.27.self_attn.q_proj | had_ecsq_rd_a0.6 | 2.775 | nan | 0.00240 |
| layers.27.self_attn.q_proj | vq2_k64 | 3.046 | 3.125 | 0.00279 |
| layers.27.self_attn.q_proj | vq2_k256 | 4.084 | 4.125 | 0.00082 |
| layers.27.self_attn.q_proj | vq4_k256 | 2.095 | 2.126 | 0.00854 |
| layers.27.self_attn.q_proj | vq4_k4096 | 3.121 | 3.138 | 0.00220 |
| layers.27.self_attn.q_proj | vq8_k4096 | 1.640 | 1.650 | 0.01536 |
| layers.27.self_attn.q_proj | rvq8_k256x2 | 2.125 | 2.128 | 0.00921 |
| layers.27.self_attn.q_proj | had_vq4_k256 | 2.100 | 2.126 | 0.00807 |
| layers.27.self_attn.q_proj | had_vq4_k4096 | 3.122 | 3.138 | 0.00209 |
| layers.27.self_attn.o_proj | rtn_int2 | 1.826 | 2.141 | 0.35357 |
| layers.27.self_attn.o_proj | gptq_int2 | 1.834 | 2.141 | 0.07765 |
| layers.27.self_attn.o_proj | had_gptq_int2 | 1.869 | 2.141 | 0.05536 |
| layers.27.self_attn.o_proj | nf2 | 1.485 | 2.125 | 0.11106 |
| layers.27.self_attn.o_proj | rtn_int3 | 2.703 | 3.148 | 0.07559 |
| layers.27.self_attn.o_proj | gptq_int3 | 2.706 | 3.148 | 0.01469 |
| layers.27.self_attn.o_proj | had_gptq_int3 | 2.749 | 3.148 | 0.00912 |
| layers.27.self_attn.o_proj | nf3 | 2.783 | 3.125 | 0.01225 |
| layers.27.self_attn.o_proj | rtn_int4 | 3.748 | 4.156 | 0.01833 |
| layers.27.self_attn.o_proj | gptq_int4 | 3.749 | 4.156 | 0.00327 |
| layers.27.self_attn.o_proj | had_gptq_int4 | 3.792 | 4.156 | 0.00195 |
| layers.27.self_attn.o_proj | nf4 | 3.892 | 4.125 | 0.00253 |
| layers.27.self_attn.o_proj | lloyd_row2 | 1.989 | 2.016 | 0.03870 |
| layers.27.self_attn.o_proj | had_lloyd_row2 | 1.936 | 2.016 | 0.02540 |
| layers.27.self_attn.o_proj | lloyd_row3 | 2.954 | 3.031 | 0.01064 |
| layers.27.self_attn.o_proj | had_lloyd_row3 | 2.878 | 3.031 | 0.00698 |
| layers.27.self_attn.o_proj | ecsq_a1.6 | 1.548 | nan | 0.05798 |
| layers.27.self_attn.o_proj | had_ecsq_a1.6 | 1.561 | nan | 0.04274 |
| layers.27.self_attn.o_proj | ecsq_a1.0 | 2.125 | nan | 0.02374 |
| layers.27.self_attn.o_proj | had_ecsq_a1.0 | 2.131 | nan | 0.01670 |
| layers.27.self_attn.o_proj | ecsq_a0.6 | 2.812 | nan | 0.00876 |
| layers.27.self_attn.o_proj | had_ecsq_a0.6 | 2.817 | nan | 0.00600 |
| layers.27.self_attn.o_proj | ecsq_a0.35 | 3.570 | nan | 0.00303 |
| layers.27.self_attn.o_proj | had_ecsq_a0.35 | 3.576 | nan | 0.00204 |
| layers.27.self_attn.o_proj | had_ecsq_rd_a1.0 | 2.005 | nan | 0.01872 |
| layers.27.self_attn.o_proj | had_ecsq_rd_a0.6 | 2.764 | nan | 0.00632 |
| layers.27.self_attn.o_proj | vq2_k64 | 3.048 | 3.125 | 0.01311 |
| layers.27.self_attn.o_proj | vq2_k256 | 4.081 | 4.126 | 0.00527 |
| layers.27.self_attn.o_proj | vq4_k256 | 2.093 | 2.127 | 0.02820 |
| layers.27.self_attn.o_proj | vq4_k4096 | 3.134 | 3.150 | 0.00659 |
| layers.27.self_attn.o_proj | vq8_k4096 | 1.663 | 1.675 | 0.04029 |
| layers.27.self_attn.o_proj | rvq8_k256x2 | 2.126 | 2.131 | 0.02771 |
| layers.27.self_attn.o_proj | had_vq4_k256 | 2.100 | 2.127 | 0.02018 |
| layers.27.self_attn.o_proj | had_vq4_k4096 | 3.136 | 3.150 | 0.00523 |
