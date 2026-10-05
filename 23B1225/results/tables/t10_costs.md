# Compression and decompression cost (RTX PRO 6000, 96 GB)

| build | size % | compress min | peak GPU GiB | decompress min |
|---|---|---|---|---|
| 3B C1_alloc | 19.52 | 25.14 | 55.24 | 3.82 |
| 3B C2_flat3 | 17.34 | 31.46 | 55.24 | 4.57 |
| 3D W07 20% T2 | 19.52 | 25.05 | 51.81 | - |
| 3E W07 20% T1 | 19.2 | 23.39 | 51.81 | - |
| 3F W07 10% T2 | 9.635 | 14.56 | 51.81 | - |
| Run 4 L0_rtn | 19.36 | 4.26 | 7.97 | 4.85 |
| Run 4 L1_gptq | 19.36 | 22.37 | 55.42 | 4.86 |
| Run 4 L2_gptqv2 | 19.36 | 23.03 | 55.42 | 4.89 |
| Run 4 T1_twin | 19.2 | 23.58 | 55.24 | 3.91 |
| restore W06_S02_20 (graders' path) | 19.37 | - | - | 5.01 |
| restore W06_S01_20 (graders' path) | 19.36 | - | - | 5 |
| restore W07_S02_20 (graders' path) | 19.2 | - | - | 3.98 |
| restore W07_S01_20 (graders' path) | 19.52 | - | - | 3.9 |
| restore W06_S02_40 (graders' path) | 36.81 | - | - | 2.9 |
| restore W06_S01_40 (graders' path) | 36.8 | - | - | 2.75 |
