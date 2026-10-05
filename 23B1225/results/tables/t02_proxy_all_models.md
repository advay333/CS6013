# Proxy (teacher-forced KL to base on held-out dev traces)

| model | traces | KL | NLL gap | argmax agree | lq(</think>) (base -0.82) |
|---|---|---|---|---|---|
| W04 RTN 40% | 88 | 0.03249 | 0.03807 | 0.9477 | -0.961 |
| W05 GPTQ 40% | 88 | 0.00418 | 0.00497 | 0.9806 | -0.857 |
| W06 S01 40% (GPTQv2) | 88 | 0.00408 | 0.00458 | 0.9809 | -0.871 |
| W06 S02 40% (+AWQ) | 88 | 0.00391 | 0.00433 | 0.9814 | -0.786 |
| W06 S01 20% (GPTQv2) | 88 | 0.05634 | 0.0619 | 0.9247 | -1.133 |
| W06 S02 20% (+AWQ) | 88 | 0.0544 | 0.05969 | 0.9261 | -1.061 |
| 2B calib A (128 x 4K) | 88 | 0.05218 | 0.05675 | 0.9275 | -1.459 |
| 2B calib B (512 x 4K) | 88 | 0.05116 | 0.056 | 0.9277 | -1.401 |
| 2B calib C (64 x full) | 88 | 0.04993 | 0.05465 | 0.9283 | -1.247 |
| 3B C2 flat int3 + pruned/int4 emb | 88 | 0.03637 | 0.0415 | 0.9431 | -1.278 |
| 3B C1 allocated (held out) | 88 | 0.02119 | 0.02395 | 0.9545 | -1.285 |
| W07 S01 20% Track 2 (shipped) | 88 | 0.02098 | 0.02381 | 0.9548 | -1.203 |
| W07 S02 20% Track 1 (shipped) | 88 | 0.0129 | 0.01445 | 0.9637 | -1.067 |
| W07 S01 10% Track 2 (shipped) | 88 | 1.204 | 1.283 | 0.6643 | -6.28 |
| Run 4 L0 RTN flat int3 | 88 | 0.3279 | 0.3616 | 0.8256 | -1.757 |
| Run 4 L1 GPTQ flat int3 | 88 | 0.05458 | 0.06063 | 0.9245 | -0.975 |
| Run 4 L2 GPTQv2 flat int3 | 88 | 0.05164 | 0.05642 | 0.9275 | -1.092 |
| Run 4 Track 1 twin (held out) | 88 | 0.01293 | 0.01447 | 0.9636 | -1.134 |

Run 2A's sweep used 24 of the same traces; everything here uses 88. W07 shipped builds (3D/3E/3F) saw dev traces in calibration.
