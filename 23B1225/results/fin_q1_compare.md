# Q1: low-rate rot_ecsq recipes on A2 (10%), P1 proxy vs the A2 bf16 teacher

No head penalty on the candidates; calibration = A2's (pinned). Token-weighted kl / nll_gap / agree; trace means for kl_last256 and the termination log-probs.

| model | size | linear bpw | kl | kl_last256 | nll_gap | agree | lq </think> | lq <\|im_end\|> |
|---|---|---|---|---|---|---|---|---|
| ref20 (shipped 20%, penalty on) | 19.181% | - | 0.0177 | 0.0060 | 0.0183 | 0.9598 | -0.205 | -0.008 |
| flat_1p65 | 9.569% | 1.653 | 0.2497 | 0.1483 | 0.2493 | 0.8648 | -0.835 | -2.245 |
| shift_1p65 | 9.562% | 1.652 | 0.2658 | 0.1732 | 0.2663 | 0.8622 | -1.048 | -5.142 |
| flat_1p50 | 8.810% | 1.506 | 0.4319 | 0.2903 | 0.4311 | 0.8245 | -1.113 | -5.290 |
| flat_1p35 | 8.049% | 1.358 | 0.8356 | 0.6299 | 0.8348 | 0.7510 | -3.297 | -7.344 |

## Allocation at 1.65 bpw: shift - flat (paired per trace)

| metric | flat | shift | delta +/- se | traces lower |
|---|---|---|---|---|
| kl | 0.24928 | 0.26613 | +0.01685 +/- 0.00293 | 4/32 |
| kl_last256 | 0.14826 | 0.17320 | +0.02495 +/- 0.00629 | 7/32 |
| nll | 0.62812 | 0.64527 | +0.01715 +/- 0.00309 | 3/32 |
| lq_think_end | -0.83540 | -1.04810 | -0.21270 +/- 0.15732 | 16/32 |
| lq_im_end | -2.24541 | -5.14208 | -2.89667 +/- 0.32029 | 31/32 |

## Rate curve (flat), paired vs flat_1p65

| candidate | kl delta +/- se | kl_last256 delta +/- se |
|---|---|---|
| flat_1p50 | +0.18401 +/- 0.00745 | +0.14206 +/- 0.01326 |
| flat_1p35 | +0.59538 +/- 0.02088 | +0.48164 +/- 0.04512 |

**Allocation winner: flat.** The base rate for recovery training is chosen once the adapter's size is fixed (it ships inside the 9.75%): flat_1p65 leaves no room for one, so the curve above prices the bpw an adapter would take.
