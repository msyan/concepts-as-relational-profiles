# Module 2 late-training follow-up (post-hoc exploratory)

Independent cached-data reanalysis of steps 64000 -> 143000. No new model forward passes or representation extraction were performed. All 18 old checkpoints were replayed before any late contrast was computed.

## Validation gates

| metric family | max abs diff vs frozen artifacts | gate |
|---|---:|---|
| determinacy / shuffle / fit_A / highfreq50, all layers | 0.000e+00 | PASS |
| per-concept fit_A means + effective rank | 0.000e+00 | PASS |
| T1 raw / both baselines / random / per-chain values | 0.000e+00 | PASS |
| **overall** | **0.000e+00** | **PASS** |

Tolerance: <1e-06. Frozen source SHA-256 values are stored in the JSON; before/after comparison unchanged: **True**.

## Determinacy, fit_A, universality ratio, and effective rank

| model | step | determinacy | fit_A | determinacy/fit_A | effective rank |
|---|---:|---:|---:|---:|---:|
| pythia-70m | 64000 | 0.680910 | 0.767376 | 0.887323 | 33.063049 |
| pythia-70m | 143000 | 0.704124 | 0.761117 | 0.925119 | 5.033943 |
| pythia-160m | 64000 | 0.652369 | 0.714668 | 0.912828 | 19.053186 |
| pythia-160m | 143000 | 0.691286 | 0.717826 | 0.963027 | 3.157639 |
| pythia-410m | 64000 | 0.578100 | 0.665657 | 0.868466 | 44.661854 |
| pythia-410m | 143000 | 0.598044 | 0.674560 | 0.886568 | 40.987797 |

Contrasts are 143000 minus 64000. Determinacy and fit_A use paired concept bootstrap; the ratio bootstrap pairs each split across checkpoints.

| model | determinacy diff [95% CI]; p | fit_A diff [95% CI]; p | ratio diff [95% CI]; p | rank absolute / relative change |
|---|---|---|---|---|
| pythia-70m | +0.0232 [+0.0030, +0.0442]; p=0.0236 | -0.0063 [-0.0147, +0.0024]; p=0.1498 | +0.0378 [+0.0087, +0.0673]; p=0.0094 | -28.029106 / -84.77% |
| pythia-160m | +0.0389 [+0.0116, +0.0652]; p=0.0032 | +0.0032 [-0.0100, +0.0160]; p=0.6478 | +0.0502 [+0.0091, +0.0914]; p=0.0154 | -15.895548 / -83.43% |
| pythia-410m | +0.0199 [+0.0131, +0.0267]; p<2e-4 | +0.0089 [+0.0056, +0.0121]; p<2e-4 | +0.0181 [+0.0071, +0.0292]; p=0.0010 | -3.674057 / -8.23% |

## T1 compositionality: complete 18-checkpoint trajectories

Additive gain = composition - max(single-level baseline means), not the mean of a per-chain maximum.

| model | step | raw composition | baseline d1 | baseline d2 | additive gain | random |
|---|---:|---:|---:|---:|---:|---:|
| pythia-70m | 0 | 0.059912 | 0.023339 | 0.048211 | 0.011700 | -0.002508 |
| pythia-70m | 2 | 0.059913 | 0.023340 | 0.048212 | 0.011701 | -0.002508 |
| pythia-70m | 8 | 0.060059 | 0.023433 | 0.048259 | 0.011800 | -0.002538 |
| pythia-70m | 32 | 0.059503 | 0.021853 | 0.047890 | 0.011612 | -0.003288 |
| pythia-70m | 64 | 0.058555 | 0.021433 | 0.044776 | 0.013779 | -0.003972 |
| pythia-70m | 128 | 0.093270 | 0.038829 | 0.067803 | 0.025467 | -0.003223 |
| pythia-70m | 256 | 0.194628 | 0.173639 | 0.140646 | 0.020989 | 0.000537 |
| pythia-70m | 512 | 0.198595 | 0.173698 | 0.142871 | 0.024898 | -0.001914 |
| pythia-70m | 1000 | 0.186579 | 0.167670 | 0.122654 | 0.018909 | 0.000321 |
| pythia-70m | 2000 | 0.221359 | 0.195060 | 0.167370 | 0.026299 | -0.000573 |
| pythia-70m | 3000 | 0.217255 | 0.186180 | 0.173005 | 0.031075 | -0.002325 |
| pythia-70m | 4000 | 0.218215 | 0.186342 | 0.172831 | 0.031874 | -0.001962 |
| pythia-70m | 5000 | 0.204584 | 0.174623 | 0.157704 | 0.029961 | -0.002756 |
| pythia-70m | 8000 | 0.214463 | 0.185945 | 0.162590 | 0.028518 | -0.000389 |
| pythia-70m | 16000 | 0.226253 | 0.192440 | 0.185226 | 0.033813 | 0.000020 |
| pythia-70m | 32000 | 0.238622 | 0.210730 | 0.192884 | 0.027891 | 0.001503 |
| pythia-70m | 64000 | 0.250676 | 0.224524 | 0.197128 | 0.026152 | 0.003121 |
| pythia-70m | 143000 | 0.276636 | 0.259675 | 0.207754 | 0.016961 | 0.016605 |
| pythia-160m | 0 | 0.060525 | 0.019793 | 0.046217 | 0.014309 | 0.000556 |
| pythia-160m | 2 | 0.060518 | 0.019787 | 0.046212 | 0.014306 | 0.000556 |
| pythia-160m | 8 | 0.058855 | 0.018723 | 0.045057 | 0.013797 | 0.000541 |
| pythia-160m | 32 | 0.055265 | 0.017463 | 0.043138 | 0.012126 | -0.000354 |
| pythia-160m | 64 | 0.029246 | -0.004699 | 0.037912 | -0.008666 | 0.002324 |
| pythia-160m | 128 | 0.088392 | 0.042391 | 0.071731 | 0.016661 | 0.004835 |
| pythia-160m | 256 | 0.185596 | 0.158268 | 0.143486 | 0.027328 | 0.007977 |
| pythia-160m | 512 | 0.215912 | 0.187474 | 0.151871 | 0.028438 | 0.003469 |
| pythia-160m | 1000 | 0.218426 | 0.190344 | 0.161894 | 0.028082 | 0.003913 |
| pythia-160m | 2000 | 0.228521 | 0.196688 | 0.175711 | 0.031833 | 0.004631 |
| pythia-160m | 3000 | 0.241008 | 0.205986 | 0.194071 | 0.035023 | 0.004416 |
| pythia-160m | 4000 | 0.244895 | 0.211337 | 0.197781 | 0.033558 | 0.005325 |
| pythia-160m | 5000 | 0.251899 | 0.224959 | 0.203845 | 0.026940 | 0.007695 |
| pythia-160m | 8000 | 0.252800 | 0.225414 | 0.202217 | 0.027386 | 0.007960 |
| pythia-160m | 16000 | 0.263274 | 0.238366 | 0.218852 | 0.024908 | 0.005213 |
| pythia-160m | 32000 | 0.290614 | 0.272334 | 0.240631 | 0.018279 | 0.004819 |
| pythia-160m | 64000 | 0.319817 | 0.303260 | 0.271425 | 0.016557 | 0.013791 |
| pythia-160m | 143000 | 0.417242 | 0.404256 | 0.389715 | 0.012986 | 0.024309 |

### T1 late contrasts (143000 minus 64000)

| model | raw composition | baseline d1 | baseline d2 | additive gain |
|---|---|---|---|---|
| pythia-70m | +0.0260 [-0.0063, +0.0576]; p=0.1208 | +0.0352 [+0.0011, +0.0684]; p=0.0428 | +0.0106 [-0.0085, +0.0294]; p=0.2724 | -0.0092 [-0.0139, -0.0044]; p=0.0006 |
| pythia-160m | +0.0974 [+0.0547, +0.1385]; p<2e-4 | +0.1010 [+0.0585, +0.1416]; p<2e-4 | +0.1183 [+0.0782, +0.1564]; p<2e-4 | -0.0036 [-0.0068, -0.0003]; p=0.0312 |

## Scope and reproducibility

- Analysis status: **post_hoc exploratory**; seed 42; 10000 bootstrap resamples; 95% percentile intervals.
- Determinacy resamples the 91 held-out B concepts; fit_A resamples the 309 A concepts; T1 resamples the 262 evaluation chains. Resampling is paired across the two checkpoints.
- Intervals cover concept/chain sampling only. They do not cover training-seed variation, checkpoint-selection uncertainty, or post-143000 extrapolation.
- The 64000–143000 interval has no intermediate checkpoints. These results establish endpoint differences within the observed trajectory, not an asymptotic plateau or a stable final state.
- Full per-concept and per-chain values, all 18-point T1 trajectories, configuration, validation details, and frozen-source hashes are in `results/02_training_dynamics/module2_late_followup.json`.
