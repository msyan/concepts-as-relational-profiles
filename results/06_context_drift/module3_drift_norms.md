# Module 3 — joint drift-norm readout across scales

Descriptive join of frozen `drift_norm_obs_median`, `drift_norm_pred_median`, and `magnitude_ratio_final_median` fields. No representations or metrics were recomputed. Like-for-like scale comparisons use only the five checkpoints shared by all three models.

## Observed drift norms at shared checkpoints

| step | 160M | 410M | 1B | strict 160M < 410M < 1B |
|---:|---:|---:|---:|---|
| 0 | 2.823087 | 2.499883 | 4.075392 | False |
| 128 | 4.425170 | 4.361664 | 6.652432 | False |
| 512 | 4.482438 | 5.308715 | 8.367779 | True |
| 2000 | 10.225618 | 10.068237 | 22.558908 | False |
| 143000 | 12.384704 | 20.262444 | 55.243256 | True |

## Predicted drift norms at shared checkpoints

| step | 160M | 410M | 1B |
|---:|---:|---:|---:|
| 0 | 0.898372 | 0.783174 | 0.803279 |
| 128 | 1.167467 | 0.983668 | 1.387630 |
| 512 | 1.451779 | 1.445588 | 2.661058 |
| 2000 | 2.659955 | 2.785853 | 5.026503 |
| 143000 | 2.949274 | 5.466382 | 13.701454 |

## Magnitude-ratio ranges over all available checkpoints

| model | available checkpoints | minimum | maximum |
|---|---:|---:|---:|
| pythia-160m | 5 | 3.084368 | 3.998210 |
| pythia-410m | 5 | 3.180947 | 4.299215 |
| pythia-1b | 18 | 3.193932 | 5.081305 |

## Verdict

- Strictly increasing 160M < 410M < 1B at every shared checkpoint: **False**.
- 1B has the largest observed drift norm at every shared checkpoint: **True**.
- The general phrase **'drift norms growing with scale' is not supported** across the observed trajectories: 160M slightly exceeds 410M at steps 0, 128, and 2000. A qualified statement may report that 1B has the largest observed norms at the shared checkpoints and that the final-checkpoint ordering is monotone, without generalizing either to a universal scale law.
- Frozen sources unchanged: **True**. SHA-256 values and every available per-checkpoint value are stored in `results/06_context_drift/module3_drift_norms.json`.
