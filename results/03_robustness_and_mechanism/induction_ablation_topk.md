# Top-k scan of induction-head ablation @ step 2000 (Q5)

Reviewer Q5 follow-up: the frozen causal test ablated only the top-10 induction
heads. This scan repeats the protocol at k = 1, 5, 30 (same checkpoint, same
layer-matched random controls, same paired bootstrap; frozen k=10 quoted for
reference). Baseline = cached module-2 reps, gated to module2_metrics.json.
Sanity: this script's k=10 head selection reproduces the frozen top-10 set.

![topk](induction_ablation_topk.png)

Baseline final-layer Yoneda-ness @ 2000: **0.6656**

| k | condition | mean | Δ vs baseline | 95% CI | p |
|---|---|---|---|---|---|
| 1 | ind_zero | 0.6665 | 0.0009 | [0.0005, 0.0013] | < 2e-4 |
| 1 | ind_mean | 0.6655 | -0.0001 | [-0.0004, 0.0002] | 0.6448 |
| 5 | ind_zero | 0.6647 | -0.0009 | [-0.0021, 0.0003] | 0.1528 |
| 5 | ind_mean | 0.6640 | -0.0016 | [-0.0026, -0.0006] | 0.0008 |
| 10 (frozen) | ind_zero | 0.6619 | -0.0036 | [-0.0055, -0.0018] | < 2e-4 |
| 10 (frozen) | ind_mean | 0.6623 | -0.0033 | [-0.0049, -0.0017] | < 2e-4 |
| 30 | ind_zero | 0.6479 | -0.0177 | [-0.0213, -0.0141] | < 2e-4 |
| 30 | ind_mean | 0.6582 | -0.0074 | [-0.0105, -0.0043] | < 2e-4 |

## Specificity (induction vs layer-matched random, same mode)

| k | mode | Δ (ind − rnd) | 95% CI | p |
|---|---|---|---|---|
| 1 | zero | 0.0010 | [0.0005, 0.0016] | 0.0004 |
| 1 | mean | -0.0006 | [-0.0010, -0.0002] | 0.0082 |
| 5 | zero | 0.0011 | [-0.0003, 0.0025] | 0.1262 |
| 5 | mean | -0.0018 | [-0.0030, -0.0006] | 0.0028 |
| 10 | zero | -0.0026 | [-0.0051, -0.0002] | 0.0364 |
| 10 | mean | -0.0047 | [-0.0066, -0.0029] | < 2e-4 |
| 30 | zero | -0.0128 | [-0.0172, -0.0086] | < 2e-4 |
| 30 | mean | -0.0082 | [-0.0115, -0.0048] | < 2e-4 |


## Reading guide

- The question (Q5): does the small specific effect found at k=10 (ablation
  LOWERS Yoneda-ness by ~0.004 at step 2000) concentrate in the top-1 head,
  or grow with k? And does the magnitude verdict (all effects ≤ 0.01 cos, an
  order of magnitude below the 0.175 mid-training decline) survive the scan?
- Random controls are layer-matched per k (same count per layer, seed 42);
  the k=30 random set can coincide with low-scoring induction-adjacent heads
  (31st+), shrinking the contrast — read ind-vs-rnd at k=30 with that caveat.
- Shuffled-profile controls per condition are in the json (`shuffled_final`).

## 术语与阅读指南

- **top-k 扫描**：归纳头消融强度按 k 扫描，检验冻结的 top-10 结论对小头子集选择的稳健性。
- **量级裁决（magnitude verdict）**：所有消融效应相对待解释动力学（降 0.175）的占比；≤0.01 即小一个数量级。
