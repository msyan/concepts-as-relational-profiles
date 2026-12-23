# Induction-head ablation — causal test of the layer-localized reorganization

Pythia-160m, steps 2000 (mid-decline through the induction window) and 143000
(post-recovery). Top-10 induction heads (per-head scores from the frozen pilot
pipeline at the same checkpoint) are zero- and mean-ablated via
`blocks.l.attn.hook_z`; final-layer Yoneda-ness is re-measured under the frozen
protocol. Controls: layer-matched random non-induction heads (same count per
layer, seed 42) and shuffled profiles per condition. Baseline = cached module-2
reps, gated to `module2_metrics.json` (< 1e-6). Statistics: paired bootstrap
95% CI and paired contrasts over the 91 B concepts (10k resamples, seed 42).

![ablation](induction_ablation.png)

## Heads ablated


- **step 2000** induction top-10: L4H6 (0.96), L4H10 (0.95), L4H11 (0.88), L4H8 (0.64), L5H6 (0.48), L5H0 (0.40), L5H10 (0.23), L6H6 (0.11), L5H9 (0.10), L5H5 (0.09)
  layer-matched random control: L4H3, L4H0, L4H7, L4H4, L5H3, L5H1, L5H7, L5H11, L5H4, L6H5
- **step 143000** induction top-10: L4H6 (0.94), L8H2 (0.90), L4H10 (0.78), L5H0 (0.76), L4H8 (0.73), L5H6 (0.73), L9H8 (0.67), L8H8 (0.59), L9H9 (0.59), L4H11 (0.57)
  layer-matched random control: L4H3, L4H0, L4H7, L4H4, L5H3, L5H8, L8H5, L8H11, L9H6, L9H7

## Results (final layer)

| step | condition | mean | 95% CI | vs baseline Δ (p) |
|---|---|---|---|---|
| 2000 | baseline | 0.666 | [0.652, 0.679] | — |
| 2000 | ind_zero | 0.662 | [0.648, 0.676] | -0.004 (p < 2e-04) |
| 2000 | ind_mean | 0.662 | [0.648, 0.676] | -0.003 (p < 2e-04) |
| 2000 | rnd_zero | 0.665 | [0.651, 0.678] | -0.001 (p 0.1002) |
| 2000 | rnd_mean | 0.667 | [0.653, 0.681] | 0.001 (p 0.0002) |
| 143000 | baseline | 0.691 | [0.657, 0.725] | — |
| 143000 | ind_zero | 0.696 | [0.664, 0.728] | 0.005 (p 0.5356) |
| 143000 | ind_mean | 0.693 | [0.660, 0.727] | 0.002 (p 0.0772) |
| 143000 | rnd_zero | 0.685 | [0.651, 0.719] | -0.006 (p 0.0376) |
| 143000 | rnd_mean | 0.693 | [0.659, 0.727] | 0.002 (p 0.1870) |

- step 2000, ind_zero vs rnd_zero: Δ = -0.003, 95% CI [-0.005, -0.000], p 0.0364
- step 2000, ind_mean vs rnd_mean: Δ = -0.005, 95% CI [-0.007, -0.003], p < 2e-04
- step 143000, ind_zero vs rnd_zero: Δ = 0.011, 95% CI [-0.004, 0.026], p 0.1542
- step 143000, ind_mean vs rnd_mean: Δ = -0.000, 95% CI [-0.003, 0.003], p 0.8938


## Preregistered readings (interim report §11-4)

- step 2000: ablation partially RESTORES Yoneda-ness → the induction circuit
  causally suppresses final-layer relational reconstructibility during
  installation (reorganization = cost paid at the final layer).
- step 143000: rebound = reorganization-as-cost persists; further drop =
  integration (circuit woven into the representation).
- null does NOT refute (reorganization may live upstream of the circuit);
  any positive reading requires the matched random control to be smaller.
- shuffled profiles must stay ~0 in every condition (metric validity).

## Observed reading (2026-10-09)

- **Step 2000**: ablating the top-10 induction heads slightly LOWERS
  final-layer Yoneda-ness (zero −0.004, mean −0.003; both p < 2e-4), and the
  drop is larger than under the layer-matched random control (zero:
  Δ = −0.003, p = 0.036; mean: Δ = −0.005, p < 2e-4). The preregistered
  "rebound" prediction is NOT supported — if anything, induction heads make a
  small positive contribution to final-layer relational determinacy during
  installation.
- **Step 143000**: no significant differential effect (ind_zero vs rnd_zero
  +0.011, p = 0.15; mean-ablation Δ ≈ 0, p = 0.89).
- **Magnitude verdict**: every ablation effect is ≤ 0.01 cos — an order of
  magnitude below the dynamics to be explained (mid-training decline 0.175,
  late recovery 0.08). The top-10 induction heads are NOT the causal driver of
  the final-layer Yoneda-ness trajectory: the layer-localized reorganization
  lives upstream of the named circuit or is distributed across many heads.
  This is the anticipated "null does not refute" case; the causal upgrade of
  the reorganization claim remains open (candidates: induction-adjacent heads
  beyond top-10, MLP layers, or distributed ablations).
- Shuffled controls stayed ≤ 0.16 in absolute value in all conditions —
  metric validity preserved under ablation.

## 术语与阅读指南

- **zero/mean ablation**：将指定 attention head 的 hook_z 输出置零 / 替换为其在协议B语料上的均值（分布匹配）。
- **层匹配随机对照（layer-matched random control）**：同层、同数量的非 induction head；特异性因果声明要求 induction 组效应显著更大。
- **配对对比（paired contrast）**：同一 B 概念集上两条件的逐概念余弦之差做 bootstrap（10k，seed 42）。
- **top-k induction heads**：来自 pilot 管线（重复随机序列协议）在同一 checkpoint 的逐头分数冻结值（module2_companions.json）。
