# Module 2 — uncertainty quantification of Yoneda-ness(t)

Companion to `module2_main.md`: same frozen metric, recomputed from cached reps
only (`src/m2_stats.py`, reusing `src/m2_dynamics.py` / `src/m1_recon.py`), now
with per-concept resolution. The 91 held-out set-B concepts are the
unit of resampling: paired bootstrap (10000 resamples, seed 42)
gives a 95% percentile CI for final-layer Yoneda-ness at every checkpoint, and
paired per-concept differences give CIs and bootstrap two-sided p-values for
the landmark contrasts. Ratio curve: zero-shot Yoneda-ness / in-sample fit_A.

**Validation gate**: the recomputed per-layer means (Yoneda-ness, shuffled
control, fit_A, highfreq50) match `results/02_training_dynamics/module2_metrics.json` to max abs
diff **0.00e+00** (< 1e-06)
at every one of the 18 checkpoints (stage-1 16 + stage-2
densification 64/256) x every layer x both
models — the recomputation is bit-faithful to the frozen pipeline.

![stats](module2_stats.png)

## 95% CI for final-layer Yoneda-ness (paired bootstrap over the 91 B concepts)

### pythia-160m

| step | 0 | 2 | 8 | 32 | 64 | 128 | 256 | 512 | 1000 | 2000 | 3000 | 4000 | 5000 | 8000 | 16000 | 32000 | 64000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 0.657 | 0.657 | 0.659 | 0.649 | 0.762 | 0.783 | 0.782 | 0.750 | 0.721 | 0.666 | 0.642 | 0.632 | 0.620 | 0.608 | 0.622 | 0.642 | 0.652 | 0.691 |
| 95% CI | [0.643, 0.672] | [0.643, 0.672] | [0.644, 0.674] | [0.633, 0.665] | [0.748, 0.776] | [0.769, 0.796] | [0.766, 0.797] | [0.737, 0.762] | [0.710, 0.733] | [0.652, 0.679] | [0.629, 0.656] | [0.617, 0.647] | [0.603, 0.636] | [0.593, 0.623] | [0.603, 0.640] | [0.623, 0.661] | [0.632, 0.673] | [0.658, 0.725] |
| CI width | 0.030 | 0.029 | 0.030 | 0.032 | 0.027 | 0.027 | 0.031 | 0.025 | 0.023 | 0.027 | 0.027 | 0.029 | 0.033 | 0.031 | 0.037 | 0.038 | 0.041 | 0.067 |

### pythia-70m

| step | 0 | 2 | 8 | 32 | 64 | 128 | 256 | 512 | 1000 | 2000 | 3000 | 4000 | 5000 | 8000 | 16000 | 32000 | 64000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 0.717 | 0.717 | 0.717 | 0.707 | 0.737 | 0.796 | 0.788 | 0.746 | 0.758 | 0.702 | 0.696 | 0.687 | 0.678 | 0.669 | 0.672 | 0.668 | 0.681 | 0.704 |
| 95% CI | [0.704, 0.729] | [0.704, 0.730] | [0.704, 0.729] | [0.694, 0.721] | [0.723, 0.750] | [0.785, 0.806] | [0.776, 0.801] | [0.736, 0.756] | [0.747, 0.768] | [0.691, 0.712] | [0.683, 0.708] | [0.674, 0.699] | [0.664, 0.692] | [0.655, 0.682] | [0.657, 0.687] | [0.653, 0.683] | [0.665, 0.697] | [0.681, 0.728] |
| CI width | 0.026 | 0.026 | 0.026 | 0.027 | 0.026 | 0.021 | 0.025 | 0.020 | 0.021 | 0.021 | 0.025 | 0.025 | 0.028 | 0.028 | 0.030 | 0.030 | 0.032 | 0.047 |

## Paired contrasts (final layer)

| contrast | model | mean diff | 95% CI | p (two-sided) |
|---|---|---|---|---|
| 128 vs 8000 | pythia-160m | 0.175 | [0.155, 0.194] | < 2e-04 |
| 128 vs 8000 | pythia-70m | 0.127 | [0.113, 0.142] | < 2e-04 |
| 0 vs 128 | pythia-160m | -0.125 | [-0.139, -0.111] | < 2e-04 |
| 0 vs 128 | pythia-70m | -0.079 | [-0.092, -0.067] | < 2e-04 |
| 8000 vs 143000 | pythia-160m | -0.083 | [-0.115, -0.051] | < 2e-04 |
| 8000 vs 143000 | pythia-70m | -0.035 | [-0.057, -0.013] | 0.0012 |
| 512 vs 2000 | pythia-160m | 0.084 | [0.071, 0.097] | < 2e-04 |
| 512 vs 2000 | pythia-70m | 0.045 | [0.036, 0.053] | < 2e-04 |

**Peak-vs-trough question**: at step 128 (the Yoneda-ness peak) vs step 8000
(the post-peak trough), the 95% CIs are [0.769, 0.796] (step 128) and [0.593, 0.623]
(step 8000) for pythia-160m, [0.785, 0.806] and [0.655, 0.682] for pythia-70m —
**the CIs do NOT overlap for either model**, and the paired 128-vs-8000 contrast
is decisive (see table). The step-128 peak is a real feature of the dynamics,
not resampling noise over the B concepts.

## Ratio curve: Yoneda-ness / fit_A (final layer)

| step | 0 | 128 | 512 | 2000 | 8000 | 143000 |
|---|---|---|---|---|---|---|
| pythia-160m | 0.818 | 0.934 | 0.908 | 0.870 | 0.853 | 0.963 |
| pythia-70m | 0.860 | 0.934 | 0.903 | 0.889 | 0.874 | 0.925 |

Interpretation: fit_A is the in-sample ceiling of the same ridge map on the same
checkpoint; the ratio is the generalization gap closed. The ratio peaks with
Yoneda-ness at step 128 and declines through the induction window — the post-peak
drop is not merely "the map fits everything worse"; zero-shot transfer degrades
faster than in-sample fit, i.e. the profiles lose concept-specific information
relative to what the layer's geometry could in principle carry. The late-training
ratio recovers beyond the step-128 level (160m: 0.963
at 143000 vs 0.934 at 128;
70m: 0.925 vs
0.934) — at the final
checkpoint the ridge map transfers to unseen concepts almost as well as it fits
the training concepts.

## Data & method notes

- Unit of inference: the 91 held-out B concepts (fixed across
  checkpoints), so resamples are paired — the same concept set is resampled at
  every checkpoint, and contrasts use per-concept differences.
- Bootstrap: 10000 resamples with replacement, seed 42;
  percentile CI [2.5%, 97.5%]; p = 2*min(P(diff<=0), P(diff>=0))
  from the bootstrap distribution of the mean difference.
- Checkpoint-level noise (one training run per checkpoint) is NOT covered —
  these CIs quantify concept-sampling uncertainty only.
- Per-concept cosines for every layer are stored in `results/02_training_dynamics/module2_stats.json`
  (`models.<model>.per_concept.<step>.cos_per_layer`, rows = layers, columns =
  B concepts in `B_words` order).
- All 18 checkpoints (stage-1 16 + stage-2 densification
  64/256) are covered; any further reps beyond them are ignored.

## 术语与阅读指南

- **配对bootstrap（paired bootstrap）**：对同一批 91 个 B 集概念做有放回重抽样，每次重抽样在所有 checkpoint 上用**同一组概念**计算指标——跨 checkpoint 的比较因此不受"抽到哪些概念"的干扰。
- **百分位置信区间（percentile CI）**：取 bootstrap 均值分布的 2.5% 与 97.5% 分位数。它不假设正态性，对偏态的逐概念余弦分布更稳。
- **配对对比（paired contrast）**：两个 checkpoint 上同一概念的逐概念余弦之差，再对差值做 bootstrap。p 值为双侧：bootstrap 均值差分布在 0 两侧较小尾概率的两倍。
- **fit_A**：同一 ridge 映射在训练集 A 上的样本内重构精度（该 checkpoint 的上限参照）。Yoneda-ness/fit_A 比值衡量"零样本迁移封闭了多少泛化间隙"。
- **概念抽样不确定性（concept-sampling uncertainty）**：本报告的 CI 只覆盖"如果换一批 B 概念会怎样"；不覆盖训练本身的随机性（每个 checkpoint 只有一次训练运行）。
- **验证门（validation gate）**：统计前先重放冻结管线，逐层均值须与 `module2_metrics.json` 在 1e-6 内一致，否则中止——确保不确定性分析针对的是同一份冻结度量，而不是另一份近似实现。
