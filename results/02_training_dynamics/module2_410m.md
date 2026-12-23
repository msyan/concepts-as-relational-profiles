# Module 2 at pythia-410m — appendix-level third scale

Question (review §13-3, M3 mitigation): does the module-2 developmental
picture survive a third scale? Same frozen protocol, same frozen functions
(`src/m2_stats.recompute_checkpoint` on cached reps; 160m/70m numbers quoted
unchanged from `results/02_training_dynamics/module2_stats.json`). Model: pythia-410m (24 layers,
d=1024), all 18 checkpoints.

![410m](module2_410m.png)

## Final-layer Yoneda-ness(t) across scales (mean; 410m with 95% CI)

| step | 0 | 128 | 512 | 2000 | 8000 | 143000 |

|---|---|---|---|---|---|---|
| pythia-70m | 0.717 | 0.796 | 0.746 | 0.702 | 0.669 | 0.704 |
| pythia-160m | 0.657 | 0.783 | 0.750 | 0.666 | 0.608 | 0.691 |
| pythia-410m | 0.629 | 0.777 | 0.821 | 0.651 | 0.563 | 0.598 |

### pythia-410m full grid (95% paired-bootstrap CI, n_B=91)

| step | 0 | 2 | 8 | 32 | 64 | 128 | 256 | 512 | 1000 | 2000 | 3000 | 4000 | 5000 | 8000 | 16000 | 32000 | 64000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | 0.629 | 0.629 | 0.627 | 0.673 | 0.788 | 0.777 | 0.823 | 0.821 | 0.741 | 0.651 | 0.613 | 0.596 | 0.587 | 0.563 | 0.562 | 0.565 | 0.578 | 0.598 |
| 95% CI | [0.611, 0.647] | [0.611, 0.647] | [0.610, 0.645] | [0.653, 0.692] | [0.773, 0.802] | [0.762, 0.791] | [0.809, 0.837] | [0.810, 0.833] | [0.730, 0.751] | [0.637, 0.665] | [0.600, 0.627] | [0.580, 0.611] | [0.571, 0.602] | [0.548, 0.578] | [0.547, 0.577] | [0.549, 0.581] | [0.561, 0.595] | [0.582, 0.615] |
| ratio Y/fit_A | 0.796 | 0.796 | 0.794 | 0.855 | 0.940 | 0.928 | 0.959 | 0.949 | 0.910 | 0.869 | 0.859 | 0.855 | 0.847 | 0.833 | 0.839 | 0.852 | 0.868 | 0.887 |

## Paired contrasts (410m, final layer)

| contrast | mean diff | 95% CI | p (two-sided) |
|---|---|---|---|
| 128 vs 8000 | 0.214 | [0.196, 0.230] | < 2e-4 |
| 0 vs 128 | -0.148 | [-0.162, -0.134] | < 2e-4 |
| 8000 vs 143000 | -0.035 | [-0.048, -0.023] | < 2e-4 |
| 512 vs 2000 | 0.170 | [0.156, 0.184] | < 2e-4 |

## Cross-scale comparison

| model | peak step (Y) | trough step/mean (Y, late) | elbow (changepoint) | induction peak step | ratio@128 | ratio@143k |
|---|---|---|---|---|---|---|
| pythia-70m | 128 | 32000 / 0.668 | 2000 | 5000 | 0.93 | 0.93 |
| pythia-160m | 128 | 8000 / 0.608 | 2000 | 3000 | 0.93 | 0.96 |
| pythia-410m | 256 | 16000 / 0.562 | 2000 | 32000 | 0.93 | 0.89 |


## Findings

- **The non-monotone developmental shape is scale-robust.** pythia-410m
  reproduces the module-2 shape: plateau at init (0.63) → peak 0.823@256
  (before the induction phase change) → decline THROUGH the induction window
  (0.821@512 → 0.651@2000) → broad trough 0.562–0.563 @8000–16000 → partial
  late recovery 0.598@143000. All four landmark contrasts p < 2e-4; the
  128-vs-8000 CIs do not overlap ([0.762,0.791] vs [0.548,0.578]).
- **Scale-invariant installation window**: the two-segment changepoint elbow
  sits at step 2000 at ALL three scales (70m/160m/410m).
- **Trough deepens with scale**: peak→trough drop = 0.13 (70m) → 0.175 (160m)
  → 0.26 (410m); the trough also sits lowest in absolute terms at 410m
  (0.562 vs 0.608/0.668).
- **Trough co-varies with the induction trajectory across scale**: at all
  three scales the Yoneda-ness decline falls inside/right after the induction
  phase-change window (onset 512–1000 everywhere); the induction plateau
  holds at 143k for 160m/410m while 70m decays late (0.96→0.40→0.57) — the
  70m late induction decay (C14) is NOT shared at 410m (stays ≈0.97),
  confirming it as a small-model transient.
- **Late recovery does NOT strengthen with scale**: ratio@143k = 0.93 (70m),
  0.96 (160m), 0.89 (410m) vs ratio@128 ≈ 0.93 at all scales — at 410m the
  universality gap is LESS closed at the end of training than at its own
  peak. The "low-dimensional highly-universal relational core" reading gets
  no extra support from scale; the dual reading (crystallization vs
  degenerate low-rank ease) stays open.
- Appendix scope: one training run per checkpoint; 410m uses the same frozen
  vocab/protocol/pipeline code as 160m/70m (metrics merged into
  `module2_metrics.json`; frozen 160m/70m artifacts untouched).

## 术语与阅读指南

- **第三 scale（附录级）**：在 70m/160m 之外验证主曲线形态的 scale 稳健性；不改变、不重算任何冻结产物，160m/70m 数值一律引用冻结文件。
- **谷与 induction 轨迹共变**：若三个 scale 的 Yoneda-ness 谷都落在各自的 induction 相变窗口内，"窗口内下降"是 scale 稳健的发育事实。
- **末段回升随 scale**：ratio@143k 相对 ratio@128 的超出量跨 scale 比较——"低维高普适关系核"是否随规模增强。
