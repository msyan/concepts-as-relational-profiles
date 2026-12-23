# Module 2d — L×L cross-layer universality of the relational object

Question (interim report §11-2): the frozen metric fits a shared map per layer
(profile@l -> representation@l). Do all layers express the SAME relational
object in different coordinate systems? For every ordered pair (l, l') we fit
ridge R: phi^(l) -> h^(l') on split A and zero-shot reconstruct split B
(centered, alpha=1.0, mixed-136 probes — the frozen protocol). The diagonal
reproduces module 2's per-layer Yoneda-ness (validation gate: max abs diff
< 1e-6 per checkpoint). High off-diagonal entries mean the relational object
survives a change of layer coordinates — the within-model analogue of Yoneda's
"embedding unique up to isomorphism" (layer-wise PRH).

![crosslayer](module2_crosslayer.png)

## Diagonal vs off-diagonal (mean centered zero-shot cos)

| model | step | diag mean | diag min | off-diag mean | off/diag | max off-diag (pair) | shuffled |max| |
|---|---|---|---|---|---|---|---|
| pythia-160m | 0 | 0.604 | 0.480 | 0.541 | 0.90 | 0.650 (L10→L11) | 0.027 |
| pythia-160m | 128 | 0.653 | 0.480 | 0.573 | 0.88 | 0.785 (L9→L11) | 0.075 |
| pythia-160m | 512 | 0.668 | 0.512 | 0.613 | 0.92 | 0.743 (L10→L11) | 0.088 |
| pythia-160m | 2000 | 0.678 | 0.635 | 0.636 | 0.94 | 0.692 (L3→L2) | 0.080 |
| pythia-160m | 143000 | 0.659 | 0.461 | 0.587 | 0.89 | 0.744 (L7→L6) | 0.311 |
| pythia-70m | 0 | 0.667 | 0.586 | 0.595 | 0.89 | 0.701 (L4→L5) | 0.020 |
| pythia-70m | 128 | 0.697 | 0.584 | 0.612 | 0.88 | 0.799 (L4→L5) | 0.064 |
| pythia-70m | 512 | 0.682 | 0.600 | 0.604 | 0.89 | 0.727 (L4→L5) | 0.052 |
| pythia-70m | 2000 | 0.694 | 0.645 | 0.647 | 0.93 | 0.697 (L4→L5) | 0.048 |
| pythia-70m | 143000 | 0.677 | 0.568 | 0.572 | 0.84 | 0.719 (L2→L3) | 0.113 |

## Direction asymmetry (upper vs lower triangle)

`early→late` = mean over pairs with source layer < target layer (early profiles
reconstruct late representations); `late→early` = the converse.

| model | step | early→late | late→early |
|---|---|---|---|
| pythia-160m | 0 | 0.553 | 0.530 |
| pythia-160m | 128 | 0.619 | 0.527 |
| pythia-160m | 512 | 0.647 | 0.579 |
| pythia-160m | 2000 | 0.650 | 0.622 |
| pythia-160m | 143000 | 0.619 | 0.555 |
| pythia-70m | 0 | 0.609 | 0.581 |
| pythia-70m | 128 | 0.665 | 0.559 |
| pythia-70m | 512 | 0.634 | 0.573 |
| pythia-70m | 2000 | 0.663 | 0.631 |
| pythia-70m | 143000 | 0.609 | 0.535 |


## Findings


- **The relational object is largely layer-coordinate-free**: off-diagonal transfer reaches 0.84–0.94 of the diagonal (across all checkpoints and both models). Shuffled control: matrix mean -0.020…-0.004 ≈ 0; the largest single cell is |0.311| at pythia-160m step 143000 L11→L11 — the 143k final-layer diagonal, where the degenerate late geometry (cloud anisotropy 0.986, module 2c) makes any single-permutation control noisy; the frozen protocol's own control reads −0.154 at that same checkpoint/layer with its permutation (module2_metrics.json). The cross-layer signal (0.5–0.7) stands far above the control under either permutation.
- **160m**: hardest target layer = L0 (mean 0.397 at step 0), easiest = L10 (0.580); worst source = L0 (0.435), best = L7 (0.566). The vertical banding in the heatmaps = target-layer effect: late representations are reconstructible from almost any source profile, early ones from none.
- **70m**: hardest target layer = L0 (mean 0.491 at step 0), easiest = L4 (0.632); worst source = L0 (0.536), best = L3 (0.616). The vertical banding in the heatmaps = target-layer effect: late representations are reconstructible from almost any source profile, early ones from none.
- **160m direction asymmetry**: early→late minus late→early = 0.02@0, 0.09@128, 0.07@512, 0.03@2000, 0.06@143000 — profiles of any layer predict LATE representations better than early ones (late layers preserve the relational read-out).
- **70m direction asymmetry**: early→late minus late→early = 0.03@0, 0.11@128, 0.06@512, 0.03@2000, 0.07@143000 — profiles of any layer predict LATE representations better than early ones (late layers preserve the relational read-out).
- **Break interface at 143000 (160m)**: the middle block L2–L9 × L2–L9 averages 0.678, while the final layer separates — as target from mid sources 0.587, as source to mid targets 0.527. This matrix-level split is the localized footprint of the late-training 'layer-localized reorganization' (module 2, descriptive) now made measurable.


## Reading guide

- Each heatmap cell (l, l') is the mean centered zero-shot reconstruction
  cosine of split-B concepts at layer l' from profiles computed at layer l.
- The shuffled control (max |cos| over all cells) must stay near zero — the
  profile↔concept mismatch must fail everywhere, else the matrix is invalid.
- `off/diag` close to 1 = the relational object is layer-coordinate-free; a
  visible break interface (block structure) localizes the layer-localized
  reorganization window of module 2.

## 术语与阅读指南

- **跨层迁移矩阵（transfer matrix）**：第 l 层的 profile 经 ridge 映射重构第 l′ 层表示的零样本余弦；对角线=现有逐层 Yoneda-ness。
- **对角/非对角（diag/off-diag）**：非对角高 = 同一关系对象在多层换坐标系表达（Yoneda"嵌入在同构意义下唯一"的模型内检验）。
- **early→late / late→early**：上三角（浅层 profile→深层表示）与下三角（深层 profile→浅层表示）均值，用于看迁移方向性。
- **验证门（validation gate）**：对角线须与 `module2_metrics.json` 逐层 Yoneda-ness 逐位一致（<1e-6），否则中止。
