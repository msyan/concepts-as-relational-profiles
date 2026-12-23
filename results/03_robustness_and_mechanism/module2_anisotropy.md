# Module 2c — anisotropy robustness of Yoneda-ness(t)

Companion to `module2_main.md` / `module2_stats.md` (`src/m2c_anisotropy.py`,
cached reps only — no model loading). Formalizes the ad-hoc analysis of
2026-09-24 (notes §9.4-C) into a reproducible pipeline product.

**Question.** Is the Yoneda-ness(t) main curve a reflection of representation
collapse / anisotropy?

**Causal-chain principle.** A confound test must measure the geometry the
metric actually consumes. Yoneda-ness is computed from concept/probe
representations (400 concepts + 136 mixed probes), so the reflection question
is tested on that cloud; the fixed-text collapse companion (100 sentences) is
a different population and can at most indicate the training regime. The
concept cloud's high baseline is partly an artifact of protocol B itself
(12 shared templates inflate the cone) — which is exactly what per-checkpoint
centering is designed to remove inside the metric.

![anisotropy](module2_anisotropy.png)

## Spearman correlations with final-layer Yoneda-ness (18 checkpoints, descriptive)

| series pair | pythia-160m | pythia-70m |
|---|---|---|
| Y × concept-cloud anisotropy (final layer) | **0.02** (p=0.932) | **-0.30** (p=0.226) |
| Y × profile dispersion (final layer) | **0.03** (p=0.893) | **0.03** (p=0.900) |
| Y × fixed-text collapse (layer-mean) | **-0.59** (p=0.009) | **-0.72** (p=0.001) |

## Key facts

- At the Yoneda-ness peak (step 128) the concept cloud is still ~92% collapsed
  (final-layer mean pairwise cos:
  **0.922** (160m) / **0.904** (70m)).
- The late-training Yoneda-ness recovery (8000→143000) happens while the concept cloud RE-collapses to **0.986** (160m) / **0.989** (70m).
- At the collapse peak (step 32) Yoneda-ness shows only a 0.008 dip (CI overlaps step 0 — not significant; see module2_stats.md).
- Step-0 cloud anisotropy: **0.542** (160m) / **0.464** (70m) — the protocol-B cone inflation is visible from the start.

## Conclusion

The main curve is NOT a reflection of anisotropy. The two objects also
diverge dynamically (concept cone: still 0.92 at step 128, 0.99 at 143000;
fixed texts: already loosened to 0.26 at 128, only 0.65 at 143000), so the
choice of test population materially changes the answer — testing the wrong
population would have been misleading. The moderate-to-strong negative
correlation on fixed-text sequences is an *ecological correlation* (both
processes respond to the same training regime), not a causal mediator of the
metric: if the metric were a mechanical reflection, the concept-cloud version
would have to correlate — it does not.

Limitation: 18-point non-stationary series; Spearman is descriptive evidence
only.

## Reproduction check (vs notes §9.4-C ad-hoc values, 2026-09-24)

| quantity | pythia-160m formalized / recorded | pythia-70m formalized / recorded |
|---|---|---|
| rho_cloud | 0.0217 / 0.0200 (OK) | -0.3003 / -0.3000 (OK) |
| rho_disp | 0.0341 / 0.0300 (OK) | 0.0320 / 0.0300 (OK) |
| rho_fixedtext | -0.5934 / -0.5900 (OK) | -0.7172 / -0.7200 (OK) |
| cloud@0 | 0.5418 / 0.5420 (OK) | 0.4635 / 0.4640 (OK) |
| cloud@128 | 0.9224 / 0.9220 (OK) | n/a |
| cloud@143000 | 0.9860 / 0.9860 (OK) | 0.9893 / 0.9890 (OK) |

Tolerances: |Δrho| ≤ 0.05, |Δcloud| ≤ 0.01. The ad-hoc script was never
committed; this module is now the canonical implementation.

## 术语与阅读指南

- **概念云各向异性（concept-cloud anisotropy）**：400 个概念的**原始**（未中心化）表示在某一层的两两余弦均值（去对角线）。度量实际消费的几何对象。
- **profile 离散度（profile dispersion）**：逐 checkpoint 中心化后的 profile 矩阵（400×136）全元素标准差——关系 profile 的数值伸展程度。
- **固定文本坍缩（fixed-text collapse）**：100 句固定文本的逐层两两余弦均值（伴随曲线，来自 `module2_companions.json`）——另一个总体，只指示训练 regime。
- **生态相关（ecological correlation）**：两条曲线因响应同一训练 regime 而表观联动，但无因果中介关系。
- **Spearman 相关**：秩相关，对单调但非线性的共变稳健；18 个 checkpoint、非平稳序列，仅作描述性证据。
- **复现核对（reproduction check）**：本固化实现与 2026-09-24 临时计算（未入库）的记录值并排对照，容差内视为复现。
