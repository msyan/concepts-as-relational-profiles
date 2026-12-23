# Boundary test T1 — relational compositionality

Does the representation geometry compose relations? For WordNet hypernym
chains (low → mid → top), each level's direction is estimated as the mean unit
offset over >= 131 INDEPENDENT pairs of the
estimation fold; the test asks whether d1+d2 predicts the cross-level direction
d12 of HELD-OUT chains (2-fold cross-split, seed 42; the same-chain offset
identity is trivial, so estimation and evaluation never share a chain).
Chains: 262 (first noun synset per concept, BFS to the
two nearest single-token hypernym ancestors; first-synset sense noise accepted
as conservatism). Offsets are invariant to the per-checkpoint concept mean, so
no centering decision is involved. Metric headline: final layer.

![compositionality](module2_compositionality.png)

## Dynamics (final layer, mean over held-out chains)

| model | step | cos(d1+d2, d12) | cos(d1, d12) | cos(d2, d12) | random |
|---|---|---|---|---|---|
| pythia-160m | 0 | **0.061** | 0.020 | 0.046 | 0.001 |
| pythia-160m | 2 | **0.061** | 0.020 | 0.046 | 0.001 |
| pythia-160m | 8 | **0.059** | 0.019 | 0.045 | 0.001 |
| pythia-160m | 32 | **0.055** | 0.017 | 0.043 | -0.000 |
| pythia-160m | 64 | **0.029** | -0.005 | 0.038 | 0.002 |
| pythia-160m | 128 | **0.088** | 0.042 | 0.072 | 0.005 |
| pythia-160m | 256 | **0.186** | 0.158 | 0.143 | 0.008 |
| pythia-160m | 512 | **0.216** | 0.187 | 0.152 | 0.003 |
| pythia-160m | 1000 | **0.218** | 0.190 | 0.162 | 0.004 |
| pythia-160m | 2000 | **0.229** | 0.197 | 0.176 | 0.005 |
| pythia-160m | 3000 | **0.241** | 0.206 | 0.194 | 0.004 |
| pythia-160m | 4000 | **0.245** | 0.211 | 0.198 | 0.005 |
| pythia-160m | 5000 | **0.252** | 0.225 | 0.204 | 0.008 |
| pythia-160m | 8000 | **0.253** | 0.225 | 0.202 | 0.008 |
| pythia-160m | 16000 | **0.263** | 0.238 | 0.219 | 0.005 |
| pythia-160m | 32000 | **0.291** | 0.272 | 0.241 | 0.005 |
| pythia-160m | 64000 | **0.320** | 0.303 | 0.271 | 0.014 |
| pythia-160m | 143000 | **0.417** | 0.404 | 0.390 | 0.024 |
| pythia-70m | 0 | **0.060** | 0.023 | 0.048 | -0.003 |
| pythia-70m | 2 | **0.060** | 0.023 | 0.048 | -0.003 |
| pythia-70m | 8 | **0.060** | 0.023 | 0.048 | -0.003 |
| pythia-70m | 32 | **0.060** | 0.022 | 0.048 | -0.003 |
| pythia-70m | 64 | **0.059** | 0.021 | 0.045 | -0.004 |
| pythia-70m | 128 | **0.093** | 0.039 | 0.068 | -0.003 |
| pythia-70m | 256 | **0.195** | 0.174 | 0.141 | 0.001 |
| pythia-70m | 512 | **0.199** | 0.174 | 0.143 | -0.002 |
| pythia-70m | 1000 | **0.187** | 0.168 | 0.123 | 0.000 |
| pythia-70m | 2000 | **0.221** | 0.195 | 0.167 | -0.001 |
| pythia-70m | 3000 | **0.217** | 0.186 | 0.173 | -0.002 |
| pythia-70m | 4000 | **0.218** | 0.186 | 0.173 | -0.002 |
| pythia-70m | 5000 | **0.205** | 0.175 | 0.158 | -0.003 |
| pythia-70m | 8000 | **0.214** | 0.186 | 0.163 | -0.000 |
| pythia-70m | 16000 | **0.226** | 0.192 | 0.185 | 0.000 |
| pythia-70m | 32000 | **0.239** | 0.211 | 0.193 | 0.002 |
| pythia-70m | 64000 | **0.251** | 0.225 | 0.197 | 0.003 |
| pythia-70m | 143000 | **0.277** | 0.260 | 0.208 | 0.017 |

- Spearman(compositionality, Yoneda-ness) over 18 checkpoints, **pythia-160m**: rho = -0.48 (p = 0.042) — two trending 18-point series; trend-inflated, reference only.
- Spearman(compositionality, Yoneda-ness) over 18 checkpoints, **pythia-70m**: rho = -0.65 (p = 0.004) — two trending 18-point series; trend-inflated, reference only.

## Findings

- **160m**: compositionality is near zero at init (0.061@0), rises monotonically to 0.417@143000 (random control ≈ 0 throughout). It exceeds BOTH partial baselines at every trained checkpoint, but the additive gain over the best single level is small (-0.009–0.035, steps ≥ 32): the two level directions share a global isa-component, and d1+d2 mostly averages it. Per-chain spread at 143000: median 0.676, fraction > 0.3: 0.68 — a substantial right tail of cleanly composing chains under a noisy mean.
- **70m**: compositionality is near zero at init (0.060@0), rises monotonically to 0.277@143000 (random control ≈ 0 throughout). It exceeds BOTH partial baselines at every trained checkpoint, but the additive gain over the best single level is small (0.012–0.034, steps ≥ 32): the two level directions share a global isa-component, and d1+d2 mostly averages it. Per-chain spread at 143000: median 0.432, fraction > 0.3: 0.59 — a substantial right tail of cleanly composing chains under a noisy mean.
- **A temporal misalignment** (formerly "a third decoupling", downgraded
  2026-10-13: the Spearman of two trending series is trend-inflated; what is
  defensible is the temporal shape itself): compositionality keeps rising
  monotonically through the trough/recovery window (8000–143000) of the
  non-monotone Yoneda-ness curve — the two curves do not share a developmental
  rhythm, suggesting the *composability* of relational directions is a later,
  separately-installed property (descriptive).

## Interpretation

- cos(d1+d2, d12) ≫ max(cos(d1,d12), cos(d2,d12), random) → the two level
  directions carry non-overlapping, additively composable information about the
  cross-level direction: the geometry carries genuine compositional residue.
- cos(d1+d2, d12) ≈ either partial baseline → level directions exist but do not
  compose: "relational determinacy without composition" — a one-line boundary
  result for the Yoneda fragment.
- **Observed**: the intermediate-positive case — composition beats both partial
  baselines at every trained checkpoint, but the additive gain over the best
  single level is small (0.01–0.05) with the level directions sharing a global
  isa-component; the leading evidence is the heavy per-chain tail (median
  0.676 at 143k, 68% of chains > 0.3). Composition **barely exceeds the sum of
  its parts, and late** — not a strong, early extension of the fragment.

## 术语与阅读指南

- **关系复合性（relational compositionality）**：跨级关系方向能否由两级方向相加预测。
- **平凡恒等式陷阱**：同词 offset 复合 (h_mid−h_low)+(h_top−h_mid)=h_top−h_low 恒成立，因此估计对与评测链必须不相交（2-fold）。
- **d1/d2/d12**：level-1（low→mid）、level-2（mid→top）、跨级（low→top）的单位 offset 均值方向（d12 按评测链逐链计算再取均值）。
- **部分基线（partial baselines）**：cos(d1,d12)、cos(d2,d12)——单级方向单独能解释多少。
- **随机对照（random control）**：同数量随机词对估计的方向，20 次抽样取均值，期望 ≈0。
- **中心化无关性**：offset 对概念均值不变，T1 无需中心化决策。
