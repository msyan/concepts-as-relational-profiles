# Module 3 (B+) — contextual drift x Yoneda Consistency

Question (consolidated review §12): does a context-induced representational
drift go in the direction predicted by the change of relational environment?
For each of 45 ambiguous words with two context families
(16 sentences each): h_A, h_B = family means (protocol B, centered per
checkpoint); φ_A, φ_B = profiles against the same mixed-136 probes; the shared
ridge R is trained ONLY on the neutral 400 concepts (split A) — never on
drifted representations. Headline: cos(Δh_obs, Δh_pred) with Δh_obs = h_B−h_A,
Δh_pred = R(φ_B)−R(φ_A). Behavioral readout: cosine of the two drifts after
the same-checkpoint unembedding (Δh·W_U). Model: pythia-410m; grid: 5
battery checkpoints x all layers (final layer headline).

![drift](module3_drift_410m.png)

## Headline dynamics (final layer, word-level mean over 45 words)

| step | cos(Δh_obs, Δh_pred) | 95% CI | behavioral cos | magnitude ratio (median [IQR]) | drift ‖Δh_obs‖ / ‖Δh_pred‖ (median) |
|---|---|---|---|---|---|
| 0 | **0.457** | [0.446, 0.468] | 0.458 | 3.18 [3.07, 3.36] | 2.5 / 0.8 |
| 128 | **0.695** | [0.672, 0.716] | 0.698 | 4.30 [3.70, 4.82] | 4.4 / 1.0 |
| 512 | **0.631** | [0.616, 0.646] | 0.792 | 3.67 [3.47, 4.12] | 5.3 / 1.4 |
| 2000 | **0.401** | [0.382, 0.421] | 0.577 | 4.20 [3.39, 4.54] | 10.1 / 2.8 |
| 143000 | **0.458** | [0.426, 0.489] | 0.477 | 3.52 [2.71, 4.66] | 20.3 / 5.5 |


## Five controls (final layer; word-level bootstrap, 10k resamples)

| step | control | mean | headline−control (CI lo) | p (one-sided) |
|---|---|---|---|---|
| 0 | splithalf_floor | 0.466 | -0.010 (-0.021) | 9.5e-01 |
| 0 | random_direction | 0.025 | 0.432 (0.421) | 0.0e+00 |
| 0 | control_words | 0.459 | -0.002 (-0.023) | 5.8e-01 |
| 0 | mismatched_dphi | -0.014 | 0.471 (0.438) | 0.0e+00 |
| 0 | shuffled_coords | 0.004 | 0.453 (0.442) | 0.0e+00 |
| 128 | splithalf_floor | 0.658 | 0.037 (0.015) | 6.0e-04 |
| 128 | random_direction | 0.025 | 0.670 (0.647) | 0.0e+00 |
| 128 | control_words | 0.637 | 0.058 (0.021) | 9.0e-04 |
| 128 | mismatched_dphi | -0.043 | 0.738 (0.645) | 0.0e+00 |
| 128 | shuffled_coords | 0.015 | 0.680 (0.656) | 0.0e+00 |
| 512 | splithalf_floor | 0.606 | 0.026 (0.011) | 3.0e-04 |
| 512 | random_direction | 0.025 | 0.606 (0.591) | 0.0e+00 |
| 512 | control_words | 0.625 | 0.006 (-0.021) | 3.4e-01 |
| 512 | mismatched_dphi | -0.041 | 0.672 (0.607) | 0.0e+00 |
| 512 | shuffled_coords | 0.026 | 0.605 (0.585) | 0.0e+00 |
| 2000 | splithalf_floor | 0.345 | 0.057 (0.039) | 0.0e+00 |
| 2000 | random_direction | 0.025 | 0.376 (0.357) | 0.0e+00 |
| 2000 | control_words | 0.363 | 0.038 (-0.002) | 3.0e-02 |
| 2000 | mismatched_dphi | -0.000 | 0.402 (0.362) | 0.0e+00 |
| 2000 | shuffled_coords | 0.027 | 0.375 (0.355) | 0.0e+00 |
| 143000 | splithalf_floor | 0.371 | 0.087 (0.057) | 0.0e+00 |
| 143000 | random_direction | 0.025 | 0.433 (0.402) | 0.0e+00 |
| 143000 | control_words | 0.318 | 0.140 (0.097) | 0.0e+00 |
| 143000 | mismatched_dphi | 0.031 | 0.427 (0.372) | 0.0e+00 |
| 143000 | shuffled_coords | 0.044 | 0.414 (0.386) | 0.0e+00 |


**Pre-registered criterion** (frozen before coding, review §12): at steps
128 and 143000, the headline CI
must sit significantly above ALL five controls (paired word-level bootstrap;
control 3 unpaired two-sample). **Verdict: @128 = True,
@143000 = True.** Five-checkpoint dynamics reported
descriptively; tracking the module-2 main curve was not required (either
outcome interpretable).

## Findings

- **Drift direction IS predicted; sense-specificity: the sense-specific separation holds at BOTH pre-registered checkpoints at this scale.** The
  headline is strongly positive at every checkpoint (0.40–0.69,
  tight CIs) and decisively beats the three must-fail leakage controls
  (random / mismatched / shuffled ≈ 0, p = 0 everywhere). Split-half floor
  beaten (CI lo > 0) at steps: 128, 512, 2000, 143000; control words beaten at: 128, 143000.
  **Pre-registered verdict: @128 = True, @143000 = True.**
- **Mechanistic reading**: the nonzero floor is the fingerprint of LOCAL
  LINEARITY of the h↔φ map — the neutrally-trained R tracks ANY small drift
  (sampling noise, surface context change, sense change) with comparable
  fidelity; the sense-specific margin over the floor is what training adds on
  top.
- **Dynamics** (descriptive; tracking the module-2 main curve was not
  required): headline peaks at 128 (0.695), bottoms at 2000
  (0.401), ends at 0.458@143000 — same
  rise/decline/recover shape as the Yoneda-ness curve.
- **Behavioral readout**: logit-space drift prediction starts at
  0.46, peaks at 0.792@512, ends at
  0.477@143000 (descriptive; no controls pre-registered on
  this readout).
- **Magnitude is under-predicted ~3.2–4.3x**:
  ‖Δh_obs‖/‖Δh_pred‖ medians — context moves the representation MORE than the
  same profile change moves neutral concepts (direction partly right,
  magnitude under-determined by the 136-probe profile).
- **Per-word heterogeneity @143000**: min 0.28 / median
  0.46 / max 0.67 over 45 words.
- **Pilot audit note**: the 30-minute pilot caught a template-convention bug
  (sentences written "The rough X of..." break the repo X-slot convention —
  the char span went off by one and the extracted position included the
  FOLLOWING token, inflating every readout). All 1728 templates were
  normalized to the frozen "wordX" convention and everything re-run; all
  numbers above are post-fix.

## Reading guide

- **cos(Δh_obs, Δh_pred)** (headline): does the observed drift direction match
  the direction predicted from the profile change through the neutrally-trained
  shared map? Word mean over 45 ambiguous words.
- **split-half floor**: same pipeline on 8/8 random splits WITHIN one family
  (no sense change). Nonzero floor = local linearity of the h↔φ map (any small
  representation drift is tracked by R); the headline must EXCEED it.
- **control words**: 12 non-ambiguous words across two neutral
  context families — real context change without sense change.
- **mismatched Δφ / shuffled coords / random direction**: leakage-style
  must-fail controls in the spirit of the frozen control ladder.
- **behavioral cos**: drifts projected by the same-checkpoint unembedding —
  the T2 directionality question absorbed as a behavioral readout.
- **magnitude ratio** ‖Δh_obs‖/‖Δh_pred‖: calibration of the predicted drift
  magnitude (1.0 = perfectly calibrated).

## 术语与阅读指南

- **语境漂移（contextual drift）**：同一歧义词在两族语境中的表示差 Δh_obs。
- **Yoneda Consistency**：观察漂移方向与 profile 差经共享映射预测方向的一致性。
- **语境内劈半底线（split-half floor）**：无语义变化时管线的噪声一致性地板。
- **行为读数（behavioral readout）**：漂移经 unembedding 投影后的 logits 余弦（T2 并入）。
