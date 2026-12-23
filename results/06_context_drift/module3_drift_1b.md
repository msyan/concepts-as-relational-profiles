# Module 3 (B+) — contextual drift x Yoneda Consistency

Question (consolidated review §12): does a context-induced representational
drift go in the direction predicted by the change of relational environment?
For each of 45 ambiguous words with two context families
(16 sentences each): h_A, h_B = family means (protocol B, centered per
checkpoint); φ_A, φ_B = profiles against the same mixed-136 probes; the shared
ridge R is trained ONLY on the neutral 400 concepts (split A) — never on
drifted representations. Headline: cos(Δh_obs, Δh_pred) with Δh_obs = h_B−h_A,
Δh_pred = R(φ_B)−R(φ_A). Behavioral readout: cosine of the two drifts after
the same-checkpoint unembedding (Δh·W_U). Model: pythia-1b; grid: 5
battery checkpoints x all layers (final layer headline).

![drift](module3_drift_1b.png)

## Headline dynamics (final layer, word-level mean over 45 words)

| step | cos(Δh_obs, Δh_pred) | 95% CI | behavioral cos | magnitude ratio (median [IQR]) | drift ‖Δh_obs‖ / ‖Δh_pred‖ (median) |
|---|---|---|---|---|---|
| 0 | **0.290** | [0.282, 0.297] | 0.291 | 4.93 [4.70, 5.39] | 4.1 / 0.8 |
| 2 | **0.290** | [0.282, 0.297] | 0.291 | 4.93 [4.70, 5.40] | 4.1 / 0.8 |
| 8 | **0.288** | [0.281, 0.296] | 0.289 | 4.95 [4.73, 5.15] | 4.0 / 0.8 |
| 32 | **0.346** | [0.330, 0.363] | 0.347 | 4.17 [3.50, 4.56] | 2.7 / 0.7 |
| 64 | **0.601** | [0.577, 0.625] | 0.600 | 3.19 [2.71, 3.79] | 4.7 / 1.5 |
| 128 | **0.625** | [0.600, 0.650] | 0.643 | 4.50 [3.96, 5.44] | 6.7 / 1.4 |
| 256 | **0.600** | [0.582, 0.619] | 0.747 | 3.88 [3.40, 4.23] | 7.6 / 2.0 |
| 512 | **0.556** | [0.537, 0.574] | 0.769 | 3.21 [2.96, 3.67] | 8.4 / 2.7 |
| 1000 | **0.409** | [0.392, 0.425] | 0.646 | 3.87 [3.52, 4.34] | 11.0 / 2.6 |
| 2000 | **0.333** | [0.312, 0.354] | 0.538 | 4.77 [3.69, 5.71] | 22.6 / 5.0 |
| 3000 | **0.310** | [0.288, 0.333] | 0.502 | 5.08 [3.80, 5.78] | 29.8 / 6.5 |
| 4000 | **0.344** | [0.318, 0.371] | 0.518 | 4.90 [3.69, 5.47] | 39.2 / 8.6 |
| 5000 | **0.340** | [0.313, 0.368] | 0.494 | 4.80 [3.92, 5.98] | 46.1 / 9.8 |
| 8000 | **0.340** | [0.314, 0.368] | 0.479 | 5.04 [3.49, 6.44] | 62.9 / 12.4 |
| 16000 | **0.359** | [0.328, 0.390] | 0.467 | 4.46 [3.29, 6.33] | 83.4 / 19.3 |
| 32000 | **0.389** | [0.356, 0.421] | 0.466 | 4.13 [3.21, 5.78] | 89.8 / 21.8 |
| 64000 | **0.411** | [0.379, 0.443] | 0.473 | 4.12 [3.33, 5.74] | 86.5 / 18.6 |
| 143000 | **0.451** | [0.417, 0.486] | 0.481 | 3.79 [3.08, 5.05] | 55.2 / 13.7 |


## Five controls (final layer; word-level bootstrap, 10k resamples)

| step | control | mean | headline−control (CI lo) | p (one-sided) |
|---|---|---|---|---|
| 0 | splithalf_floor | 0.281 | 0.009 (0.001) | 1.3e-02 |
| 0 | random_direction | 0.017 | 0.273 (0.265) | 0.0e+00 |
| 0 | control_words | 0.279 | 0.011 (0.000) | 2.5e-02 |
| 0 | mismatched_dphi | 0.000 | 0.289 (0.269) | 0.0e+00 |
| 0 | shuffled_coords | 0.002 | 0.288 (0.279) | 0.0e+00 |
| 2 | splithalf_floor | 0.282 | 0.008 (-0.000) | 2.6e-02 |
| 2 | random_direction | 0.018 | 0.272 (0.265) | 0.0e+00 |
| 2 | control_words | 0.279 | 0.011 (-0.000) | 2.5e-02 |
| 2 | mismatched_dphi | -0.003 | 0.293 (0.275) | 0.0e+00 |
| 2 | shuffled_coords | 0.003 | 0.287 (0.278) | 0.0e+00 |
| 8 | splithalf_floor | 0.281 | 0.008 (-0.000) | 3.0e-02 |
| 8 | random_direction | 0.018 | 0.271 (0.263) | 0.0e+00 |
| 8 | control_words | 0.280 | 0.009 (-0.002) | 5.6e-02 |
| 8 | mismatched_dphi | 0.019 | 0.270 (0.249) | 0.0e+00 |
| 8 | shuffled_coords | 0.004 | 0.284 (0.277) | 0.0e+00 |
| 32 | splithalf_floor | 0.314 | 0.032 (0.015) | 0.0e+00 |
| 32 | random_direction | 0.018 | 0.328 (0.312) | 0.0e+00 |
| 32 | control_words | 0.326 | 0.020 (-0.014) | 1.2e-01 |
| 32 | mismatched_dphi | 0.010 | 0.336 (0.290) | 0.0e+00 |
| 32 | shuffled_coords | 0.006 | 0.339 (0.323) | 0.0e+00 |
| 64 | splithalf_floor | 0.566 | 0.034 (0.010) | 3.1e-03 |
| 64 | random_direction | 0.018 | 0.583 (0.559) | 0.0e+00 |
| 64 | control_words | 0.559 | 0.042 (-0.025) | 1.0e-01 |
| 64 | mismatched_dphi | -0.037 | 0.638 (0.538) | 0.0e+00 |
| 64 | shuffled_coords | 0.007 | 0.593 (0.569) | 0.0e+00 |
| 128 | splithalf_floor | 0.587 | 0.038 (0.013) | 1.8e-03 |
| 128 | random_direction | 0.018 | 0.607 (0.583) | 0.0e+00 |
| 128 | control_words | 0.606 | 0.019 (-0.032) | 2.2e-01 |
| 128 | mismatched_dphi | -0.051 | 0.676 (0.581) | 0.0e+00 |
| 128 | shuffled_coords | 0.046 | 0.579 (0.553) | 0.0e+00 |
| 256 | splithalf_floor | 0.554 | 0.047 (0.026) | 0.0e+00 |
| 256 | random_direction | 0.018 | 0.583 (0.564) | 0.0e+00 |
| 256 | control_words | 0.563 | 0.037 (-0.018) | 9.1e-02 |
| 256 | mismatched_dphi | 0.043 | 0.557 (0.495) | 0.0e+00 |
| 256 | shuffled_coords | 0.026 | 0.575 (0.554) | 0.0e+00 |
| 512 | splithalf_floor | 0.481 | 0.075 (0.057) | 0.0e+00 |
| 512 | random_direction | 0.018 | 0.539 (0.520) | 0.0e+00 |
| 512 | control_words | 0.523 | 0.033 (-0.010) | 6.5e-02 |
| 512 | mismatched_dphi | 0.008 | 0.548 (0.492) | 0.0e+00 |
| 512 | shuffled_coords | 0.030 | 0.526 (0.506) | 0.0e+00 |
| 1000 | splithalf_floor | 0.372 | 0.036 (0.020) | 0.0e+00 |
| 1000 | random_direction | 0.018 | 0.391 (0.374) | 0.0e+00 |
| 1000 | control_words | 0.370 | 0.039 (0.001) | 2.1e-02 |
| 1000 | mismatched_dphi | 0.005 | 0.404 (0.368) | 0.0e+00 |
| 1000 | shuffled_coords | 0.029 | 0.380 (0.363) | 0.0e+00 |
| 2000 | splithalf_floor | 0.265 | 0.068 (0.048) | 0.0e+00 |
| 2000 | random_direction | 0.017 | 0.316 (0.295) | 0.0e+00 |
| 2000 | control_words | 0.282 | 0.051 (0.021) | 3.0e-04 |
| 2000 | mismatched_dphi | 0.008 | 0.325 (0.288) | 0.0e+00 |
| 2000 | shuffled_coords | 0.027 | 0.306 (0.286) | 0.0e+00 |
| 3000 | splithalf_floor | 0.263 | 0.047 (0.026) | 0.0e+00 |
| 3000 | random_direction | 0.018 | 0.292 (0.270) | 0.0e+00 |
| 3000 | control_words | 0.277 | 0.034 (0.001) | 2.1e-02 |
| 3000 | mismatched_dphi | 0.008 | 0.302 (0.266) | 0.0e+00 |
| 3000 | shuffled_coords | 0.024 | 0.286 (0.266) | 0.0e+00 |
| 4000 | splithalf_floor | 0.266 | 0.078 (0.052) | 0.0e+00 |
| 4000 | random_direction | 0.018 | 0.326 (0.299) | 0.0e+00 |
| 4000 | control_words | 0.273 | 0.071 (0.036) | 0.0e+00 |
| 4000 | mismatched_dphi | -0.007 | 0.351 (0.309) | 0.0e+00 |
| 4000 | shuffled_coords | 0.032 | 0.312 (0.288) | 0.0e+00 |
| 5000 | splithalf_floor | 0.266 | 0.074 (0.049) | 0.0e+00 |
| 5000 | random_direction | 0.018 | 0.323 (0.295) | 0.0e+00 |
| 5000 | control_words | 0.283 | 0.057 (0.011) | 8.4e-03 |
| 5000 | mismatched_dphi | -0.038 | 0.378 (0.319) | 0.0e+00 |
| 5000 | shuffled_coords | 0.035 | 0.305 (0.280) | 0.0e+00 |
| 8000 | splithalf_floor | 0.253 | 0.087 (0.062) | 0.0e+00 |
| 8000 | random_direction | 0.018 | 0.323 (0.296) | 0.0e+00 |
| 8000 | control_words | 0.246 | 0.094 (0.049) | 3.0e-04 |
| 8000 | mismatched_dphi | -0.010 | 0.350 (0.298) | 0.0e+00 |
| 8000 | shuffled_coords | 0.047 | 0.293 (0.272) | 0.0e+00 |
| 16000 | splithalf_floor | 0.260 | 0.099 (0.069) | 0.0e+00 |
| 16000 | random_direction | 0.018 | 0.341 (0.310) | 0.0e+00 |
| 16000 | control_words | 0.251 | 0.108 (0.058) | 0.0e+00 |
| 16000 | mismatched_dphi | 0.014 | 0.345 (0.286) | 0.0e+00 |
| 16000 | shuffled_coords | 0.044 | 0.315 (0.288) | 0.0e+00 |
| 32000 | splithalf_floor | 0.294 | 0.095 (0.063) | 0.0e+00 |
| 32000 | random_direction | 0.018 | 0.371 (0.338) | 0.0e+00 |
| 32000 | control_words | 0.257 | 0.131 (0.080) | 0.0e+00 |
| 32000 | mismatched_dphi | -0.030 | 0.419 (0.350) | 0.0e+00 |
| 32000 | shuffled_coords | 0.052 | 0.337 (0.309) | 0.0e+00 |
| 64000 | splithalf_floor | 0.313 | 0.098 (0.068) | 0.0e+00 |
| 64000 | random_direction | 0.018 | 0.393 (0.361) | 0.0e+00 |
| 64000 | control_words | 0.264 | 0.147 (0.100) | 0.0e+00 |
| 64000 | mismatched_dphi | -0.023 | 0.435 (0.362) | 0.0e+00 |
| 64000 | shuffled_coords | 0.058 | 0.353 (0.325) | 0.0e+00 |
| 143000 | splithalf_floor | 0.345 | 0.106 (0.073) | 0.0e+00 |
| 143000 | random_direction | 0.018 | 0.434 (0.400) | 0.0e+00 |
| 143000 | control_words | 0.284 | 0.167 (0.116) | 0.0e+00 |
| 143000 | mismatched_dphi | -0.010 | 0.461 (0.394) | 0.0e+00 |
| 143000 | shuffled_coords | 0.056 | 0.396 (0.365) | 0.0e+00 |


**Pre-registered criterion** (frozen before coding, review §12): at steps
128 and 143000, the headline CI
must sit significantly above ALL five controls (paired word-level bootstrap;
control 3 unpaired two-sample). **Verdict: @128 = False,
@143000 = True.** Five-checkpoint dynamics reported
descriptively; tracking the module-2 main curve was not required (either
outcome interpretable).

## Findings

- **Drift direction IS predicted; sense-specificity: the strong claim holds at one evaluation point only.** The
  headline is strongly positive at every checkpoint (0.29–0.62,
  tight CIs) and decisively beats the three must-fail leakage controls
  (random / mismatched / shuffled ≈ 0, p = 0 everywhere). Split-half floor
  beaten (CI lo > 0) at steps: 0, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, 143000; control words beaten at: 0, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, 143000.
  **Pre-registered verdict: @128 = False, @143000 = True.**
- **Mechanistic reading**: the nonzero floor is the fingerprint of LOCAL
  LINEARITY of the h↔φ map — the neutrally-trained R tracks ANY small drift
  (sampling noise, surface context change, sense change) with comparable
  fidelity; the sense-specific margin over the floor is what training adds on
  top.
- **Dynamics** (descriptive; tracking the module-2 main curve was not
  required): headline peaks at 128 (0.625), bottoms at 8
  (0.288), ends at 0.451@143000 — same
  rise/decline/recover shape as the Yoneda-ness curve.
- **Behavioral readout**: logit-space drift prediction starts at
  0.29, peaks at 0.769@512, ends at
  0.481@143000 (descriptive; no controls pre-registered on
  this readout).
- **Magnitude is under-predicted ~3.2–5.1x**:
  ‖Δh_obs‖/‖Δh_pred‖ medians — context moves the representation MORE than the
  same profile change moves neutral concepts (direction partly right,
  magnitude under-determined by the 136-probe profile).
- **Per-word heterogeneity @143000**: min 0.20 / median
  0.46 / max 0.70 over 45 words.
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
