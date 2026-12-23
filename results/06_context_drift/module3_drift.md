# Module 3 (B+) — contextual drift x Yoneda Consistency

Question (consolidated review §12): does a context-induced representational
drift go in the direction predicted by the change of relational environment?
For each of 45 ambiguous words with two context families
(16 sentences each): h_A, h_B = family means (protocol B, centered per
checkpoint); φ_A, φ_B = profiles against the same mixed-136 probes; the shared
ridge R is trained ONLY on the neutral 400 concepts (split A) — never on
drifted representations. Headline: cos(Δh_obs, Δh_pred) with Δh_obs = h_B−h_A,
Δh_pred = R(φ_B)−R(φ_A). Behavioral readout: cosine of the two drifts after
the same-checkpoint unembedding (Δh·W_U). Model: pythia-160m; grid: 5
battery checkpoints x all layers (final layer headline).

![drift](module3_drift.png)

## Headline dynamics (final layer, word-level mean over 45 words)

| step | cos(Δh_obs, Δh_pred) | 95% CI | behavioral cos | magnitude ratio (median [IQR]) | drift ‖Δh_obs‖ / ‖Δh_pred‖ (median) |
|---|---|---|---|---|---|
| 0 | **0.478** | [0.466, 0.488] | 0.479 | 3.08 [2.91, 3.31] | 2.8 / 0.9 |
| 128 | **0.708** | [0.689, 0.727] | 0.723 | 3.82 [3.19, 4.36] | 4.4 / 1.2 |
| 512 | **0.591** | [0.573, 0.609] | 0.782 | 3.24 [2.90, 3.67] | 4.5 / 1.5 |
| 2000 | **0.406** | [0.384, 0.429] | 0.588 | 4.00 [3.36, 4.37] | 10.2 / 2.7 |
| 143000 | **0.626** | [0.559, 0.691] | 0.899 | 3.78 [2.44, 8.29] | 12.4 / 2.9 |


## Five controls (final layer; word-level bootstrap, 10k resamples)

| step | control | mean | headline−control (CI lo) | p (one-sided) |
|---|---|---|---|---|
| 0 | splithalf_floor | 0.483 | -0.006 (-0.018) | 8.3e-01 |
| 0 | random_direction | 0.029 | 0.449 (0.437) | 0.0e+00 |
| 0 | control_words | 0.494 | -0.017 (-0.037) | 9.6e-01 |
| 0 | mismatched_dphi | -0.005 | 0.483 (0.451) | 0.0e+00 |
| 0 | shuffled_coords | 0.007 | 0.471 (0.458) | 0.0e+00 |
| 128 | splithalf_floor | 0.700 | 0.009 (-0.006) | 1.3e-01 |
| 128 | random_direction | 0.029 | 0.679 (0.660) | 0.0e+00 |
| 128 | control_words | 0.715 | -0.007 (-0.048) | 6.2e-01 |
| 128 | mismatched_dphi | -0.007 | 0.715 (0.622) | 0.0e+00 |
| 128 | shuffled_coords | 0.018 | 0.690 (0.669) | 0.0e+00 |
| 512 | splithalf_floor | 0.545 | 0.045 (0.029) | 0.0e+00 |
| 512 | random_direction | 0.029 | 0.562 (0.544) | 0.0e+00 |
| 512 | control_words | 0.559 | 0.032 (-0.012) | 7.6e-02 |
| 512 | mismatched_dphi | 0.039 | 0.552 (0.498) | 0.0e+00 |
| 512 | shuffled_coords | 0.017 | 0.574 (0.556) | 0.0e+00 |
| 2000 | splithalf_floor | 0.361 | 0.045 (0.024) | 0.0e+00 |
| 2000 | random_direction | 0.029 | 0.377 (0.355) | 0.0e+00 |
| 2000 | control_words | 0.371 | 0.036 (-0.003) | 3.5e-02 |
| 2000 | mismatched_dphi | -0.010 | 0.416 (0.378) | 0.0e+00 |
| 2000 | shuffled_coords | 0.016 | 0.390 (0.366) | 0.0e+00 |
| 143000 | splithalf_floor | 0.526 | 0.099 (0.036) | 1.1e-03 |
| 143000 | random_direction | 0.029 | 0.597 (0.529) | 0.0e+00 |
| 143000 | control_words | 0.553 | 0.073 (-0.040) | 1.1e-01 |
| 143000 | mismatched_dphi | -0.008 | 0.634 (0.467) | 0.0e+00 |
| 143000 | shuffled_coords | 0.079 | 0.547 (0.492) | 0.0e+00 |


**Pre-registered criterion** (frozen before coding, review §12): at steps
128 and 143000, the headline CI
must sit significantly above ALL five controls (paired word-level bootstrap;
control 3 unpaired two-sample). **Verdict: @128 = False,
@143000 = False.** Five-checkpoint dynamics reported
descriptively; tracking the module-2 main curve was not required (either
outcome interpretable).

## Findings

- **Drift direction IS predicted; sense-specificity: the strong claim FAILS at both evaluation points: prediction is real but not sense-specific.** The
  headline is strongly positive at every checkpoint (0.41–0.71,
  tight CIs) and decisively beats the three must-fail leakage controls
  (random / mismatched / shuffled ≈ 0, p = 0 everywhere). Split-half floor
  beaten (CI lo > 0) at steps: 512, 2000, 143000; control words beaten at: nowhere.
  **Pre-registered verdict: @128 = False, @143000 = False.**
- **Mechanistic reading**: the nonzero floor is the fingerprint of LOCAL
  LINEARITY of the h↔φ map — the neutrally-trained R tracks ANY small drift
  (sampling noise, surface context change, sense change) with comparable
  fidelity; the sense-specific margin over the floor is what training adds on
  top.
- **Dynamics** (descriptive; tracking the module-2 main curve was not
  required): headline peaks at 128 (0.708), bottoms at 2000
  (0.406), ends at 0.626@143000 — same
  rise/decline/recover shape as the Yoneda-ness curve.
- **Behavioral readout**: logit-space drift prediction starts at
  0.48, peaks at 0.899@143000, ends at
  0.899@143000 (descriptive; no controls pre-registered on
  this readout).
- **Magnitude is under-predicted ~3.1–4.0x**:
  ‖Δh_obs‖/‖Δh_pred‖ medians — context moves the representation MORE than the
  same profile change moves neutral concepts (direction partly right,
  magnitude under-determined by the 136-probe profile).
- **Per-word heterogeneity @143000**: min 0.22 / median
  0.60 / max 0.94 over 45 words.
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


## Replication at pythia-410m (2026-10-16)

Same frozen vocab/pipeline, model swapped to pythia-410m (24 layers, d=1024);
full detail in `module3_drift_410m.{json,md,png}`. **The pre-registered
criterion PASSES at both evaluation points at this scale** (@128 and @143000:
True) — the sense-specific separation that failed at 160m emerges with scale.

| step | headline [95% CI] | split-half floor (p) | control words (p) | behavioral |
|---|---|---|---|---|
| 0 | 0.457 [0.446, 0.468] | 0.466 (p=9e-01) | 0.459 (p=6e-01) | 0.458 |
| 128 | 0.695 [0.672, 0.716] | 0.658 (p=6e-04) | 0.637 (p=9e-04) | 0.698 |
| 512 | 0.631 [0.616, 0.646] | 0.606 (p=3e-04) | 0.625 (p=3e-01) | 0.792 |
| 2000 | 0.401 [0.382, 0.421] | 0.345 (p=0e+00) | 0.363 (p=3e-02) | 0.577 |
| 143000 | 0.458 [0.426, 0.489] | 0.371 (p=0e+00) | 0.318 (p=0e+00) | 0.477 |

- Floor beaten at every trained checkpoint (128/512/2000/143k, CI lo > 0);
  control words beaten at 128 and 143k. At 160m the floor/control-word
  separation was absent at 0/128 and only partial late — **sense-specificity
  strengthens with scale**.
- Dynamics shape unchanged (peak 128 → trough 2000 → partial recovery),
  tracking the module-2 main curve as at 160m.
- Caveat: the 410m behavioral readout does NOT keep rising (0.46 → 0.79@512 →
  0.48@143k), unlike the 160m late rise (0.90@143k) — the late logit-space
  alignment is scale-fragile; descriptive, no controls.
- Drift magnitude grows with scale (‖Δh_obs‖ median 20.3@143k vs 12.4 at
  160m) while predicted magnitude stays small — under-prediction persists.