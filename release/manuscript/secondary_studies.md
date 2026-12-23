## Appendix A. Secondary Studies

This appendix preserves the four secondary suites without giving them equal evidential weight with the central static and developmental measurements. “Pre-specified” means internally frozen before the corresponding v2 analysis, not externally preregistered or independently confirmed. All intervals resample concepts, chains, or words rather than independent training runs.

### A.1 Readout sensitivity and local induction ablation

The developmental trajectories are not simple reflections of raw concept-cloud anisotropy under the measured summaries. Across 18 checkpoints, Spearman correlations with final-layer directional decodability are 0.022 at 160M and −0.300 at 70M for raw cloud anisotropy, and 0.034 and 0.032 for A-only-centered profile dispersion. At step 128, raw final-layer cloud cosine is already 0.922 at 160M and 0.904 at 70M; at step 143000 it is 0.986 and 0.989. These associations remain descriptive and non-stationary.

A fixed median-heuristic radial-basis-function readout underperforms linear ridge at all three scales at steps 128 and 143000, with RBF-minus-linear differences from −0.0830 to −0.1383. Without nested tuning, this sensitivity analysis does not establish general nonlinear inadequacy or linear sufficiency.

The local intervention analysis zero-ablates the checkpoint-specific top-10 induction heads and three layer-matched random-head sets at checkpoints 128, 2000, 8000, 64000, and 143000 of Pythia-160M. Across these checkpoints, induction-ablation changes in final-layer directional decodability range from −0.00361 to +0.00475. The two internally frozen interactions are small and include zero under concept resampling.

**Table A1.** Pre-specified dynamic interactions for zero ablation. Effects are changes in directional decodability relative to the same-checkpoint baseline; interactions are differences of those effects between checkpoints.

| Interaction | Induction effect [95% CI] | Two-sided p | Random-set range / SD |
|---|---:|---:|---:|
| Decline: $\delta_{8000}-\delta_{128}$ | +0.00068 [−0.0024, 0.0037] | 0.6637 | 0.00136 / 0.00078 |
| Final interval: $\delta_{143000}-\delta_{64000}$ | +0.00392 [−0.0118, 0.0195] | 0.6363 | 0.01054 / 0.00529 |

These measurements do not provide clean causal identification. At step 128, the selected top-10 heads have induction scores of only approximately 0.0043–0.0054, so the experiment does not establish that validated induction heads are being ablated at that checkpoint. Some later random control sets contain heads with substantial induction scores; at step 143000, examples include scores of 0.51–0.56. Those sets are not clean non-induction controls. A corrected study should exclude established induction heads from random controls, match controls on relevant head properties, and use validated induction heads only where they exist.

The nonsignificant interactions are also not equivalence evidence. The final-interval estimate of 0.00392 has CI [−0.0118, 0.0195], while the corresponding late decodability increase is 0.0390. Effects large enough to explain a meaningful fraction of that increase remain compatible with the interval. The defensible conclusion is therefore “no detectable contribution under this intervention and analysis,” not that contributions have been shown to be small or absent. Other heads, distributed components, interactions, and drivers operating through training history remain open.

![Readout sensitivity and induction zero ablation](../figures/fig7_robustness.png)

**Figure A1.** Panel A shows RBF-minus-linear cosine for one fixed median-heuristic configuration at steps 128 and 143000; no nested tuning was performed. Panel B shows all 20 zero-ablation conditions as ablated-minus-baseline cosine with 95% concept-bootstrap intervals. Panel C shows the two pre-specified dynamic interactions for the induction condition and three random-head sets. Head-validation and control-contamination limitations qualify the interpretation of every panel. Complete head identities and scores appear in the repository's numerical appendix (`paper/appendix.md`).

### A.2 Descriptive cross-layer transfer and incremental prediction

A source profile is a deterministic function of the source representation, so it cannot contain information unavailable in the complete source representation. The cross-layer experiment can only ask whether profiles help beyond a restricted direct-ridge readout, not whether profiles create new information.

Profile-based transfer across layers is descriptively substantial. Across Pythia-70M and 160M at five checkpoints, off-diagonal reconstruction averages 0.846–0.939 of the diagonal mean. Early-to-late transfer exceeds late-to-early transfer by 0.023–0.106. At 160M step 143000, the middle block spanning layers 2–9 averages 0.6848, compared with 0.5938 for the final layer as target and 0.5373 as source. These observations describe transfer without identifying its cause. Direct-ridge references are also descriptive maps: profile/direct off-diagonal ratios span 0.680–0.789.

The primary increment analysis asks whether source profiles can predict the target residual after a direct-ridge map from source to target representations has been fitted. Direct predictions are cross-fitted within A using fixed five-fold splitting, the direct map is refitted on all A for B prediction, and a second readout maps source profiles to residuals. The primary metric is held-out pooled residual $R^2$, for which zero prediction has score zero.

Across all ten matrices, mean off-diagonal residual $R^2$ is negative, ranging from −0.1057 to −0.0317. None of the 810 off-diagonal cells has a residual-$R^2$ 95% confidence interval above zero. Residual-cosine means are also negative in every matrix summary. Many cells improve relative to shuffled profiles, but this does not bring held-out $R^2$ above the zero-prediction reference: being better than an incorrect pairing is not sufficient to demonstrate usable residual prediction.

Negative residual $R^2$ under one fixed regularization setting may reflect residual-model overfitting or regularization mismatch. It is not strong general evidence about relational redundancy. Nested regularization and a jointly fitted comparison are necessary before strengthening the null interpretation. We therefore retain descriptive cross-layer transfer but do not claim that the profile exhausts transferable information, that residual-stream redundancy has been ruled out, or that a unique relational object has been confirmed across coordinates.

![Cross-layer transfer and residual increment analysis](../figures/fig4_crosslayer.png)

**Figure A2.** Panel A shows off-diagonal profile and direct-ridge references. Panel B shows mean held-out residual $R^2$ with the interquartile range across cells; zero is the zero-prediction reference. Panel C shows the residual-$R^2$ matrix for 160M step 143000. Panel D shows $R^2$ improvement over shuffled profiles as a secondary diagnostic only; positive shuffle improvements do not override negative residual $R^2$.

### A.3 Composition as three distinct estimands

The composition study evaluates 262 WordNet hypernym chains under a two-fold design in which estimation pairs and evaluation chains are disjoint. For direction $d_1+d_2$ against realized two-step direction $d_{12}$, raw composition reaches 0.4172 at 160M and 0.2766 at 70M at step 143000, above the partial-baseline means and random references at that checkpoint. The raw per-chain distributions have a substantial right tail: medians are 0.6757 and 0.4322, and 67.6% and 58.8% of chains exceed 0.3. These statistics concern directional alignment, not a per-chain additive advantage.

Aggregate additive gain, defined as mean composition minus the stronger of the two single-level baseline means, is only 0.0130 at 160M and 0.0170 at 70M at step 143000. From 64000 to 143000, raw composition increases by 0.0974 [0.0547, 0.1385] at 160M and 0.0260 [−0.0063, 0.0576] at 70M; the latter interval includes zero. Over the same interval, aggregate gain decreases by 0.00357 [−0.00685, −0.00033] at 160M ($p=0.0314$) and by 0.00919 [−0.01390, −0.00442] at 70M ($p=0.0008$). Raw late growth is therefore largely shared with single-level relational alignment and is not evidence of strengthening additive composition.

The per-chain oracle diagnostic computes composition minus the best single-level baseline separately for each chain. It is a sensitivity analysis, not a replacement for the aggregate estimand. At step 143000, oracle means are −0.00345 at 160M and −0.04746 at 70M, with 43.1% and 63.4% of values negative. Their medians are +0.00483 and −0.01463, respectively. A subset of chains has high raw alignment, but this does not translate into consistent per-chain improvement over the best single-level direction.

This remains a limited WordNet case study. A directly estimated two-level direction and mismatched or shuffled direction sums are needed to test whether $d_1+d_2$ supplies composition-specific information rather than a generic shared hypernym component. Chains also share ancestors, so 262 chains are not necessarily 262 independent units. Clustered or block-bootstrap inference by shared ancestors or subtrees and evaluation of additional relation types are required before describing a general boundary of relational composition.

![Raw, aggregate, and per-chain composition results](../figures/fig6_compositionality.png)

**Figure A3.** Panel A shows raw $\cos(d_1+d_2,d_{12})$ over training; the full trajectories rise overall but are not strictly monotonic. Panel B shows aggregate-max additive gain, which decreases in the final interval at both scales. Panel C overlays raw per-chain alignment and per-chain oracle-gain distributions at step 143000. Oracle is a sensitivity diagnostic, and shared ancestors complicate independence.

### A.4 Contextual drift and the geometry-to-behavior gap

The bridge test asks whether a readout trained only on neutral concepts predicts contextual drift. For each ambiguous word in two context families, observed drift is $\Delta h_{\mathrm{obs}}=h_B-h_A$ and predicted drift is $\Delta h_{\mathrm{pred}}=R(\phi_B)-R(\phi_A)$. The frozen criterion requires headline $\cos(\Delta h_{\mathrm{obs}},\Delta h_{\mathrm{pred}})$ to exceed five controls—split-half floor, non-ambiguous control words, mismatched $\Delta\phi$, shuffled profile coordinates, and random directions—with the appropriate bootstrap confidence lower bound above zero. Formal pass/fail is defined only at steps 128 and 143000.

At 160M, the criterion fails at both points: the early headline exceeds neither the split-half floor nor control words, and the late headline defeats the floor but not control words. At 410M, all five controls are defeated at both points. At 1B, the early headline defeats the floor but not control words, whereas the final headline defeats all controls. The three leakage controls remain near zero relative to headline values throughout the descriptive trajectories.

**Table A2.** Formal bridge results at the two pre-specified checkpoints. Bold headlines indicate that the complete five-control criterion passes. P-values are one-sided with finite-resampling correction. These verdicts are qualified by training-membership and drift-magnitude confounds described below.

| Model | Step | Headline [95% CI] | Split-half floor (p) | Control words (p) | Verdict |
|---|---:|---|---|---|---|
| 160M | 128 | 0.7084 [0.6896, 0.7275] | 0.6961 (0.0643) | 0.7148 (0.6196) | FAIL |
| 160M | 143000 | 0.6278 [0.5602, 0.6953] | 0.5202 (0.0013) | 0.5567 (0.1129) | FAIL |
| 410M | 128 | **0.6945 [0.6723, 0.7160]** | 0.6580 (0.0009) | 0.6366 (0.0009) | PASS |
| 410M | 143000 | **0.4584 [0.4261, 0.4899]** | 0.3739 (9.999e-5) | 0.3187 (9.999e-5) | PASS |
| 1B | 128 | 0.6254 [0.6002, 0.6504] | 0.5871 (0.0012) | 0.6065 (0.2201) | FAIL |
| 1B | 143000 | **0.4519 [0.4171, 0.4866]** | 0.3471 (9.999e-5) | 0.2844 (9.999e-5) | PASS |

The vocabulary composition limits the formal comparison. Twelve of 45 ambiguous words are in split A, one is in B, and 32 are outside the concept set; eight of 12 control words are in split A. Thus the comparison is not entirely held out, and ambiguous and control groups differ in readout-training membership. A corrected primary analysis should restrict evaluation to fully held-out words or stratify by training membership.

Drift magnitudes also differ markedly. At 410M step 143000, median observed drift norm is 20.26 for ambiguous words versus 9.72 for controls; corresponding values at 1B are 55.24 versus 24.65. Larger drift can provide a higher signal-to-noise ratio and therefore higher reconstruction cosine without implying greater semantic specificity. Controls and ambiguous words should be matched on drift norm, frequency, and contextual properties before interpreting pass/fail as semantic specificity.

The descriptive 1B trajectory peaks at 0.6254 at step 128, reaches 0.3103 at step 3000, and ends at 0.4519 at step 143000. This is compatible with a broad rise–decline–partial-rebound pattern, but trajectory tracking was not a formal requirement and other scales have only five points. The unembedding-projected readout is descriptive and has no confirmatory controls. Median observed/predicted drift-norm ratios span 3.08–3.99 at 160M, 3.19–4.27 at 410M, and 3.20–5.08 at 1B, indicating substantial magnitude underprediction.

Predicting hidden-state drift is not itself a demonstration of behavioral “use.” An actual sense-disambiguation or next-token behavioral evaluation is necessary. We therefore treat the pass/fail pattern as a provisional geometry-to-drift observation under the frozen criterion, not as established behavioral evidence or a universal phase- and scale-dependent law.

![Bridge trajectory and descriptive behavioral projection](../figures/fig5_bridge.png)

**Figure A4.** Panel A shows the complete 18-point 1B headline trajectory with 95% word-bootstrap intervals, split-half floor, and control-word reference. Only steps 128 and 143000 carry formal markers; every other point is descriptive. Panel B shows unembedding-projected drift cosine at three scales without confirmatory controls. Training-membership imbalance, drift-norm differences, and magnitude underprediction limit the behavioral interpretation.
