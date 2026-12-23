# Internal Critical Review

This document is an internal methodological review used to calibrate the public release. It is not external peer review and did not include independent model-extraction replication.

---


## Overall Assessment

**The paper has a worthwhile core idea and is unusually careful about reporting limitations, but it is not yet ready for a strong COLM, ICML, or ACL main-track submission.** My recommendation is **major revision before submission**. Reviewed as-is, I would expect a borderline-reject outcome at COLM/ACL and a reject at ICML, although the work could be suitable for an interpretability or training-dynamics workshop.

I read `paper/main.md` and cross-checked the appendix, figures, vocabularies, result artifacts, and central analysis code. I found **no clear numerical discrepancies between the main text and appendix**, and confirmed that the probe sets are disjoint from the concept sets. I did not rerun model extraction or conduct an exhaustive literature search, so this is not an independent replication.

### Direct Answers

- **Good point?** Yes. Finite relational profiles provide an interesting perspective on representation geometry, and the non-monotonic developmental pattern is potentially the paper’s most valuable finding.
- **Well organized?** Locally yes: the sections follow a logical order, and the tables, appendix, and analysis map are exemplary. Globally, however, the paper attempts too many stories: static reconstruction, developmental dynamics, induction ablation, cross-layer transfer, composition, and contextual drift.
- **Complete and consistent evidence?** Numerically consistent and comprehensively reported, but not evidentially complete for the strongest claims. Independent training-seed replication, stronger semantic controls, and better-matched bridge controls are missing.
- **Well discussed and correct?** The discussion is honest and restrained, but several conclusions remain stronger than the experimental identification supports. The main problems concern construct validity and experimental design, not arithmetic.

## Strengths

1. **The mathematical framing is responsibly bounded.** The paper explicitly says it is not demonstrating that language models “satisfy Yoneda” and distinguishes finite linear reconstruction from categorical uniqueness (`paper/main.md:31-46`).
2. **The split-A-only correction is important.** The demonstration that uncentered shuffled profiles can attain approximately 0.975 is a useful warning about anisotropy and preprocessing leakage.
3. **The control ladder and reporting are strong.** Shuffled profiles, random initialization, Gaussian geometry, GloVe, direct-ridge references, random-head ablations, and multiple bridge controls are all valuable.
4. **The paper distinguishes estimands carefully.** The separation of raw composition, aggregate additive gain, and per-chain oracle gain is particularly good.
5. **The numerical appendix is excellent.** Complete trajectories, all ablation conditions, head identities, and negative results are reported rather than hidden.

## Major Comments

### 1. The metric measures directional linear decodability, not full concept reconstruction

The headline score is the cosine between a predicted vector and the centered target (`paper/main.md:48-58`). It therefore measures **directional agreement**, discarding vector magnitude. It does not demonstrate reconstruction of the complete representation or recovery of all concept information. The substantial norm underprediction in the bridge reinforces this distinction.

More fundamentally, random initialization scores higher than trained GPT-2, GloVe performs well, and PCA features outperform word probes (`paper/main.md:90-98`). These results suggest that the metric partly measures generic low-dimensional compressibility rather than specifically trained semantic organization. The paper acknowledges this, but does not provide a measurement that separates the two.

In addition, the stratified split holds out words while retaining the same 17 categories in training and evaluation. This supports generalization to unseen words from familiar categories, not necessarily generalization to new conceptual domains.

**Required revision:**

- Rename the construct throughout as **held-out directional reconstruction** or **directional linear decodability**.
- Explicitly define the mathematical space as normalized, centered representations on a unit sphere.
- Add geometry-matched nulls that preserve spectrum/anisotropy while disrupting semantic correspondence.
- Evaluate multiple A/B splits and category-held-out generalization.
- Add an independent semantic criterion showing what the metric explains beyond generic compressibility.
- Use several random initializations, not just one.

Until then, the Yoneda framing is mathematically careful but primarily motivational; it does not yet yield a distinctive empirical finding beyond relational-feature linear probing.

### 2. The developmental chronology and shared elbow need independent validation

Each model size has only one training run (`paper/main.md:62`), while confidence intervals resample concepts rather than runs (`paper/main.md:86`). Consequently, the results establish a trajectory in these three particular runs, not a general developmental phenomenon across training runs.

The step-2000 elbow also needs stronger support. The implementation fits exactly two straight lines on log-transformed steps and selects the best grid split (`src/m2_dynamics.py:198-215`). It provides no breakpoint uncertainty, comparison against one- or three-segment models, or independent validation. A two-segment model is a restrictive description of a curve being interpreted as peak, decline, and recovery.

Furthermore, internally freezing v2 contrasts after earlier pilot/v1 observations does not make the reused observations independent confirmatory data.

**Required revision:**

- Replicate the complete trajectory across multiple training seeds; run-level variation must enter the analysis.
- Compare alternative changepoint models and report breakpoint intervals.
- Add denser checkpoints around the proposed transition and late recovery.
- Validate the trajectory across concept splits, probe sets, and ridge regularization choices.
- Replace “recovery” with the more accurate **“partial late rebound”**: final values remain substantially below the early peaks.

This replication is essential for a main-track paper whose primary positive result is developmental.

### 3. The induction-ablation controls are not clean enough

Two concrete problems appear in the appendix:

- At step 128, the selected “top-10 induction heads” have scores of only approximately **0.0043–0.0054** (`paper/appendix.md:324-329`). The experiment therefore does not establish that validated induction heads are being ablated at this early checkpoint.
- Some later random control sets contain heads with substantial induction scores. For example, the step-143000 random sets include heads scoring 0.51–0.56 (`paper/appendix.md:342-345`). These are not clean non-induction controls.

Finally, the nonsignificant interactions are not equivalence evidence. The final-interval interaction estimate is 0.00392 with CI [−0.0118, 0.0195], while the corresponding late determinacy increase is 0.0390. Effects large enough to explain a meaningful fraction of that increase remain compatible with the interval.

**Required revision:** exclude established induction heads from random controls, match controls on relevant head properties, use validated induction heads at checkpoints where they exist, and report equivalence bounds or power analysis. The current wording “no detectable contribution” is defensible; a stronger interpretation that contributions have been shown to be small is not.

### 4. The bridge pass/fail criterion has potentially important confounds

My vocabulary check found that the bridge evaluation mixes readout-training and held-out words:

- **12/45 ambiguous words are in split A**, one is in B, and 32 are outside the concept set.
- **8/12 control words are in split A**.

Thus, the formal comparison is not entirely a held-out-concept evaluation, and ambiguous and control groups differ in readout-training membership.

The drift magnitudes also differ markedly. At 410M step 143000, for example, median observed drift norm is **20.26 for ambiguous words versus 9.72 for controls**; corresponding values at 1B are 55.24 versus 24.65. Larger drift may provide a higher signal-to-noise ratio and therefore higher reconstruction cosine without implying greater semantic specificity.

Finally, predicting hidden-state drift is not itself a demonstration of behavioral “use.” The unembedding projection is explicitly descriptive and control-free.

These observations do not prove that the pass/fail pattern is spurious, but the current design cannot rule out these alternative explanations.

**Required revision:** restrict the primary analysis to fully held-out words or stratify by training membership; match control and ambiguous words on drift norm, frequency, and contextual properties; and add an actual sense-disambiguation or next-token behavioral evaluation.

### 5. The cross-layer null result answers a narrower question than its presentation suggests

A source profile is a deterministic function of the source representation, so it cannot contain information unavailable in the complete source representation. The experiment can only ask whether profiles help beyond the **restricted direct-ridge readout**, which the paper does acknowledge.

However, negative residual \(R^2\) under one fixed regularization setting may simply reflect residual-model overfitting or regularization mismatch. It is not strong evidence about relational structure or redundancy.

Use nested regularization and a jointly fitted comparison, or demote this analysis to an appendix diagnostic. It should not carry equal weight with the developmental result.

### 6. Composition needs stronger baselines and dependence-aware inference

The three-estimand distinction is excellent, but the current experiment remains a limited WordNet case study. Useful missing comparisons include a directly estimated two-level direction and mismatched/shuffled direction sums. These would test whether \(d_1+d_2\) provides composition-specific information rather than a generic shared hypernym component.

Chains also share ancestors, so 262 chains are not necessarily 262 independent units. Consider clustering or block bootstrapping by shared ancestors/subtrees. Additional relation types would be needed before calling this a general boundary of relational composition.

## Organization and Presentation

The paper is **logically ordered but overextended and overly defensive**. Nearly every result paragraph contains several qualifications, and these qualifications are then repeated in the Discussion and Limitations. The central positive finding becomes difficult to identify.

My recommendation is to make the main paper about:

1. directional relational reconstruction;
2. the centering/control methodology;
3. the replicated developmental trajectory.

Move cross-layer, composition, and bridge experiments to the appendix unless they receive the methodological strengthening above. Alternatively, pursue a broader “boundaries” paper, but that would require every boundary experiment to meet the same evidentiary standard as the central result.

The abstract should also present one clear takeaway rather than summarizing six partially independent studies.

## Minor Comments

- `paper/main.md:3` promises “full protocols,” but important details—especially the elbow fitting and split-half floor construction—are only recoverable from code.
- Clarify that “pre-specified” means internally frozen before v2 analysis, not externally preregistered or independently confirmed.
- Add confidence intervals to the static-control bar chart and uncertainty across random initializations.
- Remove internal language such as “V2” and “raw representation caches” from Figure 1.
- Increase font sizes in the wide multipanel figures.
- Position the work more directly against linear-probe selectivity, RSA/CKA-style representational comparisons, random-projection reconstruction, and word-embedding anisotropy literatures.
- A public anonymized repository is necessary at submission; “included in the project workspace” is not reviewer-accessible availability (`paper/main.md:230-232`).

## Venue Readiness

- **COLM 2027:** Best conceptual fit. Potentially competitive after multi-seed replication, construct-validity controls, and substantial focusing. **Currently borderline reject.**
- **ARR → ACL 2027:** Plausible if framed around lexical representation and contextual semantics. It needs stronger linguistic and behavioral evidence, particularly for the bridge. **Currently major revision / borderline reject.**
- **ICML 2027:** The present study is too dependent on one model family, one run per size, and a relatively straightforward readout method. It would need broader empirical generality or a more substantial methodological/theoretical advance. **Not currently competitive for the main track.**

## Bottom Line

This is a promising and honest research draft with a potentially publishable developmental finding. The next revision should prioritize **independent replication, construct validity, and correction of the bridge/ablation controls**, rather than adding further analyses.
