# Concepts as Relational Profiles: Developmental Dynamics of a Yoneda-Inspired Structure in Language Models

*Mengshi Yan · msyan@pku.edu.cn · Working draft, venue-agnostic. This revision uses the split-A-only v2 protocol throughout. The [analysis map](../README.md#analysis-map) links claims to versioned evidence, and the [appendix](appendix.md) contains full protocols, numerical tables, and additional diagnostics. Repository and archival-DOI information will be added upon public release.*

## Abstract

A word is known by the company it keeps, and the metric fragment of the Yoneda embedding gives this intuition a precise mathematical form. We measure how much of a concept representation can be reconstructed from its cosines against a finite probe set by a shared linear readout, using split-A-only centering so that held-out concepts influence neither preprocessing nor fitting. On GPT-2 small, held-out reconstruction reaches 0.519 against 0.035 for shuffled profiles. Across 18 checkpoints of Pythia-70M/160M/410M, determinacy follows a non-monotonic trajectory with an early peak, a later valley, a final-interval recovery, and a step-2000 elbow at all three scales. Five-checkpoint zero ablation shows small immediate effects of the measured top-10 induction heads and no detectable contribution to two pre-specified dynamic contrasts, without excluding training-history drivers. Cross-layer profiles transfer descriptively, but cross-fitted residual analysis yields no positive held-out R² beyond direct-ridge prediction. Composition shows a raw-alignment right tail but small aggregate additive gains and heterogeneous per-chain outcomes. At two pre-specified checkpoints, the bridge criterion fails at 160M, passes at 410M, and changes from failure to passage at 1B. These results map both the developmental dynamics of relational determinacy and the boundaries of its mechanistic, cross-layer, compositional, and behavioral interpretations.

## 1. Introduction

“You shall know a word by the company it keeps.” Firth’s dictum (Firth, 1957) is a foundational statement of distributional semantics, and the Yoneda lemma supplies a mathematical counterpart: an object is determined, up to isomorphism, by its web of relations to other objects. Related constructions have been formalized for corpora and text-continuation probabilities (Bradley et al., 2022; Gaubert and Vlassopoulos, 2024), and relational profiles have been used for cross-model and cross-modal alignment (Lu et al., 2026). The internal empirical question remains open: inside a trained language model, how much of a concept’s representation is recoverable from its relations to other concepts, how does this property change during training, and where does the interpretation stop?

We address three questions. First, can a single shared map reconstruct held-out concept representations from finite relational profiles without allowing held-out concepts to influence centering, probe selection, or fitting? Second, what is the developmental chronology of this relational determinacy, particularly relative to the induction-head phase change (Olsson et al., 2022)? Third, which mechanistic, cross-layer, compositional, and contextual interpretations are supported by explicit controls rather than by the shape of the reconstruction curve alone? These questions distinguish the existence of a readable relation structure from its causes and downstream uses.

We operationalize relational determinacy as centered zero-shot reconstruction cosine. A concept representation is summarized by its cosines against a fixed probe set, and a shared ridge readout is fitted on split A and evaluated on split B. In the v2 protocol, the split-A mean is subtracted from A, B, and probes, and B never enters centering, greedy probe selection, or ridge fitting. This correction is essential: uncentered reconstruction can approach one for shuffled profiles and randomly initialized models. We track the measure across 18 checkpoints of Pythia-70M, 160M, and 410M (Biderman et al., 2023), and pair each substantive interpretation with a control designed to expose leakage, degenerate geometry, non-specific perturbation, direct-linear redundancy, or non-semantic contextual variation.

The results support a developmental account with explicit boundaries. Static held-out reconstruction exceeds shuffled controls, while a higher random-initialization score shows that ease of reconstruction is not itself evidence of trained organization. The three Pythia trajectories share an early peak, a later valley, a final-interval recovery, and a step-2000 elbow, but analogy accuracy follows a different course. Five-checkpoint ablations find only small immediate effects of the measured induction heads. Cross-layer profile transfer is descriptively strong, yet a cross-fitted residual analysis finds no positive held-out increment beyond direct-ridge prediction. Raw relational composition has a substantial right tail, but aggregate additive gains are small and per-chain outcomes are heterogeneous. Finally, a frozen bridge criterion reveals phase- and scale-dependent semantic specificity rather than universal late installation or monotonic strengthening with scale.

**Contributions.** We make four contributions. First, we provide an inductive relational-determinacy protocol with split-A-only centering, a control ladder, and a direct demonstration of the centering confound. Second, we document a three-scale, 18-checkpoint non-monotonic developmental trajectory and its descriptive dissociation from induction scores and analogy performance. Third, we bound mechanistic and cross-layer interpretations with five-checkpoint zero ablation and cross-fitted direct-linear residual analysis: immediate measured-head effects are small, and positive residual increments are not detected. Fourth, we measure two fragment boundaries, separating raw, aggregate, and per-chain composition estimands and evaluating a pre-specified geometry-to-use criterion at two checkpoints across three scales.

## 2. Related Work

**Linear and relational structure in representations.** Linear relational embeddings were learned by Paccanaro and Hinton (2002), word2vec popularized relational directions through vector arithmetic (Mikolov et al., 2013), and Levy and Goldberg (2014) showed that SGNS implicitly factorizes a pointwise-mutual-information matrix. For static embeddings, a close connection between co-occurrence relations and representation geometry is therefore expected; GloVe is a distributional baseline, not an adversarial control. For language models, Hernandez et al. (2024) decode relational directions linearly from hidden states, and Park et al. (2024) formalize a linear representation hypothesis with a causal inner product. Our shared ridge readout is related to these decoders, but we use it to measure held-out relational determinacy, its developmental trajectory, and its boundaries. Park et al. (2025) find near-orthogonal categorical and hierarchical subspaces, while Sakata et al. (2026) show that hierarchical relations can be linearly recovered and Nava and Wyart (2026) derive hierarchical geometry from co-occurrence spectra. These results motivate our distinction between raw relational alignment and additive composition. Semantic spaces have also been recovered from human relational judgments (Hashimoto et al., 2016; Grand et al., 2022).

**Convergence of representations.** The Platonic Representation Hypothesis proposes that capable models converge toward a shared statistical model of reality, with alignment at the level of similarity structure (Huh et al., 2024). Linear transformations can transfer concept representations across models (Huang et al., 2025), although calibration analyses complicate stronger convergence readings (Gröger et al., 2026). Our cross-layer matrices are a model-internal analogy to this literature, not a direct test of cross-model convergence. In particular, the direct-ridge residual control tests only whether profiles add held-out predictive information beyond a linear source-representation map; it does not establish or reject a general Platonic object.

**Training dynamics and the induction phase change.** Our developmental coordinate frame comes from induction-head research (Olsson et al., 2022) and the openly checkpointed Pythia suite (Biderman et al., 2023). Developmental stages in in-context learning have been mapped through loss-landscape and trajectory geometry (Hoogland et al., 2024), and abrupt capability transitions have also been documented in masked language models (Chen et al., 2024). PolyPythias reports substantial cross-seed stability of learning-phase structure alongside outliers (van der Wal et al., 2025), which motivates but does not substitute for multi-seed replication. Our fixed-text collapse measurement follows Gopalani and Hu (2025). Chen, Liao, and Hu (2026) analyze grokking through query/key geometry and quantum-duality correlates; their toy-task phenomenon, attention-parameter object, and method differ from ours. Our peak–decline–recovery trajectory is localized by induction and representation measurements, not by a train–test generalization gap.

**Category theory and language.** Bradley, Terilla, and Vlassopoulos (2022) formalize language through enriched categories, with subsequent work on magnitude (Bradley and Vigneaux, 2025) and an accessible positioning account (Bradley et al., 2024). Gaubert and Vlassopoulos (2024) derive directed metric structures from next-token probabilities. These approaches operate primarily on corpora or text-continuation probabilities, whereas we study hidden-state geometry. The Indra representation hypothesis defines sample representations as enriched Yoneda profiles for training-free alignment (Lu et al., 2026). Our object is instead concepts within one model, and our goal is to measure reconstruction, generalization, dynamics, and fragment boundaries rather than to use profiles as an alignment representation. The association between Yoneda and distributional semantics is not itself our novelty claim; our increment is the inductive protocol, control ladder, developmental analysis, and explicit measurement of where the interpretation fails.

## 3. Framework: From Yoneda to an Operational Measure

The classical Yoneda lemma concerns objects determined by their morphisms. Our measurements contain no morphism directionality, composition law, or associativity, so claiming that language models “satisfy Yoneda” would conflate a mathematical theorem with an operational measurement. We therefore work within the metric fragment. A Lawvere metric space is enriched over the non-negative extended reals: objects are points, hom-objects are distances, and composition is the triangle inequality. For symmetric metric spaces, enriched Yoneda specializes to the classical statement that a point is determined up to isometry by its distance profile; the corresponding embedding is the Kuratowski embedding.

We anchor this fragment to angular distance, $d(x,y)=\arccos\!\left(\cos(x,y)\right)$. Cosine similarity is not itself a metric, but it is monotonically equivalent to angular distance. All computations use cosine, while theoretical statements refer to the metric anchor. The lemma licenses a question form rather than an empirical answer: a full distance profile determines a point in principle, but the information extractable from a finite probe set through one shared linear map is an empirical matter outside the lemma. Table 1 therefore records questions and evidence status, not theorem confirmations.

**Table 1.** From the metric fragment to operational questions and evidence status.

| # | Operational question | Experiment | Evidence status in this paper |
|---|---|---|---|
| P1 | Can finite relational profiles reconstruct concept representations? | §5.1, §5.2 | Supported within the finite linear operationalization |
| P2 | Does one readout generalize to held-out concepts? | §5.1 | Held-out generalization; not a test of categorical uniqueness |
| P3 | How does determinacy relate to induction development and local ablation? | §5.2, §5.3 | Temporal dissociation and small immediate effects; training history remains open |
| P4 | What transfers across layers, and what remains beyond direct-ridge prediction? | §5.4 | Descriptive transfer; no positive held-out residual R² increment detected |
| P5 | Do two relational directions add constructively? | §5.5 | Raw alignment, aggregate gain, and per-chain oracle give distinct answers |
| P6 | Can geometric profiles predict contextual drift? | §5.6 | Phase- and scale-dependent drift prediction; not a full behavioral-hom test |

For each concept $t$, let $h_t$ be its residual-stream representation and let the relational profile be $\phi(t)=\left[\cos\!\left(\tilde{h}_t,\tilde{h}_{p_1}\right),\ldots,\cos\!\left(\tilde{h}_t,\tilde{h}_{p_n}\right)\right]$ for probes $p_1,\ldots,p_n$. Per layer and checkpoint, we estimate

$$
\mu_A=\frac{1}{|A|}\sum_{t\in A}h_t,\qquad \tilde{h}_t=h_t-\mu_A,
$$

and subtract the same $\mu_A$ from A, B, and probes. A shared ridge readout $R$ with $\alpha=1.0$ is fitted from profiles to centered representations on A and applied zero-shot to B. The headline is the mean cosine between $R(\phi(t))$ and $\tilde{h}_t$ on B. We also report the same readout’s in-sample fit on A as a reference and their quotient as a generalization ratio. Neither the in-sample reference nor the ratio is a theoretical upper bound, and changes in raw cosine, in-sample reference, and ratio are reported separately rather than treated as an exact additive decomposition.

![A-only relational-profile reconstruction protocol](figures/fig1_schematic.png)

**Figure 1.** The inductive relational-profile protocol. The split-A mean is subtracted from A, B, and probes; B does not enter centering, ridge fitting, or greedy probe selection. Static GPT-2 experiments use high-frequency probes at $n=50$ for the headline, whereas Pythia dynamics and bridge experiments use the frozen mixed-136 set. Uncentered metrics illustrate the confound: zero-shot B is 0.9763, shuffled profiles reach 0.9753, and random initialization reaches 0.9997.

## 4. Experimental Setup

**Models and checkpoints.** The developmental suite studies Pythia-70M, 160M, and 410M (6, 12, and 24 layers) at 18 checkpoints: {0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, 143000}. Static-core experiments use GPT-2 small. The ablation and cross-layer suites cover Pythia-160M and Pythia-70M/160M, respectively, at the checkpoints specified below. The bridge covers 160M and 410M at {0, 128, 512, 2000, 143000} and 1B at all 18 checkpoints. Each checkpoint belongs to one training run.

**Vocabularies and probe selection.** The concept set comprises 400 English single-token concepts across 17 semantic categories, filtered in spaced form. Train/held-out splits are 315/85 for GPT-2 and 309/91 for Pythia. The static headline uses 50 high-frequency probes. Pythia dynamics and bridge experiments use the frozen mixed-136 set, the deduplicated union of high-frequency-100 and NSM-62 lists. Probe-efficiency analyses compare high-frequency, random, Natural Semantic Metalanguage primitives (Wierzbicka, 1996), and greedy-coverage probes, with PCA as a reference. GPT-2 greedy ordering uses split-A final-layer profiles only. Pythia greedy ordering is selected on split A at step 143000 and frozen across checkpoints, making that battery a final-A-referenced post-hoc analysis rather than a pre-registered across-training validation.

**Extraction.** Under frozen Protocol B, a concept representation is the mean over 12 template instantiations, averaged over the target-token span. Residual-stream activations are extracted with TransformerLens (Nanda and Bloom, 2022), with no leading space in the template target slot. Protocol B attains split-half reliability 0.992. The bridge uses 45 ambiguous words × 2 context families × 16 sentences, plus 12 non-ambiguous control words × 2 families × 8 sentences, totaling 1,632 sentence instances per checkpoint. Default computations use float32 on CPU and seed 42; the three random-head sets use seeds 42, 43, and 44.

**Companion measurements.** At the developmental checkpoints we measured induction-head scores using repeated random sequences, fixed-text representation collapse over 100 sentences, fixed-text loss, and analogy accuracy on 8,380 items re-filtered for Pythia tokenization. Two windows localized in pilot work guide interpretation: a representation-collapse confound window at steps 8–128 and the induction phase-change window at steps 512–2000. These windows coordinate descriptive comparisons; they are not independent causal manipulations.

**Controls and analysis status.** Shuffled profiles test correspondence leakage; random initialization and Gaussian geometry test degenerate ease of reconstruction; GloVe tests a distributional baseline; raw concept-cloud anisotropy and profile dispersion test geometric reflections; the probe battery tests resolution artifacts; composition uses disjoint estimation and evaluation folds; ablation uses layer-matched random heads; cross-layer analysis uses direct-ridge and shuffled references; and the bridge uses five controls. Table 2 summarizes the evidentiary status of the principal analyses.

**Table 2.** Analysis status fixed for this revision.

| Analysis | Status |
|---|---|
| Bridge pass/fail at steps 128 and 143000 | Pre-specified criterion, frozen before analysis code |
| Ablation interactions $\delta_{8000}-\delta_{128}$ and $\delta_{143000}-\delta_{64000}$ | Pre-specified in the frozen v2 configuration |
| Cross-fitted held-out residual R² | Pre-specified primary cross-layer increment metric |
| Curve shapes, dissociations, and scale comparisons | Descriptive |
| 64000→143000 determinacy and composition contrasts | Post-hoc exploratory |
| Pythia greedy battery | Final-A-referenced post-hoc |
| All-400 effective rank and split-A effective rank | Descriptive geometry and sensitivity analysis |
| Legacy mean ablation, top-k@2000, and per-chain oracle | Auxiliary or sensitivity analyses |
| Bridge points other than 128/143000 and unembedding readout | Descriptive only |

**Statistics and reproducibility.** Unless stated otherwise, intervals are 95% percentile bootstrap intervals from 10,000 resamples. Developmental contrasts resample the 91 held-out Pythia concepts in paired fashion; in-sample-reference contrasts resample 309 A concepts; composition contrasts resample 262 evaluation chains; and bridge intervals resample bridge words. Ordinary contrasts use two-sided sign-tail p-values with a plus-one finite-resampling correction. The bridge criterion uses the corresponding one-sided comparisons, with an unpaired control-word comparison. All intervals cover concept-, chain-, or word-sampling uncertainty, not training-seed variability. Complete numerical artifacts, code and vocabulary hashes, and rerun commands are provided in the appendix and repository analysis map.

## 5. Results

### 5.1 Relational determinacy generalizes to held-out concepts

On GPT-2 small with 50 high-frequency probes, final-layer centered zero-shot reconstruction reaches 0.5186, compared with 0.0352 for shuffled profiles; the in-sample reference is 0.5784. The result shows that a shared readout generalizes to held-out concepts above the correspondence control. It does not imply that a high score is uniquely a trained-representation property: random initialization scores 0.5842, higher than the trained model, because degenerate low-rank geometry can make reconstruction easy. The Gaussian reference is 0.1384. GloVe scores 0.4552 with high-frequency probes, 0.5605 with random probes, and 0.5056 with NSM probes, as expected from its distributional lineage.

Probe efficiency separates directional coverage from linguistic specialness. At $n=20$, random and greedy probes reach 0.5088 and 0.5409, compared with 0.4481 for high-frequency and 0.4832 for NSM. At $n=50$, the corresponding values are 0.6052, 0.6362, 0.5186, and 0.5626. At their largest available sizes, high-frequency-500 reaches 0.7747, random-500 0.8046, greedy-200 0.7325, and NSM-50 0.5626; PCA-200 reaches 0.8903 as a reference. Under this concept set and readout, directional coverage is more informative than the alleged special status of semantic primes, and the results do not support NSM primitives as privileged generators of the representation space.

![Static controls and probe-efficiency curves](figures/fig3_static.png)

**Figure 2.** Static determinacy and probe efficiency under split-A-only centering. Panel A reports GPT-2 final-layer results for high-frequency-50: zero-shot B, in-sample A reference, shuffled profiles, random initialization, Gaussian geometry, and GloVe with the same high-frequency probe set. Random initialization is a degenerate-geometry counterexample, not a baseline that must be beaten. Panel B shows held-out reconstruction as probe count varies; PCA is a reference rather than a word-selection strategy, and greedy ordering is selected on A only.

### 5.2 Developmental dynamics across three scales

Final-layer determinacy has the same broad non-monotonic organization at all three Pythia scales: an early peak before or near the left edge of the induction window, a later valley, and a final-interval recovery. Table 3 gives the principal landmarks. The deepest single-point valley occurs at step 32000 for 70M, step 8000 for 160M, and step 16000 for 410M. The fitted two-segment elbow is step 2000 at every scale. The respective peak-to-valley decreases are 0.1249, 0.1713, and 0.2579, descriptively deepening with scale.

**Table 3.** Developmental landmarks under split-A-only centering.

| Model | Early peak | Later valley | Step 143000 | Two-segment elbow |
|---|---:|---:|---:|---:|
| Pythia-70M | 0.7968 @128 | 0.6719 @32000 | 0.7081 | 2000 |
| Pythia-160M | 0.7842 @128 | 0.6129 @8000 | 0.6967 | 2000 |
| Pythia-410M | 0.8247 @256 | 0.5667 @16000 | 0.6029 | 2000 |

The pre-specified 128-vs-8000 paired contrasts are distinct from the individual peak-to-valley measurements: they are 0.1246 [0.1101, 0.1397] at 70M, 0.1713 [0.1519, 0.1905] at 160M, and 0.2106 [0.1933, 0.2270] at 410M, each with two-sided $p=2.000\times 10^{-4}$. The 8000-vs-143000 contrast at 70M has $p=0.0014$; the corresponding 160M and 410M contrasts have $p=2.000\times 10^{-4}$. Readings before step 32 are not treated as evidence because initialization produces degenerate geometry and the earliest checkpoints are effectively unchanged. For 160M, the decline from step 128 to 8000 co-occurs with an in-sample-reference decrease from 0.8379 to 0.7137 and a generalization-ratio decrease from 0.9359 to 0.8587; these ledgers describe different aspects of the change and are not summed.

The post-hoc 64000→143000 analysis quantifies the final observed interval. Table 4 shows that raw determinacy increases at all three scales, while the in-sample-reference interval includes zero at 70M and 160M but not 410M. Generalization ratios increase at all three scales. The final ratios are 0.9282, 0.9669, and 0.8926, respectively, so final transfer relative to the in-sample reference does not strengthen monotonically with model size.

**Table 4.** Post-hoc contrasts for step 143000 minus step 64000. Each cell reports the mean difference [95% CI] and two-sided p-value.

| Model | Determinacy | In-sample reference | Generalization ratio |
|---|---|---|---|
| 70M | +0.0232 [0.0033, 0.0439]; $p=0.0214$ | −0.0055 [−0.0138, 0.0030]; $p=0.1996$ | +0.0369 [0.0092, 0.0662]; $p=0.0088$ |
| 160M | +0.0390 [0.0127, 0.0646]; $p=0.0028$ | +0.0038 [−0.0093, 0.0164]; $p=0.5771$ | +0.0493 [0.0089, 0.0899]; $p=0.0138$ |
| 410M | +0.0203 [0.0137, 0.0268]; $p=2.000\times 10^{-4}$ | +0.0089 [0.0057, 0.0121]; $p=2.000\times 10^{-4}$ | +0.0185 [0.0079, 0.0293]; $p=0.0010$ |

The concept cloud simultaneously undergoes further low-dimensional concentration. From 64000 to 143000, all-400 participation ratio falls from 33.06 to 5.03 at 70M, from 19.05 to 3.16 at 160M, and from 44.66 to 40.99 at 410M. Split-A sensitivity values change from 32.64 to 4.91, 19.59 to 3.07, and 44.18 to 41.23, respectively. The scale ordering is not monotonic, and the late intervals contain no intermediate checkpoints. We therefore describe ongoing late low-dimensional concentration rather than an asymptotic or consolidated final core. At step 143000, all four word-selection strategies and the PCA reference exceed 0.5 at $n=5$ at both 70M and 160M, spanning 0.5283–0.6517; this is a low-probe-cost observation, not proof that five probes are universally sufficient.

Category means remain positive in all 17 classes, but their spread grows and each class contains only five or six B concepts. At 160M step 143000, category means range from 0.569 to 0.789 with spread 0.220. We treat this as descriptive robustness rather than evidence that no category could influence the result. Full per-class, checkpoint-wise, and effective-rank results appear in the appendix.

![Three-scale developmental dynamics](figures/fig2_dynamics.png)

**Figure 3.** Developmental dynamics across 18 checkpoints. Panel A shows final-layer centered zero-shot cosine with 95% concept-bootstrap intervals; shading marks the collapse-confound window (steps 8–128) and induction phase-change window (512–2000), and the dashed line marks the shared step-2000 elbow. Panel B shows zero-shot/in-sample-reference generalization ratios, which are not upper bounds. Panel C shows final-layer participation ratio for split-A and all-400 descriptive geometry. The horizontal coordinate is $\log_{10}(\mathrm{step}+1)$, with key training steps annotated. Intervals exclude training-seed uncertainty, and the final interval supports an endpoint trend rather than an asymptotic state.

### 5.3 Dissociations, readout sensitivity, and local induction ablations

Determinacy does not track the measured induction-score and analogy trajectories. Its early peak precedes or abuts the induction phase-change window and declines while induction scores increase. At 160M, layer-averaged analogy accuracy rises overall from 0.218 to 0.528 but has four local declines, including a 0.024 decrease from step 32 to 64. This trajectory does not reproduce the peak–valley–recovery shape of determinacy. The comparison shows that this analogy metric is not a proxy for relational organization; it does not justify a general claim about every capability benchmark.

The dynamics are also not a simple reflection of raw concept-cloud anisotropy. Across 18 checkpoints, Spearman correlations with final-layer determinacy are 0.022 at 160M and −0.300 at 70M for raw cloud anisotropy, and 0.034 and 0.032 for A-only-centered profile dispersion. At step 128, raw final-layer cloud cosine is already 0.922 at 160M and 0.904 at 70M; at step 143000 it is 0.986 and 0.989. These associations remain descriptive and non-stationary. As a readout-family sensitivity check, the fixed median-heuristic RBF configuration underperforms linear ridge at all three scales at steps 128 and 143000, with RBF-minus-linear differences from −0.0830 to −0.1383. Without nested tuning, this result does not establish general nonlinear inadequacy or linear sufficiency.

The local intervention analysis tests a more specific mechanistic question. At checkpoints {128, 2000, 8000, 64000, 143000} of Pythia-160M, we zero-ablate the top-10 induction heads and three layer-matched random-head sets. Across these five checkpoints, induction-ablation changes in final-layer determinacy range from −0.00361 to +0.00475. The pre-specified interactions in Table 5 are small and include zero: neither the decline interaction nor the final-interval interaction provides detectable evidence that the measured heads explain the corresponding dynamic contrast.

**Table 5.** Pre-specified dynamic interactions for zero ablation. Effects are changes in determinacy relative to each checkpoint’s baseline; interactions are differences of those effects between checkpoints.

| Interaction | Induction effect [95% CI] | Two-sided p | Random-set range / SD |
|---|---:|---:|---:|
| Decline: $\delta_{8000}-\delta_{128}$ | +0.00068 [−0.0024, 0.0037] | 0.6637 | 0.00136 / 0.00078 |
| Final interval: $\delta_{143000}-\delta_{64000}$ | +0.00392 [−0.0118, 0.0195] | 0.6363 | 0.01054 / 0.00529 |

Local effects require equally local interpretations. At step 8000, the induction condition is positive relative to all three random sets; at step 2000, the previously observed reverse-specific effect replicates only against the seed-42 random set. The final-interval random-set interaction range, 0.01054, exceeds the absolute induction point estimate. All 20 conditions and all head scores are reported in the appendix rather than selectively summarized. These results support small immediate contributions of the measured top-10 heads and no detectable contribution to the two contrasts. They do not exclude other heads, other components, or indirect drivers operating through training history. Legacy mean-ablation and top-k@2000 results remain auxiliary evidence only.

![Readout sensitivity and induction zero ablation](figures/fig7_robustness.png)

**Figure 4.** Readout sensitivity and local intervention results. Panel A shows RBF-minus-linear cosine for one fixed median-heuristic configuration at steps 128 and 143000; no nested tuning was performed. Panel B shows all 20 zero-ablation conditions as ablated-minus-baseline cosine with 95% concept-bootstrap intervals. Panel C shows the two pre-specified dynamic interactions for the induction condition and three random-head sets; zero denotes no interaction. Negative or positive pointwise effects do not identify training-history causes.

### 5.4 Descriptive cross-layer transfer and the limits of incremental prediction

Profile-based transfer across layers is descriptively substantial. Across both Pythia-70M and 160M and five checkpoints, off-diagonal reconstruction averages 0.846–0.939 of the diagonal mean. Early-to-late transfer exceeds late-to-early transfer by 0.023–0.106. At 160M step 143000, the middle block spanning layers 2–9 averages 0.6848, compared with 0.5938 for the final layer as target and 0.5373 as source. These observations locate a descriptive late interface without identifying its cause. Direct-ridge references are also informative as descriptive maps: profile/direct off-diagonal ratios span 0.680–0.789, but these ratios are descriptive only.

The primary increment analysis asks a narrower question: after a direct-ridge map from source to target representations has been fitted, can source profiles predict the remaining target residual on held-out concepts? Direct predictions are cross-fitted within A using fixed five-fold splitting, the direct map is refitted on all A for B prediction, and a second readout maps source profiles to residuals. The primary metric is held-out pooled residual R², for which zero prediction has score zero.

Across all ten matrices, mean off-diagonal residual R² is negative, ranging from −0.1057 to −0.0317. None of the 810 off-diagonal cells has a residual-R² 95% confidence interval above zero. Residual-cosine means are also negative in every matrix summary. Many cells improve relative to shuffled profiles, but this improvement does not bring their held-out R² above the zero-prediction reference: being better than an incorrect pairing is not sufficient to demonstrate usable residual prediction.

We therefore retain descriptive cross-layer transfer but do not claim that the profile exhausts transferable information, that residual-stream redundancy has been ruled out, or that a unique relational object has been confirmed across coordinates. The null increment is specific to direct-ridge residuals, this finite profile, and the current readout; it neither disproves relational structure nor excludes every nonlinear or training-history dependency.

![Cross-layer transfer and residual increment analysis](figures/fig4_crosslayer.png)

**Figure 5.** Cross-layer profile transfer and direct-linear residual analysis. Panel A shows off-diagonal profile and direct-ridge references. Panel B shows mean held-out residual R² with the interquartile range across cells; zero is the zero-prediction reference. Panel C shows the residual-R² matrix for 160M step 143000. Panel D shows R² improvement over shuffled profiles as a secondary diagnostic only; positive shuffle improvements do not override negative residual R². Across all ten matrices, zero of 810 off-diagonal cells has a 95% CI above zero for residual R².

### 5.5 Composition: raw alignment, aggregate gain, and per-chain heterogeneity

We evaluate 262 WordNet hypernym chains under a two-fold design in which estimation pairs and evaluation chains are disjoint. For direction $d_1+d_2$ against realized two-step direction $d_{12}$, raw composition reaches 0.4172 at 160M and 0.2766 at 70M at step 143000, above the partial-baseline means and random references at that checkpoint. The raw per-chain distributions have a substantial right tail: medians are 0.6757 and 0.4322, and 67.6% and 58.8% of chains exceed 0.3. These statistics concern directional alignment, not a per-chain additive advantage.

Aggregate additive gain, defined as mean composition minus the stronger of the two single-level baseline means, is only 0.0130 at 160M and 0.0170 at 70M at step 143000. From 64000 to 143000, raw composition increases by 0.0974 [0.0547, 0.1385] at 160M and 0.0260 [−0.0063, 0.0576] at 70M; the latter interval includes zero. Over the same interval, aggregate gain decreases by 0.00357 [−0.00685, −0.00033] at 160M ($p=0.0314$) and by 0.00919 [−0.01390, −0.00442] at 70M ($p=0.0008$). Raw late growth is therefore largely shared with single-level relational alignment and is not evidence of strengthening additive composition.

The per-chain oracle diagnostic computes composition minus the best single-level baseline separately for each chain. It is a sensitivity analysis, not a replacement for the aggregate estimand. At step 143000, oracle means are −0.00345 at 160M and −0.04746 at 70M, with 43.1% and 63.4% of values negative. Their medians are +0.00483 and −0.01463, respectively. Thus a subset of chains has high raw alignment, but this does not translate into consistent per-chain improvement over the best single-level direction. Full quantiles show both positive and negative tails and are reported in the appendix.

![Raw, aggregate, and per-chain composition results](figures/fig6_compositionality.png)

**Figure 6.** Three composition estimands that must not be interchanged. Panel A shows raw $\cos\!\left(d_1+d_2,d_{12}\right)$ over training; the full trajectories rise overall but are not strictly monotonic. Panel B shows aggregate-max additive gain, which decreases in the final interval at both scales. Panel C overlays raw per-chain alignment and per-chain oracle-gain distributions at step 143000. Oracle is a sensitivity diagnostic; 43.1% of 160M and 63.4% of 70M oracle gains are negative.

### 5.6 A phase- and scale-dependent geometry-to-use interface

The bridge test asks whether a readout trained only on neutral concepts predicts contextual drift. For each ambiguous word in two context families, observed drift is $\Delta h_{\mathrm{obs}}=h_B-h_A$ and predicted drift is $\Delta h_{\mathrm{pred}}=R(\phi_B)-R(\phi_A)$. The frozen criterion requires headline $\cos\!\left(\Delta h_{\mathrm{obs}},\Delta h_{\mathrm{pred}}\right)$ to exceed five controls—split-half floor, non-ambiguous control words, mismatched $\Delta\phi$, shuffled profile coordinates, and random directions—with the appropriate bootstrap confidence lower bound above zero. Formal pass/fail is defined only at steps 128 and 143000.

Table 6 shows the complete formal pattern. At 160M, the criterion fails at both points: the early headline exceeds neither the split-half floor nor control words, and the late headline defeats the floor but not control words. At 410M, all five controls are defeated at both points. At 1B, the early headline defeats the floor but not control words, whereas the final headline defeats all controls. The three leakage controls remain near zero relative to headline values throughout the descriptive trajectories; full values are reported in the appendix without treating non-formal checkpoints as new decision points.

**Table 6.** Formal bridge results at the two pre-specified checkpoints. Bold headlines indicate that the complete five-control criterion passes. P-values are one-sided with finite-resampling correction.

| Model | Step | Headline [95% CI] | Split-half floor (p) | Control words (p) | Verdict |
|---|---:|---|---|---|---|
| 160M | 128 | 0.7084 [0.6896, 0.7275] | 0.6961 (0.0643) | 0.7148 (0.6196) | FAIL |
| 160M | 143000 | 0.6278 [0.5602, 0.6953] | 0.5202 (0.0013) | 0.5567 (0.1129) | FAIL |
| 410M | 128 | **0.6945 [0.6723, 0.7160]** | 0.6580 (0.0009) | 0.6366 (0.0009) | PASS |
| 410M | 143000 | **0.4584 [0.4261, 0.4899]** | 0.3739 (9.999e-5) | 0.3187 (9.999e-5) | PASS |
| 1B | 128 | 0.6254 [0.6002, 0.6504] | 0.5871 (0.0012) | 0.6065 (0.2201) | FAIL |
| 1B | 143000 | **0.4519 [0.4171, 0.4866]** | 0.3471 (9.999e-5) | 0.2844 (9.999e-5) | PASS |

The descriptive 1B trajectory peaks at 0.6254 at step 128, reaches 0.3103 at step 3000, and recovers to 0.4519 at step 143000. This is compatible with a broad rise–decline–recovery pattern, but trajectory tracking was not a formal requirement and the other scales have only five points. We therefore describe a phase- and scale-dependent pass/fail pattern, not universal late installation. Although the final pass/fail configuration is ordered by scale, raw headline cosines are not: 160M has the largest final headline, followed by 410M and 1B. There is no general monotonic strengthening of drift cosine with scale.

The unembedding-projected behavioral readout is descriptive and has no confirmatory controls. At 160M it rises overall from 0.4789 at initialization to 0.8997 at step 143000, with a pronounced local decline from step 512 to 2000. At 410M and 1B it peaks at step 512, reaching 0.7925 and 0.7694, and ends at 0.4779 and 0.4812. Median observed/predicted drift-norm ratios span 3.08–3.99 at 160M, 3.19–4.27 at 410M, and 3.20–5.08 at 1B, indicating substantial magnitude underprediction. These measurements provide a limited behavioral projection, not a full test of asymmetric conditional-probability homs.

![Bridge trajectory and behavioral readout](figures/fig5_bridge.png)

**Figure 7.** Contextual drift prediction and descriptive behavioral readout. Panel A shows the complete 18-point 1B headline trajectory with 95% word-bootstrap intervals, split-half floor, and control-word reference. Only steps 128 and 143000 carry formal markers; every other point is descriptive. Panel B shows unembedding-projected drift cosine at three scales without confirmatory controls. The all-scale formal verdicts are given in Table 6, and the remaining three bridge controls are reported in the appendix.

## 6. Discussion

Our measurements describe a developmental trajectory of relational readability rather than a completed mechanistic explanation. Determinacy reaches its early peak before or near the induction phase-change window, declines thereafter, and recovers in the final observed interval at all three scales. This temporal organization distinguishes the relational measure from induction scores and from the analogy trajectory. It does not show that relational structure is a causal foundation for induction circuitry, nor that the same mechanism drives the early peak, subsequent decline, and final recovery.

The new controls sharpen where mechanism and cross-layer interpretations stop. Five-checkpoint zero ablation does not support a simple account in which the measured top-10 induction heads immediately produce either pre-specified dynamic contrast. The small pointwise effects and variability across random sets instead leave the mechanism open, including indirect training-history explanations. Cross-layer profiles reconstruct target representations descriptively, but they do not yield positive held-out residual R² beyond direct-ridge prediction. The two findings are boundaries on interpretation, not universal negative results: other components, nonlinear maps, and effects accumulated during training remain viable.

The fragment-boundary experiments serve a complementary role. Composition is not adequately summarized as either present or absent. Raw directional alignment has a right tail, aggregate additive gains are small and decline in the final interval, and per-chain oracle gains are frequently negative. The bridge likewise resists a single installation narrative: semantic specificity passes at 410M at both formal checkpoints, fails at 160M, and passes at 1B only at the final formal checkpoint. Phase- and scale-dependent interface is therefore an empirical description of the complete decision pattern, while raw effect sizes and descriptive trajectories provide additional, non-equivalent readings.

Against Table 1, P1 is supported only within the finite linear operationalization; P2 is held-out generalization rather than categorical uniqueness; P3 combines temporal dissociation with bounded local interventions; P4 remains descriptive at the cross-layer level and negative under the tested residual increment; P5 is estimand-dependent and heterogeneous; and P6 is a limited geometry-to-use result rather than a behavioral formulation of enriched composition. The methodological stance is to import a precise mathematical question and then measure where its operational instantiation holds and where it fails. The most portable products are the split-A-only protocol, the centering lesson, and the control ladder.

These results have three implications for empirical work. First, a capability curve and a representational-organization curve need not share a developmental chronology; our analogy result demonstrates this distinction without licensing a claim about all benchmarks. Second, temporal coincidence with the induction window is not sufficient mechanism evidence, and immediate ablation at selected checkpoints cannot substitute for training-time interventions. Third, high cross-layer transfer should be paired with an explicit incremental question: descriptive reconstruction and information beyond direct-linear prediction are different quantities. For category-theoretic work on language, our results supply an internal-representation measurement program whose limits are reported as part of the result rather than treated as exceptions to a preferred narrative.

The mechanistic cause of the installation-window and late geometric changes remains unidentified. Training-time interventions, broader component ablations, and upstream circuit tracing are natural next steps. Multi-seed replication, a second concept set, 70M bridge measurements, denser late-training checkpoints, and larger-scale interface trajectories would test external validity. Nonlinear residual maps with nested tuning could clarify the cross-layer null result. Finally, behavioral relations based on conditional probabilities remain a second-phase project beyond the present geometric fragment and limited unembedding readout.

## 7. Limitations

Our external validity is bounded by one training run per model, English single-token concepts, 17 categories, and a single static architecture. The main developmental suite reaches 410M, cross-layer and composition analyses cover only 70M/160M, and the bridge extends to 1B but leaves 70M untested. Cross-seed stability reported for Pythia learning phases mitigates but does not close the single-run gap. All bootstrap intervals resample concepts, chains, or words rather than training runs. Per-category summaries contain only five or six held-out words and are descriptive.

The final observed interval is sparsely sampled. No main-suite checkpoints exist between 64000 and 143000, and bridge gaps extend from 2000 to 143000 at 160M/410M and from 64000 to 143000 at 1B. Step 143000 is the public training endpoint, not an asymptotic point. Effective-rank analyses describe all-400 geometry with split-A sensitivity; they cannot distinguish a consolidated relational core from continuing rank concentration. The Pythia greedy battery is final-A-referenced and post-hoc, and the late contrasts are exploratory.

The intervention design identifies only immediate contributions of the measured top-10 heads under zero ablation at five checkpoints. It does not exclude other heads, distributed components, interactions, or indirect training-history drivers. Random-head sets themselves vary, and non-significant interactions are not equivalence proofs. Legacy mean-ablation and top-k results are auxiliary and do not overcome this identification boundary.

Cross-layer residualization controls only direct-ridge predictability under the specified cross-fitting protocol. Negative held-out R² does not exclude nonlinear increments or alternative operationalizations of relational information. The RBF comparison uses one median-heuristic configuration without nested tuning. Neither result supports a universal statement about redundancy or readout adequacy.

Composition covers one WordNet relation, inherits first-sense and chain-construction noise, and distinguishes aggregate from per-chain estimands rather than measuring every form of composition. The bridge contains 45 ambiguous and 12 control words and a limited sentence grid. Its unembedding projection is descriptive and control-free, and magnitude underprediction indicates that directional predictability does not determine representational change. Together, these constraints bound the claims to the measured models, concepts, interventions, and operational definitions.

## Data and Code Availability

Versioned v2 metrics, figure-generation code, validation checks, and the detailed revision plan are included in the project workspace. The analysis map in `README.md` identifies the exact JSON artifact behind each figure and results section. A public repository URL and archival DOI will be inserted when the release is published; no repository or DOI is asserted here before that release.

## References

- Biderman, S., et al. (2023). Pythia: A suite for analyzing large language models across training and scaling. *ICML 2023*. arXiv:2304.01373.
- Bradley, T.-D., Gastaldi, J. L., & Terilla, J. (2024). The structure of meaning in language: Parallel narratives in linear algebra and category theory. *Notices of the AMS*, 71(2), 174–185.
- Bradley, T.-D., Terilla, J., & Vlassopoulos, Y. (2022). An enriched category theory of language: From syntax to semantics. *La Matematica*, 1(2), 551–580. arXiv:2106.07890.
- Bradley, T.-D., & Vigneaux, J. P. (2025). The magnitude of categories of texts enriched by language models. arXiv:2501.06662.
- Chen, A., Shwartz-Ziv, R., Cho, K., Leavitt, M. L., & Saphra, N. (2024). Sudden drops in the loss: Syntax acquisition, phase transitions, and simplicity bias in MLMs. *ICLR 2024*. arXiv:2309.07311.
- Chen, L., Liao, H., & Hu, X. (2026). A quantum duality for grokking transformers. arXiv:2611.37934.
- Fellbaum, C. (Ed.). (1998). *WordNet: An Electronic Lexical Database*. MIT Press.
- Firth, J. R. (1957). A synopsis of linguistic theory 1930–1955. In *Studies in Linguistic Analysis*.
- Gaubert, S., & Vlassopoulos, Y. (2024). Directed metric structures arising in large language models. arXiv:2405.12264.
- Gopalani, S., & Hu, X. (2025). What happens during the loss plateau? Understanding abrupt learning in transformers. *NeurIPS 2025*. arXiv:2506.13688.
- Grand, G., et al. (2022). Semantic projection recovers rich human knowledge. *Nature Human Behaviour*, 6.
- Gröger, F., Wen, S., & Brbić, M. (2026). Revisiting the Platonic representation hypothesis: An Aristotelian view. *ICML 2026*. arXiv:2602.14486.
- Hashimoto, T. B., Alvarez-Melis, D., & Jaakkola, T. S. (2016). Word embeddings as metric recovery in semantic spaces. *TACL*, 4.
- Hernandez, E., et al. (2024). Linearity of relation decoding in transformer language models. *ICLR 2024*. arXiv:2308.09124.
- Hoogland, J., Wang, G., Farrugia-Roberts, M., Carroll, L., Wei, S., & Murfet, D. (2024). The developmental landscape of in-context learning. arXiv:2402.02364.
- Huang, Y., Huang, C., Feng, D., Lei, W., & Lv, J. (2025). Cross-model transferability among large language models on the platonic representations of concepts. *ACL 2025*. arXiv:2501.02009.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic representation hypothesis. *ICML 2024*. arXiv:2405.07987.
- Levy, O., & Goldberg, Y. (2014). Neural word embedding as implicit matrix factorization. *NeurIPS 2014*.
- Lu, J., Wang, H., Yang, K., Zhang, Y., Jenni, S., & Fu, Y. (2026). The Indra representation hypothesis for multimodal alignment. arXiv:2604.04496.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. *ICLR 2013 Workshop*. arXiv:1301.3781.
- Nanda, N., & Bloom, J. (2022). TransformerLens. https://github.com/TransformerLensOrg/TransformerLens.
- Nava, A., & Wyart, M. (2026). Hierarchical concept geometry in language models emerges from word co-occurrence. arXiv:2605.23821.
- Olsson, C., et al. (2022). In-context learning and induction heads. *Transformer Circuits Thread*. arXiv:2209.11895.
- Paccanaro, A., & Hinton, G. E. (2002). Learning distributed representations of concepts using linear relational embedding. *IEEE Transactions on Knowledge and Data Engineering*, 14(2).
- Park, K., Choe, Y. J., & Veitch, V. (2024). The linear representation hypothesis and the geometry of large language models. *ICML 2024*. arXiv:2311.03658.
- Park, K., Choe, Y. J., Jiang, Y., & Veitch, V. (2025). The geometry of categorical and hierarchical concepts in large language models. *ICLR 2025*. arXiv:2406.01506.
- Pennington, J., Socher, R., & Manning, C. (2014). GloVe: Global vectors for word representation. *EMNLP 2014*.
- Sakata, M., Ito, T., Yokoi, S., Inui, K., & Heinzerling, B. (2026). Linear representations of hierarchical concepts in language models. arXiv:2604.07886.
- van der Wal, O., et al. (2025). PolyPythias: Stability and outliers across fifty language model pre-training runs. arXiv:2503.09543.
- Wierzbicka, A. (1996). *Semantics: Primes and Universals*. Oxford University Press.
