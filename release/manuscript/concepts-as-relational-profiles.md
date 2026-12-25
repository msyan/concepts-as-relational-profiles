# Concepts as Relational Profiles: An Exploratory Study of Directional Decodability and Language-Model Training Dynamics

_Mengshi Yan · msyan@pku.edu.cn · Public research report · 2026-12-23 · Not peer reviewed_

_Code and frozen results: https://github.com/msyan/concepts-as-relational-profiles · Archival DOI: 10.5281/zenodo.25550935_

## Abstract

Can a concept’s internal representation be recovered from its relations to other concepts? We study this question through a finite, Yoneda-inspired operationalization. A concept is summarized by cosine similarities to a fixed probe set, and one shared ridge readout is trained on split A and applied to held-out concepts in split B. We call the resulting score held-out directional relational decodability: it is the cosine between predicted and centered target representations, measures direction rather than magnitude, and does not establish recovery of complete concept information. Split-A-only centering is essential. On GPT-2 small, centered held-out reconstruction reaches 0.5186 with 50 high-frequency probes, compared with 0.0352 for shuffled profiles; without centering, shuffled profiles reach 0.9753. Random initialization nevertheless scores 0.5842, showing that easy reconstruction is not itself evidence of trained semantic organization. Across 18 checkpoints of Pythia-70M/160M/410M, we observe an early peak, a later valley, and a partial late rebound. These trajectories are descriptive observations from one training run per scale, not independent replication of a general developmental phenomenon. Secondary studies bound mechanistic, cross-layer, compositional, and contextual interpretations and are reported with their design limitations. The most portable products are the inductive protocol, the centering lesson, the control ladder, and a reproducible hypothesis for independent testing.

**Keywords:** language-model interpretability, relational representations, directional decodability, training dynamics, Yoneda embedding, Pythia

![Graphical abstract of the relational-profile protocol, central results, and evidential boundaries](../figures/graphical_abstract.png)

**Graphical abstract.** Finite relational profiles are mapped to held-out representations through split-A-only centering and a shared readout. The release emphasizes the preprocessing lesson, the exploratory developmental pattern, and the limits of the evidence.

## 1. Introduction

“You shall know a word by the company it keeps.” Firth’s dictum (Firth, 1957) is a foundational statement of distributional semantics. The Yoneda lemma offers a mathematical counterpart: an object is determined, up to isomorphism, by its web of relations to other objects. Related constructions have been formalized for corpora and text-continuation probabilities (Bradley et al., 2022; Gaubert and Vlassopoulos, 2024), while relational profiles have been used for cross-model and cross-modal alignment (Lu et al., 2026). Our question is narrower and empirical: inside a trained language model, how much directional information about a concept representation can a finite set of relations make linearly accessible, and how does this property change during training?

We do not test whether a language model “satisfies Yoneda.” A mathematical theorem is not an empirical hypothesis about a neural network, and our measurements contain no morphism directionality, composition law, or associativity. Instead, the metric fragment of Yoneda supplies a question form. A full distance profile determines a point in principle; the information recoverable from a finite probe set through one shared linear map is an empirical matter outside the lemma. The name Yoneda therefore identifies the motivation and mathematical boundary of the study, not a theorem that our experiments confirm.

This report makes three central contributions. First, it defines an inductive relational-decodability protocol in which held-out concepts influence neither centering nor fitting. Second, it demonstrates why this control matters: an uncentered score can look nearly perfect even when concept–profile correspondences are shuffled. Third, it documents a non-monotonic trajectory across three Pythia scales as a descriptive result and a target for independent replication. Additional experiments examine local induction-head ablations, cross-layer transfer, relational composition, and contextual drift. We retain these as secondary studies because their controls and identification are weaker, not because negative or heterogeneous results should be hidden.

The evidential stance is deliberately bounded. The headline metric does not reconstruct vector norms, random initialization can outperform a trained model, and the current experiments do not separate semantic correspondence from every form of generic low-dimensional compressibility. Each model size contributes one training run, and bootstrap intervals resample concepts rather than runs. We therefore offer a measurement instrument, a methodological caution, and a developmental hypothesis—not a general law of representation learning or a completed mechanistic account.

## 2. Related Work

Linear and relational structure in learned representations has several precedents. Paccanaro and Hinton (2002) learned linear relational embeddings, word2vec popularized relational directions (Mikolov et al., 2013), and Levy and Goldberg (2014) showed that SGNS implicitly factorizes a pointwise mutual-information matrix. For static embeddings, a close connection between co-occurrence relations and geometry is therefore expected; GloVe is a distributional reference rather than an adversarial control (Pennington et al., 2014). In language models, Hernandez et al. (2024) decode relations linearly, and Park et al. (2024) formalize a linear representation hypothesis. Our shared ridge readout is related to these decoders, but we use it to measure held-out directional reconstruction, its training trajectory, and the limits of that measurement. Work on categorical and hierarchical concept geometry further motivates the distinction between raw relational alignment and additive composition (Park et al., 2025; Sakata et al., 2026; Nava and Wyart, 2026).

Research on convergent representations provides a complementary context. The Platonic Representation Hypothesis proposes that capable models converge toward a shared statistical model of reality, with alignment often measured through similarity structure (Huh et al., 2024). Linear transformations can transfer concept representations across models (Huang et al., 2025), although calibration results complicate stronger readings (Gröger et al., 2026). Our cross-layer analysis is a model-internal diagnostic, not a direct test of cross-model convergence. Semantic spaces have also been recovered from human relational judgments, showing that relational information can support reconstruction outside language-model activations (Hashimoto et al., 2016; Grand et al., 2022).

The developmental coordinate frame comes from research on induction heads and openly checkpointed models. Olsson et al. (2022) localize a phase change in in-context learning, and Pythia provides public training checkpoints for studying dynamics across scale (Biderman et al., 2023). Related work has examined developmental stages, abrupt learning, and training instabilities in several settings (Hoogland et al., 2024; Chen et al., 2024; Gopalani and Hu, 2025). PolyPythias reports substantial cross-seed stability alongside outliers (van der Wal et al., 2025), which motivates replication but does not substitute for it. Chen, Liao, and Hu (2026) analyze grokking through a different object, method, and task; their work does not establish the trajectory observed here.

Category-theoretic accounts of language supply the closest mathematical framing. Bradley, Terilla, and Vlassopoulos (2022) pass from text-continuation probabilities to an enriched category of semantic copresheaves, with later work on magnitude and accessible positioning (Bradley and Vigneaux, 2025; Bradley et al., 2024). Gaubert and Vlassopoulos (2024) derive directed metric structures from next-token probabilities. The Indra representation hypothesis defines samples through enriched Yoneda profiles for training-free alignment (Lu et al., 2026). We instead study concepts within one model’s hidden-state geometry and measure what a finite linear operationalization does and does not recover. The association between Yoneda and distributional semantics is not itself our novelty claim; our increment is the inductive protocol, control ladder, exploratory dynamics, and explicit boundary measurements.

## 3. Operational Framework

### 3.1 From the metric fragment to a finite measurement

A Lawvere metric space is enriched over the non-negative extended reals: objects are points, hom-objects are distances, and composition is the triangle inequality. For symmetric metric spaces, enriched Yoneda specializes to the statement that a point is determined up to isometry by its distance profile, with the Kuratowski embedding as the corresponding construction. We anchor this fragment to angular distance, $d(x,y)=\arccos(\cos(x,y))$. Cosine similarity is not itself a metric, but it is monotonically equivalent to angular distance. Computations use cosine, while theoretical statements refer to the metric anchor.

For a concept $t$, let $h_t$ denote its residual-stream representation and let $p_1,\ldots,p_n$ be fixed probe concepts. After centering, the relational profile is

$$
\phi(t)=\left[\cos\left(\tilde h_t,\tilde h_{p_1}\right),\ldots,\cos\left(\tilde h_t,\tilde h_{p_n}\right)\right].
$$

Per layer and checkpoint, the center is estimated only on split A:

$$
\mu_A=\frac{1}{|A|}\sum_{t\in A}h_t,\qquad \tilde h_t=h_t-\mu_A.
$$

The same $\mu_A$ is subtracted from A, B, and probes. A shared ridge readout $R$ with regularization $\alpha=1.0$ is fitted from profiles to centered representations on A and applied without refitting to B. Neither B nor its statistics enter centering, probe selection, or ridge fitting.

The headline score is

$$
D_{\mathrm{dir}}=\frac{1}{|B|}\sum_{t\in B}
\cos\left(R(\phi(t)),\tilde h_t\right).
$$

For scoring, centered target and predicted vectors are interpreted through their normalized directions on a unit sphere. The ridge prediction need not have unit norm before this normalization. Consequently, $D_{\mathrm{dir}}$ measures directional linear decodability and discards magnitude. It does not measure full vector reconstruction, categorical uniqueness, recovery of all concept information, or a behavioral use of relational structure. We also report the same readout’s in-sample fit on A and the held-out/in-sample ratio as descriptive references, not theoretical upper bounds.

![Inductive relational-profile reconstruction protocol](../figures/fig1_schematic.png)

**Figure 1.** The split-A mean is subtracted from A, B, and probes. Held-out B concepts never enter centering, ridge fitting, or greedy probe selection. The output score evaluates only the direction of the predicted centered representation.

### 3.2 What held-out generalization means here

The concept set contains 400 English single-token concepts across 17 semantic categories. The splits are 315/85 for GPT-2 and 309/91 for Pythia. Because the split retains the same categories in training and evaluation, success supports generalization to unseen words from familiar categories. It does not establish generalization to entirely new conceptual domains. Multiple A/B splits and category-held-out evaluation remain necessary extensions.

The static headline uses 50 high-frequency probes. Pythia dynamics and contextual-drift experiments use a frozen mixed-136 set formed from high-frequency and Natural Semantic Metalanguage lists. Probe-efficiency analyses compare high-frequency, random, semantic-primitive, and greedy-coverage selections with a PCA reference. GPT-2 greedy ordering uses split-A final-layer profiles only. Pythia greedy ordering is selected on split A at step 143000 and frozen across checkpoints, making that battery final-A-referenced and post hoc rather than a preregistered across-training validation.

## 4. Experimental Setup

### 4.1 Models, representations, and companion measurements

Static experiments use GPT-2 small. The developmental suite studies Pythia-70M, 160M, and 410M at 18 checkpoints: 0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, and 143000. Each checkpoint belongs to one training run at that model size. Secondary studies cover Pythia-160M for induction ablation, 70M/160M for cross-layer and composition analyses, and 160M/410M/1B for contextual drift.

Under frozen Protocol B, a concept representation is the mean over 12 template instantiations, averaged over the target-token span. Residual-stream activations are extracted with TransformerLens (Nanda and Bloom, 2022), with no leading space in the template target slot. Protocol B attains split-half reliability 0.992. Default computations use float32 on CPU and seed 42; three random-head control sets use seeds 42, 43, and 44.

At each developmental checkpoint, companion measurements include induction-head scores, fixed-text representation collapse, fixed-text loss, and analogy accuracy on 8,380 re-filtered items. Two empirically localized windows coordinate descriptive comparisons: a representation-collapse confound window at steps 8–128 and an induction phase-change window at steps 512–2000. These windows do not constitute independent causal manipulations. Readings before step 32 are treated as geometric anchors rather than evidence of trained organization.

### 4.2 Controls and statistical scope

Shuffled profiles test correspondence leakage; random initialization and Gaussian geometry test degenerate ease of reconstruction; GloVe supplies a distributional reference; raw anisotropy and profile dispersion describe geometric reflections; and the probe battery tests resolution and selection artifacts. Secondary experiments add direct-ridge, shuffled, random-head, split-half, mismatched-profile, and random-direction controls as appropriate. The companion numerical appendix (`paper/appendix.md`) reports all conditions rather than only favorable comparisons.

Unless stated otherwise, intervals are 95% percentile bootstrap intervals from 10,000 resamples. Developmental contrasts resample the 91 held-out Pythia concepts in paired fashion; in-sample contrasts resample 309 A concepts; composition resamples 262 evaluation chains; and contextual-drift intervals resample bridge words. Ordinary contrasts use two-sided sign-tail p-values with a plus-one finite-resampling correction. These intervals quantify concept-, chain-, or word-sampling uncertainty only. They do not include training-seed variability, checkpoint-selection uncertainty, or uncertainty from the single fitted split.

Curve shapes, scale comparisons, and dissociations are descriptive. The 64000-to-143000 contrasts are post-hoc exploratory analyses. The two-segment elbow is a descriptive fit selected over grid splits on log-transformed steps, not an independently validated changepoint. Internally frozen criteria in the secondary studies are distinguished from external preregistration and from independent confirmation.

## 5. Central Results

### 5.1 Centering determines what the static score means

On GPT-2 small with 50 high-frequency probes, final-layer centered held-out directional decodability reaches 0.5186, compared with 0.0352 for shuffled profiles; the in-sample reference is 0.5784. A shared readout therefore generalizes above the correspondence control to unseen words from familiar categories. This is evidence for an inductive linear relation between finite profiles and representation directions under the measured split.

The uncentered comparison exposes the preprocessing problem. Uncentered held-out reconstruction reaches 0.9763, but uncentered shuffled profiles also reach 0.9753, and random initialization reaches 0.9997. A narrow common cone can make nearly any profile appear predictive when the mean direction dominates the score. Split-A-only centering removes this transductive shortcut without using held-out concepts to estimate the center.

**Table 1.** Static controls under split-A-only centering, with uncentered values shown to expose the preprocessing confound.

| Condition | Centered value | Uncentered value |
|---|---:|---:|
| Held-out B | 0.5186 | 0.9763 |
| In-sample A reference | 0.5784 | — |
| Shuffled profiles | 0.0352 | 0.9753 |
| Random initialization | 0.5842 | 0.9997 |
| Gaussian geometry | 0.1384 | — |
| GloVe, high-frequency-50 | 0.4552 | — |

Random initialization scores above trained GPT-2 under the centered protocol. This is not a paradox to be hidden and not a baseline that every meaningful semantic metric must beat. Degenerate low-rank geometry can make reconstruction easy, so a high score is not uniquely a trained-representation property. GloVe also performs well, as expected from its distributional lineage. Together with the strong PCA reference, these results show that generic geometry and compressibility contribute to the measurement. The present experiments do not yet isolate a specifically trained or specifically Yoneda-related semantic component beyond relational-feature linear probing.

![Static controls and probe-efficiency curves](../figures/fig3_static.png)

**Figure 2.** Panel A reports GPT-2 final-layer results for high-frequency-50. Random initialization is a degenerate-geometry counterexample rather than a baseline that must be beaten. Panel B shows held-out directional cosine as probe count varies. PCA is a reference rather than a word-selection strategy, and greedy ordering is selected on A only.

Probe efficiency separates directional coverage from linguistic specialness. At $n=20$, random and greedy probes reach 0.5088 and 0.5409, compared with 0.4481 for high-frequency and 0.4832 for semantic primitives. At $n=50$, the corresponding values are 0.6052, 0.6362, 0.5186, and 0.5626. Random-500 reaches 0.8046 and PCA-200 reaches 0.8903. Under this concept set and readout, directional coverage is more informative than the alleged special status of semantic primes; the results do not support Natural Semantic Metalanguage primitives as privileged generators of the representation space.

### 5.2 Three runs share a non-monotonic developmental shape

Final-layer directional decodability has the same broad non-monotonic organization at all three Pythia scales: an early peak before or near the left edge of the induction window, a later valley, and a partial late rebound. Table 2 gives the principal landmarks. The deepest single-point valley occurs at step 32000 for 70M, step 8000 for 160M, and step 16000 for 410M. Peak-to-valley decreases are 0.1249, 0.1713, and 0.2579, descriptively deepening with scale.

**Table 2.** Developmental landmarks under split-A-only centering. Final values remain below early peaks, so “partial late rebound” is more accurate than “recovery.” The elbow is a descriptive two-segment fit, not a validated changepoint.

| Model | Early peak | Later valley | Final observed value | Descriptive elbow |
|---|---:|---:|---:|---:|
| Pythia-70M | 0.7968 @128 | 0.6719 @32000 | 0.7081 @143000 | 2000 |
| Pythia-160M | 0.7842 @128 | 0.6129 @8000 | 0.6967 @143000 | 2000 |
| Pythia-410M | 0.8247 @256 | 0.5667 @16000 | 0.6029 @143000 | 2000 |

The pre-specified 128-versus-8000 paired contrasts are 0.1246 [0.1101, 0.1397] at 70M, 0.1713 [0.1519, 0.1905] at 160M, and 0.2106 [0.1933, 0.2270] at 410M, each with two-sided $p=2.000\times10^{-4}$ under concept resampling. These intervals do not incorporate run-level variation. The trajectory therefore establishes a pattern in these three particular runs, not a general developmental phenomenon across training runs.

**Table 3.** Post-hoc final-interval contrasts for step 143000 minus step 64000. Each cell reports the mean difference [95% CI] and two-sided p-value.

| Model | Directional decodability | In-sample reference | Generalization ratio |
|---|---:|---:|---:|
| 70M | +0.0232 [0.0033, 0.0439]; $p=0.0214$ | −0.0055 [−0.0138, 0.0030]; $p=0.1996$ | +0.0369 [0.0092, 0.0662]; $p=0.0088$ |
| 160M | +0.0390 [0.0127, 0.0646]; $p=0.0028$ | +0.0038 [−0.0093, 0.0164]; $p=0.5771$ | +0.0493 [0.0089, 0.0899]; $p=0.0138$ |
| 410M | +0.0203 [0.0137, 0.0268]; $p=2.000\times10^{-4}$ | +0.0089 [0.0057, 0.0121]; $p=2.000\times10^{-4}$ | +0.0185 [0.0079, 0.0293]; $p=0.0010$ |

Raw decodability increases in the final observed interval at all three scales, but final values remain substantially below their early peaks. The generalization ratio increases at all three scales without strengthening monotonically with model size. The concept cloud also undergoes further low-dimensional concentration, with a non-monotonic scale ordering. No main-suite checkpoints exist between 64000 and 143000, and step 143000 is the public training endpoint rather than an asymptotic point. The evidence supports an endpoint trend, not a consolidated final state.

![Three-scale developmental dynamics](../figures/fig2_dynamics.png)

**Figure 3.** Panel A shows final-layer held-out directional cosine with 95% concept-bootstrap intervals. Shading marks the collapse-confound and induction phase-change windows; the dashed line marks the descriptive step-2000 elbow. Panel B shows the held-out/in-sample generalization ratio, which is not an upper bound. Panel C shows participation-ratio sensitivity for split A and all 400 concepts. Intervals exclude training-seed uncertainty, and the final interval supports only an endpoint trend.

The fitted two-segment elbow is step 2000 at every scale, but this shared value should not be overinterpreted. The implementation fits exactly two straight lines on log-transformed steps and selects the best grid split. It does not estimate breakpoint uncertainty or compare one- and three-segment alternatives. Denser checkpoints around the proposed transition and late rebound, alternative changepoint models, and independent run replication are required before treating the elbow as a developmental transition in a stronger sense.

Directional decodability does not track the measured induction-score or analogy trajectories. Its early peak precedes or abuts the induction phase-change window and declines while induction scores increase. Analogy accuracy follows a different course. These descriptive dissociations show that a capability curve and a representational-organization curve need not share a chronology; they do not establish that relational structure causes induction circuitry or that the same mechanism drives the peak, decline, and rebound.

## 6. Secondary Studies and Boundaries

Four secondary suites examine interpretations that the central measurement cannot settle by itself. Their detailed methods, numerical results, and figures appear in Appendix A; complete trajectories and controls are available separately in the repository's numerical appendix (`paper/appendix.md`).

The induction-ablation suite measures immediate effects of zero-ablating checkpoint-specific top-10 heads in Pythia-160M. Effects on the two pre-specified dynamic contrasts are not detected, but the early “induction” heads have very low induction scores, some random control sets contain strong induction heads, and nonsignificant interactions are not equivalence evidence. The experiment therefore does not identify a local causal mechanism and does not establish that the relevant contributions are small.

The cross-layer suite finds descriptively substantial profile transfer but no positive held-out residual $R^2$ beyond the tested direct-ridge readout. This is a narrow increment question under one regularization protocol, not evidence that relational structure is universally redundant or absent. Nested regularization and jointly fitted alternatives are needed before drawing a stronger null conclusion.

The composition suite distinguishes raw two-step alignment, aggregate additive gain, and per-chain oracle gain on 262 WordNet hypernym chains. Raw alignment has a substantial right tail, but aggregate gains are small and per-chain outcomes are heterogeneous. The study covers one relation type, lacks a directly estimated two-level direction and mismatched direction-sum controls, and contains dependence through shared ancestors. It is a bounded case study rather than a general boundary of relational composition.

The contextual-drift suite asks whether a readout trained on neutral concepts predicts drift between ambiguous-word contexts. A frozen five-control criterion fails at 160M, passes at 410M, and changes from failure to passage at 1B at the two formal checkpoints. However, the bridge mixes readout-training and held-out words, the ambiguous and control groups differ in training membership and drift magnitude, and the unembedding projection is descriptive and control-free. These results motivate a corrected, fully held-out, drift-matched behavioral study; they do not yet demonstrate behavioral “use” of relational profiles.

## 7. Discussion

The central empirical result is modest but useful: a finite relational profile supports above-shuffle directional decoding for unseen words under an inductive split, and its measured trajectory is non-monotonic in three publicly checkpointed runs. The strongest methodological result is the demonstration that centering can change the meaning of the score rather than merely its numerical value. A reconstruction metric that assigns nearly identical success to true and shuffled correspondences is not measuring concept-specific relational structure, regardless of how impressive its headline value appears.

At the same time, above-shuffle decoding is not sufficient construct validation. Random initialization outperforms trained GPT-2, GloVe performs well, and PCA features outperform word probes. These observations suggest that the score partly measures generic low-dimensional compressibility. Geometry-matched nulls that preserve spectrum and anisotropy while disrupting semantic correspondence, several random initializations, multiple A/B splits, category-held-out tests, and an independent semantic criterion are needed to identify what the metric explains beyond that compressibility. Until such evidence exists, the Yoneda framing is mathematically careful but primarily motivational.

The developmental pattern is a hypothesis worth testing because it is specific and non-monotonic, not because three model sizes constitute independent training-run replication. Multi-seed trajectories must enter the uncertainty analysis before the peak, decline, and partial rebound can be generalized. Alternative changepoint models, breakpoint intervals, denser checkpoints, and robustness across concept splits, probe sets, and regularization choices would further clarify whether the descriptive organization survives reasonable analytical variation.

The secondary studies are most informative as a map of where interpretation becomes harder. Temporal coincidence is not mechanism evidence. Descriptive cross-layer transfer is not incremental information beyond a specified direct readout. Raw composition, aggregate gain, and per-chain advantage are different estimands. Predicting hidden-state drift is not equivalent to demonstrating a behavioral function. These distinctions are portable beyond the present Yoneda-inspired setting.

## 8. Limitations and Next Tests

The external validity of the central study is bounded by English single-token concepts, 17 retained categories, one static architecture, one training run per Pythia scale, and a single A/B split. The main developmental suite reaches 410M, and the contextual-drift suite extends to 1B but does not repair the central run-level limitation. Per-category summaries contain only five or six held-out words and are descriptive. Multiple random initializations and geometry-matched nulls are not yet available.

The experiments were conducted on a MacBook Pro with an Apple M3 Pro chip. This single-machine compute budget constrained the range of model scales, training runs, and interventions examined here. The reported results should therefore be read as a bounded empirical study rather than a comprehensive scaling analysis; independent replication on broader hardware remains necessary.

The metric evaluates cosine direction after centering and therefore ignores representation magnitude. The bridge’s substantial norm underprediction makes this limitation concrete. The present study also lacks an independent semantic criterion showing what the score predicts beyond generic geometry. A high value cannot be interpreted as full concept recovery, and a difference between checkpoints can combine changes in geometry, readout feasibility, and semantic organization.

The final observed interval is sparsely sampled, and the public training endpoint is not an asymptote. The Pythia greedy battery is final-A-referenced and post hoc. The two-segment elbow has no breakpoint interval or alternative-model comparison. Concept-bootstrap intervals can be numerically small while still omitting the largest source of scientific uncertainty: variation across independent training runs.

The intervention and secondary-study controls have additional scope limits. Induction ablation measures only immediate effects of selected heads under zero ablation, with imperfect head validation and random controls; nonsignificant interactions are not equivalence proofs. Cross-layer residualization uses one fixed regularization family and does not exclude nonlinear increments. Composition inherits WordNet sense and chain-construction noise and dependence among chains. Contextual drift mixes training membership and lacks drift-matched controls and an actual sense-disambiguation or next-token behavioral endpoint.

The highest-value next test is independent training-run replication of the complete developmental trajectory. The highest-value measurement work is a geometry-matched, spectrum-preserving null combined with category-held-out evaluation and an independent semantic endpoint. Corrected induction controls, nested cross-layer regularization, dependence-aware composition inference, and a fully held-out drift-matched behavioral bridge are the appropriate next steps for the secondary claims. We release the frozen metrics and analysis code so that these tests can be performed without repeating the entire extraction pipeline.

## AI Assistance

Kimi K3.1 was used extensively in this work. The author reviewed the outputs and takes responsibility for the final content.

## Data and Code Availability

The public repository at https://github.com/msyan/concepts-as-relational-profiles contains the manuscript sources, numerical appendix, publication figures, frozen vocabularies, versioned metrics, analysis code, and validation artifacts. Large model weights and regenerable representation caches are excluded; the figures and numerical appendix can be rebuilt from the frozen metrics without downloading those caches. The root analysis map links each principal claim to its evidence and source code. The archival release is available at 10.5281/zenodo.25550935. No peer-review status is implied by repository or archival availability.

## References

- Biderman, S., et al. (2023). Pythia: A suite for analyzing large language models across training and scaling. *ICML 2023*. https://arxiv.org/abs/2304.01373
- Bradley, T.-D., Gastaldi, J. L., & Terilla, J. (2024). The structure of meaning in language: Parallel narratives in linear algebra and category theory. *Notices of the AMS*, 71(2), 174–185.
- Bradley, T.-D., Terilla, J., & Vlassopoulos, Y. (2022). An enriched category theory of language: From syntax to semantics. *La Matematica*, 1(2), 551–580. https://arxiv.org/abs/2106.07890
- Bradley, T.-D., & Vigneaux, J. P. (2025). The magnitude of categories of texts enriched by language models. https://arxiv.org/abs/2501.06662
- Chen, A., Shwartz-Ziv, R., Cho, K., Leavitt, M. L., & Saphra, N. (2024). Sudden drops in the loss: Syntax acquisition, phase transitions, and simplicity bias in MLMs. *ICLR 2024*. https://arxiv.org/abs/2309.07311
- Chen, L., Liao, H., & Hu, X. (2026). A quantum duality for grokking transformers. https://arxiv.org/abs/2611.37934
- Fellbaum, C. (Ed.). (1998). *WordNet: An Electronic Lexical Database*. MIT Press.
- Firth, J. R. (1957). A synopsis of linguistic theory 1930–1955. In *Studies in Linguistic Analysis*.
- Gaubert, S., & Vlassopoulos, Y. (2024). Directed metric structures arising in large language models. https://arxiv.org/abs/2405.12264
- Gopalani, S., & Hu, X. (2025). What happens during the loss plateau? Understanding abrupt learning in transformers. *NeurIPS 2025*. https://arxiv.org/abs/2506.13688
- Grand, G., et al. (2022). Semantic projection recovers rich human knowledge. *Nature Human Behaviour*, 6.
- Gröger, F., Wen, S., & Brbić, M. (2026). Revisiting the Platonic representation hypothesis: An Aristotelian view. *ICML 2026*. https://arxiv.org/abs/2602.14486
- Hashimoto, T. B., Alvarez-Melis, D., & Jaakkola, T. S. (2016). Word embeddings as metric recovery in semantic spaces. *TACL*, 4.
- Hernandez, E., et al. (2024). Linearity of relation decoding in transformer language models. *ICLR 2024*. https://arxiv.org/abs/2308.09124
- Hoogland, J., Wang, G., Farrugia-Roberts, M., Carroll, L., Wei, S., & Murfet, D. (2024). The developmental landscape of in-context learning. https://arxiv.org/abs/2402.02364
- Huang, Y., Huang, C., Feng, D., Lei, W., & Lv, J. (2025). Cross-model transferability among large language models on the platonic representations of concepts. *ACL 2025*. https://arxiv.org/abs/2501.02009
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic representation hypothesis. *ICML 2024*. https://arxiv.org/abs/2405.07987
- Levy, O., & Goldberg, Y. (2014). Neural word embedding as implicit matrix factorization. *NeurIPS 2014*.
- Lu, J., Wang, H., Yang, K., Zhang, Y., Jenni, S., & Fu, Y. (2026). The Indra representation hypothesis for multimodal alignment. https://arxiv.org/abs/2604.04496
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. *ICLR 2013 Workshop*. https://arxiv.org/abs/1301.3781
- Nanda, N., & Bloom, J. (2022). TransformerLens. https://github.com/TransformerLensOrg/TransformerLens
- Nava, A., & Wyart, M. (2026). Hierarchical concept geometry in language models emerges from word co-occurrence. https://arxiv.org/abs/2605.23821
- Olsson, C., et al. (2022). In-context learning and induction heads. *Transformer Circuits Thread*. https://arxiv.org/abs/2209.11895
- Paccanaro, A., & Hinton, G. E. (2002). Learning distributed representations of concepts using linear relational embedding. *IEEE Transactions on Knowledge and Data Engineering*, 14(2).
- Park, K., Choe, Y. J., & Veitch, V. (2024). The linear representation hypothesis and the geometry of large language models. *ICML 2024*. https://arxiv.org/abs/2311.03658
- Park, K., Choe, Y. J., Jiang, Y., & Veitch, V. (2025). The geometry of categorical and hierarchical concepts in large language models. *ICLR 2025*. https://arxiv.org/abs/2406.01506
- Pennington, J., Socher, R., & Manning, C. (2014). GloVe: Global vectors for word representation. *EMNLP 2014*.
- Sakata, M., Ito, T., Yokoi, S., Inui, K., & Heinzerling, B. (2026). Linear representations of hierarchical concepts in language models. https://arxiv.org/abs/2604.07886
- van der Wal, O., et al. (2025). PolyPythias: Stability and outliers across fifty language model pre-training runs. https://arxiv.org/abs/2503.09543
- Wierzbicka, A. (1996). *Semantics: Primes and Universals*. Oxford University Press.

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
