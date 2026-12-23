# Positioning: which Yoneda fragment do LLM representations instantiate?

> Status: v2 positioning notes for the framework and discussion. Terminology follows `glossary.md`; numerical evidence follows `../results_v2/`. The construct claim is **relational determinacy (Yoneda-inspired)**: Yoneda supplies precise localization, not an empirical theorem confirmation.

## The precise statement we measure

The classical Yoneda lemma says that an object is determined by its web of morphisms to other objects. A naive claim that “LLMs satisfy Yoneda” would therefore create a construct-validity problem: our metric contains no morphism directionality, categorical composition law, or associativity. The appropriate setting is instead a **Lawvere metric space**, a [0,∞]-enriched category in which objects are points, hom-objects are distances, and composition is the triangle inequality.

For metric spaces, enriched Yoneda specializes to a classical fact: a point is determined up to isometry by its distance profile \(x\mapsto d(x,-)\), and the corresponding embedding is the Kuratowski embedding. The metric anchor is angular distance \(d(x,y)=\arccos(\cos(x,y))\). Cosine similarity is not itself a metric, but it is monotonically equivalent to angular distance; computations use cosine and theoretical statements use the metric anchor.

The lemma licenses a precise question form. It does not say that a finite probe set is sufficient, that a linear readout can extract all available information, or that held-out regression verifies uniqueness up to isomorphism. Our experiments measure an **operational instantiation**: how much information a shared ridge readout recovers from a finite profile on concepts excluded from centering, fitting, and greedy selection. The absence of full categorical structure is the exact boundary of the instantiated fragment, not a defect to hide.

Prior category-theoretic accounts operate primarily on corpora or text-continuation probabilities. Bradley, Terilla, and Vlassopoulos (arXiv:2106.07890) and Bradley and Vigneaux (arXiv:2501.06662) construct enriched categories from text, while Gaubert and Vlassopoulos (arXiv:2405.12264) derive directed metric structures from next-token probabilities. Our work measures hidden-state geometry. Lu et al. (arXiv:2604.04496, 2026) define sample representations as enriched Yoneda profiles for training-free cross-model and cross-modal alignment. The goals are complementary: Indra uses profiles for alignment, whereas we measure held-out determinacy, developmental dynamics, and the limits of the interpretation within one model.

## What the v2 experiments establish inside the fragment

**Held-out relational reconstruction.** Under split-A-only centering, GPT-2 final-layer high-frequency-50 reconstruction reaches 0.5186 against 0.0352 for shuffled profiles, with an in-sample reference of 0.5784. This supports generalization of a shared readout within the finite linear operationalization. It does not establish categorical uniqueness or trained-only reconstruction: random initialization scores 0.5842 because degenerate geometry can make reconstruction easy.

**Developmental chronology.** Pythia-70M/160M/410M share an early peak, later valley, final-interval recovery, and step-2000 elbow. The early peak precedes or abuts the induction phase-change window. This is temporal priority and descriptive dissociation, not a causal foundation claim. The final interval co-occurs with further participation-ratio reduction and supports late low-dimensional concentration rather than an asymptotic final core.

**Bounded local mechanism.** Five-checkpoint zero ablation of the top-10 induction heads at 160M produces pointwise effects between −0.00361 and +0.00475. The two pre-specified dynamic interactions have intervals containing zero. The immediate measured-head contribution is therefore small, with no detectable contribution to those contrasts under this design. Training-history drivers, other components, and indirect effects remain open.

**Descriptive cross-layer transfer, without a positive direct-residual increment.** Off-diagonal profile transfer is substantial relative to diagonal means, and directional asymmetries are measurable. However, all ten matrices have negative mean off-diagonal held-out residual R² after direct-ridge cross-fitting, and zero of 810 off-diagonal cells has a 95% CI above zero. The data therefore do not support an exhaustive-information claim or the assertion that residual-stream redundancy has been excluded. Direct-ridge is a reference, not an arbitrary-readout upper bound, and the residual result does not disprove relational structure itself.

## Boundary tests: where the fragment stops

**Composition.** Raw composition has a right tail at step 143000: means are 0.4172 at 160M and 0.2766 at 70M, with medians 0.6757 and 0.4322. Aggregate additive gains are only 0.0130 and 0.0170 and decrease from 64000 to 143000. Per-chain oracle means are negative, and 43.1% and 63.4% of oracle gains are below zero. Raw alignment, aggregate additive gain, and per-chain oracle gain are different estimands; raw alignment cannot be used as evidence of universal per-chain additivity.

**Geometry to use.** The frozen five-control bridge criterion is evaluated formally only at steps 128 and 143000. It fails at 160M at both points, passes at 410M at both points, and fails at 1B at 128 but passes at 143000. Other checkpoints are descriptive. The final pass/fail configuration is ordered by scale, but raw headline cosines are not. The unembedding readout is descriptive and control-free, and magnitude is underpredicted. This is a limited geometry-to-use result, not a complete test of directed conditional-probability homs.

## Claims boundary for the discussion

We do not claim that LLM representation spaces are categories, that concepts satisfy full Yoneda, or that P1–P6 are theorem confirmations. The defensible claims are: (i) finite linear relational determinacy generalizes to held-out concepts under an inductive protocol; (ii) its developmental trajectory is non-monotonic and descriptively dissociated from the measured induction and analogy curves; (iii) immediate measured-head effects and direct-linear residual increments are bounded by explicit controls; and (iv) composition and geometry-to-use have estimand-, chain-, phase-, and scale-dependent boundaries. “Yoneda” names the enriched special case that makes the question precise; the empirical paper stands on its measurements and reported limitations.

## 术语与阅读指南

- **Lawvere 度量空间**：[0,∞]-enriched category；对象为点，hom 为距离，复合为三角不等式。
- **角距离锚**：d=arccos(cos)；余弦非度量但与其单调等价，计算使用余弦。
- **操作性实例化**：有限 probe + 共享 ridge + held-out 重构；不是“检验定理本身”。
- **in-sample reference / generalization ratio**：样本内参考与泛化比值；均非理论上界。
- **即时消融效应**：同 checkpoint 的 ablated−baseline，只适用于所测头、干预和阶段。
- **direct-ridge residual R²**：检验超出 direct-linear 的增量；当前结果未支持正 held-out 增量。
- **raw / aggregate / oracle**：分别描述 raw 对齐、聚合加法优势和逐链诊断，不得混用。
- **正式 bridge 判据**：只在 step 128/143000 应用；1B 全轨迹和其他点只作描述性结果。
- **末段低维集中**：只描述观察窗口内趋势，不表示稳定结晶或渐近终态。
