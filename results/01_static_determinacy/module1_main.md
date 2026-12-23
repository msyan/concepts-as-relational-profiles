# Module 1 — Relational-Shadow Reconstruction (core experiment)

**Question (YSH-v2)**: is a concept's representation determined by its relational
profile? A single shared ridge map R: profile -> representation is fit on concept
set A (315 words) and applied zero-shot to held-out set B
(85 words). GPT-2 small, protocol B, alpha=1.0,
seed 42, float32. 400 concepts in 17 stratified categories; probe sets disjoint
from concepts (notes §8.5). **All headline numbers are centered** (per-layer
concept-mean subtracted) — see the confound section for why this is mandatory.

## The anisotropy confound (discovery that shaped this module)

![confound](module1_confound.png)

On raw (uncentered) representations the reconstruction metric is **vacuous**:
concepts live in a narrow cone (mean pairwise cos ~0.7-0.93 across layers), so
predicting the cone-mean direction earns cos ~0.97 without using any relational
information. Proof: the shuffled-profile control — which must fail if the metric
is sensitive to relational structure — scored 0.975;
a randomly initialized model scored 1.000; greedy
ambiguity could not move. After centering (subtracting the per-layer
concept-distribution mean), the shuffled control collapses to
0.021 and the trained model retains 0.515 — the metric now
tracks relational determination. (Random-init stays high at 0.581 for a different,
instructive reason: its geometry is so low-rank that 50 probes suffice — see the
control ladder below.) This is the static counterpart of module 2's
collapse confound, controlled by the same logic: separate the shared-direction
component before reading anything into reconstruction quality.

| highfreq n=50, layer 11 | zero-shot B | shuffled | random-init |
|---|---|---|---|
| raw metric | 0.976 | 0.975 | 1.000 |
| centered metric (ours) | 0.515 | 0.021 | 0.581 |

## Main result: probe-efficiency curve (layer 11, centered)

![efficiency](module1_efficiency.png)

| strategy | n for cos≥0.5 | n for cos≥0.8 | best cos (L11) |
|---|---|---|---|
| random words (lower bound) | n=20 | n=500 | 0.804 |
| high-frequency words | n=50 | — | 0.774 |
| NSM semantic primes | n=50 | — | 0.559 |
| greedy (ambiguity reduction) | n=20 | — | 0.731 |
| PCA directions (ceiling) | n=10 | n=100 | 0.890 |

Non-trivial regime: n ≪ 768 (frame theory makes n→768 success trivial); also
n > 315 = train-set size enters the interpolative regime — the
informative part of the curve is small n.

Strategy ordering (GPT-2 small): random words are the most probe-efficient word
strategy, ahead of high-frequency and NSM primes at matched n — directional
*coverage* of the representation space beats linguistic specialness. NSM primes
cluster in function-word-like regions and cover it poorly. The NSM-as-generators
hypothesis is therefore NOT supported at this scale; it should be re-examined on
the larger module-2 models before any cross-disciplinary claim is made.

## Per-layer trajectory (n = 50, centered)

![perlayer](module1_perlayer.png)

## Heatmap: layer x n (highfreq, centered)

![heatmap](module1_heatmap_highfreq.png)

## Controls (centered, highfreq n=50, layer 11)

| condition | zero-shot cos | interpretation |
|---|---|---|
| main: trained GPT-2, zero-shot B | 0.515 | the headline number |
| fit on A itself (capacity reference) | 0.579 | small A/B gap -> the shared map generalizes (universality evidence) |
| shuffled profiles | 0.021 | leakage control — fails correctly, so the map does use relational structure |
| i.i.d. Gaussian synthetic | 0.117 | what max-entropy 768-dim geometry yields (~sqrt(n/d)); trained model is far above |
| random-init model | 0.581 | NOT a lower bound: degenerate low-rank geometry is *easier* to reconstruct; easy reconstruction is not, alone, evidence of relational organization |
| GloVe 300d highfreq@50 (centered) | 0.449 |
| GloVe 300d random@50 (centered) | 0.557 |
| GloVe 300d nsm@50 (centered) | 0.501 |
| GloVe 300d highfreq@50 (raw) | 0.496 |
| GloVe 300d random@50 (raw) | 0.602 |
| GloVe 300d nsm@50 (raw) | 0.542 |

Reading the control ladder: shuffled proves the map exploits relational
information; the Gaussian baseline prices the best-case random-feature luck;
random-init shows degenerate geometry inflates the metric — hence the honest
claim is comparative: at matched n, trained representations sit far above the
max-entropy baseline and on par with GloVe (below), i.e. distributional
semantics is relationally determined at multiple representation levels (a
hierarchy, not a binary).

GloVe note (Levy & Goldberg 2014): static embeddings are (approximately) implicit
factorizations of a co-occurrence matrix, so strong GloVe Yoneda-ness is the
expected *feature* — it relocates our claim to contextual LLM representations,
generators, zero-shot universality, and training emergence.

## Greedy probes (Relational Shadow algorithm)

Objective: smooth ambiguity proxy on centered profiles, reference layer 11.
First 20 selected: bank, damage, industrial, hot, space, download, bathroom, hate, tip, land, royal, multi, diet, wedding, squad, holiday, stand, sports, wake, worst

## What transfers to module 2 (frozen-config candidates)

- probe set: "高频100 + NSM65" mixed (notes §3 decision), with this module's
  efficiency numbers guiding the n choice;
- metric: **centered** zero-shot reconstruction cosine, ridge alpha=1.0,
  refit per checkpoint, fixed seed. Centering reference: per-checkpoint concept mean;
- controls replayed per checkpoint: shuffled profiles + collapse companion curve.

Raw numbers: `results/01_static_determinacy/module1_metrics.json`.

## 术语与阅读指南（2026-09-22 补）

- **YSH-v2（Yoneda-Style Hypothesis v2）**：本项目的操作化假设，正式陈述在 notes §4 模块1节。定义：存在 probe 集 p₁,…,p_n 与**单个共享映射** R，使任意概念 t 的表示 h_t 可由其标量关系档案 φ(t) = [cos(h_t,h_p₁),…,cos(h_t,h_pₙ)] ∈ Rⁿ 重构，即 R(φ(t)) ≈ h_t（本模块中 R 为 ridge 回归 Rⁿ→R⁷⁶⁸），且 R 对训练中未见过的概念同样成立（A 集拟合、B 集零样本）。名称来自 Yoneda 引理：对象由它与其他所有对象的关系 Hom(−,X) 唯一决定。
- **表示（representation，h_w）**：词 w 的隐状态向量（GPT-2 small：768 维），协议B提取（12 模板均值 × 目标词 token span 均值 × resid_post；定义见模块0报告术语表）。**表示本身不是余弦相似度**。
- **关系档案 / profile（φ(c)）**：概念 c 的表示与 n 个 probe 表示的余弦相似度组成的 n 维向量 [cos(h_c,h_p₁),…,cos(h_c,h_pₙ)]——Hom(−,X) 的类比物，是重构的**输入**。
- **重构（reconstruction）**：ridge 回归 R: Rⁿ→R⁷⁶⁸（alpha=1.0），在概念集 A（315 词）上拟合 φ→h，零样本应用于留出集 B（85 词）。**被重构的对象是概念自己的隐状态**；指标 = B 上预测表示与真实表示的平均余弦（中心化后）。
- **训练过程（ridge 拟合）**：sklearn `Ridge(alpha=1.0)`，闭式解 W = (Φ_AᵀΦ_A + αI)⁻¹Φ_AᵀH_A——没有梯度下降、没有 epoch，一次线性求解即得。每个（策略 × n × 层）组合各自独立拟合一个 W；B 集概念从不参与拟合。seed 42 固定 A/B 划分、打乱对照的置换、随机 probe 抽样与合成高斯数据。
- **零样本（zero-shot）**：R 只在 A 上训练，B 的概念从未参与拟合——检验"关系 → 表示"是否为普遍规则，而非逐概念记忆。
- **中心化（centering）**：逐层减去概念分布均值 mu（400 个概念在该层的表示均值）；概念与 probe 的表示都减同一个 mu，再用中心化后的表示计算 profile（余弦）。不做则指标空虚（见 confound 节）：窄锥几何下"猜锥心方向"即得 cos≈0.97。
- **各向异性（anisotropy）/ 窄锥**：LLM 表示挤在窄锥内（层间平均两两余弦 0.7–0.93），共享一个 dominant 共同方向。本模块的混淆来源，也是模块2坍缩曲线的静态对应物。
- **五种 probe 选择策略**（注意是 5 种**策略**，不是 5 个 probe）：random（随机词，下限）、highfreq（高频词）、nsm（NSM 语义 primes）、greedy（贪心减歧义，Relational Shadow 算法）、pca（表示空间的 PCA 方向——不是词，仅作人工天花板）。
- **NSM（Natural Semantic Metalanguage，自然语义元语言）**：Wierzbicka/Goddard 的语义学理论：所有概念由约 65 个语义 primes（SOMEONE、GOOD、THINK、BECAUSE 等）生成。"NSM-as-generators"假说 = 用 primes 做 probe 应最省。本模块在 GPT-2 规模不支持（0.559 垫底），模块2复查前不做跨学科声明。
- **对照阶梯（control ladder）怎么读**：shuffled（打乱 profile）必须失败 → 映射确实利用了关系信息；i.i.d. Gaussian 锚定随机几何的水平（实测 0.117；理论量级参照 √(n/d)≈0.26）——训练模型远高于此；random-init 是反证——退化低秩几何让重构更容易，故"易重构"本身不是关系组织的证据；fit-on-A（0.579）与零样本 B（0.515）差距小 → 共享映射普适。
- **非平凡区间**：n→768 时 frame theory 保证成功（平凡）；n>315（A 集大小）进入插值区；**有信息的读数在小 n**。
- **逐层轨迹（n=50）**：5 种策略都随深度上升，但非严格单调——L0→L10 缓升/平台，L11 明显跳升：highfreq 0.34→0.51、random 0.48→0.60、nsm 0.42→0.56、greedy 0.50→0.64、pca 0.63→0.74。读法：关系决定性随深度增强，末层最强。
- **策略排序的精确表述**：小 n 处 random 与 greedy 并列最快（均 n=20 达 cos≥0.5）；n=50 时 greedy（0.64）略高于 random（0.60）；random 可扩到 n=500 取得词策略最高值（0.804）；二者均优于 highfreq 与 nsm；pca 是人工天花板（n=100 达 cos≥0.8，best 0.890）。
