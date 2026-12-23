# v2 论文草稿修订实施方案

> 日期：2026-12-10
> 状态：已完成。正文、附录、提纲、术语、范畴论定位、七张图和复现文档均已切换至 v2；UT1–UT7、论文审计 16/16、受保护哈希和 manifest 验收全部通过。
> 依据：`notes/intermediate_revision_plan.md`、`results_v2/`、`paper/`。
> 原则：v2 成为论文主口径；v1 实验结果和原始缓存保持冻结，不在实验目录原地覆盖。

## 1. 总体目标与叙事

本次不是局部数字替换，而是“v2 证据链整体切换 + 叙事强度重校准”。旧主线“结构先于机制—induction 因果否决—跨层坐标自由通过冗余控制”改为：

> 关系决定性可以在严格的归纳式协议下测量，并具有不同于 induction 和 analogy 指标的训练轨迹；但其机制来源、跨层增量信息、逐链组合收益和语境接口都有明确边界。

不需要新增模型前向。工作包括正文、附录、提纲、术语、范畴论定位、图表、参考文献和复现入口。

## 2. 冻结的科学边界

| 主题 | v2 可支持结论 | 禁止恢复的旧表述 |
|---|---|---|
| 静态 | GPT-2 末层 high-frequency-50：zero-shot 0.5186、in-sample reference 0.5784、shuffled 0.0352 | determinacy holds universally；fit_A 是严格 ceiling |
| 动力学 | 三尺度早期峰值、后续谷值、末段回升和 step-2000 elbow | 渐近结晶、稳定终态、analogy 全程单调 |
| 消融 | 所测 top-10 heads 在五时点的即时效应小；两个预固定动态交互未检测到非零贡献 | causal rejection of the training-dynamics driver |
| 跨层 | 描述性 profile 迁移存在；正 held-out residual R² 增量未获支持 | survives redundancy control、sufficient statistic、P4 confirmed |
| Composition | raw 右尾、aggregate 小增益且末段下降、逐链异质性并存 | 把 raw 右尾当作普遍逐链加法收益 |
| Bridge | 两个预指定点的 pass/fail 格局不变 | 1B late-emerging、规模普遍增强、其他点追认为正式判据 |

消融不能排除训练历史上的间接 driver。跨层 residual 结果不反证关系结构本身，只说明当前 profile 未展示超出 direct-ridge 预测的正 held-out R² 增量。

## 3. 全局协议与术语

1. 正文只使用 `results_v2/` 的 `center_scope=split_A` 结果。v1 `all_concepts` 只作 transductive/population-centering 敏感性口径。
2. 所有数字从版本化 JSON 提取，不从旧稿二次手抄。
3. 静态 headline 是 GPT-2 small、final layer、high-frequency、n=50；Pythia 主动力学和 bridge 使用 mixed-136。
4. Battery 是 high-frequency、random、NSM、greedy 四种词选取策略加 PCA 参考。
5. `fit_A` 统一为 in-sample fit/reference；`universality ratio` 改为 generalization ratio；direct map 统一为 direct-ridge reference。
6. `n=5` 只表示 step 143000 上五类读数均超过 0.5，不表示绝对充分或饱和。
7. 概念集称“400 个英文单 token 概念、17 类”，不统称 common nouns；类别中确有 verbs。
8. 默认 seed 42；随机头对照 seeds 42/43/44；跨层固定 5-fold cross-fitting 的 random_state=42。
9. 一般对比使用双侧 sign-tail + plus-one 校正；bridge 使用相应单侧判据，control-word 比较为 unpaired。不得出现 p=0。
10. 删除统一 CI 半宽 ±0.01–0.02；逐项给完整 CI，并说明区间不覆盖训练 seed。

## 4. 逐节修订

### 4.1 标题、摘要和 Introduction

标题可保留；更稳的备选为 *Relational Determinacy in Language Models: Developmental Dynamics and Boundary Tests*。

摘要约 220–250 词，依次包含：研究问题；split-A-only 协议；静态与三尺度动力学；五时点局部消融边界；跨层 residual 负结果和 composition 异质性；两个预指定点的 bridge 格局。删除 universal、causal rejection、same relational object confirmed 等强句。

Introduction 采用四段：问题来源；可测量性—训练时序—边界/接口三问；A-only 方法学价值；结果概览。四项贡献分别为：

1. 归纳式关系决定性协议、中心化混淆和对照阶梯。
2. 三尺度 18 点非单调动力学及描述性解耦。
3. 机制和跨层解释边界：即时消融小、direct-linear residual 增量未获支持。
4. Composition 和 geometry-to-use 的异质性、阶段与规模依赖。

### 4.2 Related Work

PRH 与跨层结果只作动机性类比。删除未经系统综述支持的优先权表述。线性、RBF 和 NSM 结论均限定于当前模型、数据和配置。Yoneda 提供问题形式，held-out regression 不是 uniqueness up to isomorphism 的实验验证。

### 4.3 Framework

明确每层、每 checkpoint 的 split-A 均值：

\[
\mu_A=|A|^{-1}\sum_{t\in A}h_t,\qquad \tilde h_t=h_t-\mu_A.
\]

同一均值应用于 A、B 和 probes，再计算 profile、拟合 A、评价 B。保留未中心化混淆：zero-shot 0.9763、shuffled 0.9753、random init 0.9997。

三个读数分别为 B 上 centered zero-shot cosine、in-sample reference 和 generalization ratio。删除“0.175 ≈ 0.12 + 0.06”的未定义加法分解，分别报告三种变化。

P1–P6 改为问题与证据状态：P1 是有限线性操作化支持；P2 只测 held-out generalization；P3 是时序与局部即时干预；P4 是描述性迁移和负增量控制；P5 区分三个 estimand；P6 是有限几何漂移和 unembedding readout。

### 4.4 Experimental Setup

写明概念集、模型、checkpoint、A/B 拆分和 probe 口径。GPT-2 greedy 只用 A；Pythia greedy 在 step 143000 的 A 上选择并冻结至其他时点，称 final-A-referenced post-hoc battery。曲线形状与解耦为描述性，64000→143000 为 post-hoc exploratory；bridge 正式判据只在 128/143000。补充分析状态表，区分 formal、descriptive、post-hoc 和 sensitivity。

### 4.5 Results §5.1：held-out 静态重构

第一段报告 0.5186、0.5784、0.0352、random init 0.5842、Gaussian 0.1384。random init 高于 trained model，说明重构容易度受退化几何影响。GloVe high-frequency/random/NSM 为 0.4552/0.5605/0.5056。

第二段报告 probe efficiency：n=20 时 random 0.5088、greedy 0.5409、high-frequency 0.4481、NSM 0.4832；n=50 时分别 0.6052、0.6362、0.5186、0.5626。最大可用 n 上 high-frequency-500 0.7747、random-500 0.8046、greedy-200 0.7325、NSM-50 0.5626、PCA-200 0.8903。结论限于当前 NSM 生成元假设。

RBF 移至稳健性节：三尺度两时点 RBF-minus-linear 为 −0.0830 至 −0.1383；固定 median-heuristic、无嵌套调参，不推广为非线性无益。

### 4.6 Results §5.2：三尺度动力学

| 模型 | 早期峰值 | 后期谷值 | 143000 | elbow |
|---|---:|---:|---:|---:|
| 70M | 0.7968 @128 | 0.6719 @32000 | 0.7081 | 2000 |
| 160M | 0.7842 @128 | 0.6129 @8000 | 0.6967 | 2000 |
| 410M | 0.8247 @256 | 0.5667 @16000 | 0.6029 | 2000 |

各自峰谷差为 0.1249/0.1713/0.2579；预固定 128-vs-8000 对比为 0.1246/0.1713/0.2106，二者不得混用。70M 8000-vs-143000 更新为 p=0.0014。

160M 同时报告 fit_A 0.8379→0.7137 和 ratio 0.9359→0.8587，不作加法分解。

末段结果：

| 模型 | Δ determinacy [95% CI] | Δ fit_A [95% CI] | Δ ratio [95% CI] |
|---|---|---|---|
| 70M | +0.0232 [0.0033, 0.0439] | −0.0055 [−0.0138, 0.0030] | +0.0369 [0.0092, 0.0662] |
| 160M | +0.0390 [0.0127, 0.0646] | +0.0038 [−0.0093, 0.0164] | +0.0493 [0.0089, 0.0899] |
| 410M | +0.0203 [0.0137, 0.0268] | +0.0089 [0.0057, 0.0121] | +0.0185 [0.0079, 0.0293] |

有效秩 all-400/split-A 分别为：70M 33.06→5.03 / 32.64→4.91；160M 19.05→3.16 / 19.59→3.07；410M 44.66→40.99 / 44.18→41.23。末点 ratio 为 0.9282/0.9669/0.8926，不随规模单调增大。只称 late low-dimensional concentration。

Battery 写为 step 143000、n=5 时五类读数在 70M/160M 均超过 0.5，范围 0.5283–0.6517。逐类结果只作描述性说明：160M 末点类别均值 0.569–0.789、spread 0.220，每类 5–6 个 B 词。

### 4.7 Results §5.3：解耦、稳健性与局部消融

160M 层平均 analogy accuracy 从 0.218 总体升至 0.528，有 4 次局部下降。结论限定于所测 analogy 指标，不推广为所有能力。

determinacy 与 raw concept-cloud anisotropy 的 Spearman 为 160M 0.022、70M −0.300；与 profile dispersion 的相关约 0.034/0.032。160M raw cloud 在 step 128 为 0.922、末点 0.986；70M 末点 0.989。旧 fixed-text-collapse 相关系数若无 v2 版本化结果则删除。

消融正文固定报告：五个 checkpoints；top-10 induction heads 和三组层匹配随机头；induction 逐点 Δ 范围 −0.00361 至 +0.00475；下降交互 +0.00068 [−0.0024, 0.0037]、p=0.6637；末段交互 +0.00392 [−0.0118, 0.0195]、p=0.6363。

同时交代 step 8000 的局部特异性、step 2000 只在 seed-42 复现的反向特异性、末段随机组交互 range 0.01054。结论只能是“未检测到所测头集合对两个预指定对比的即时贡献”，不能排除训练历史机制。完整 20 条件和旧 mean/top-k 辅助分析放附录。

### 4.8 Results §5.4：描述性跨层迁移与增量边界

描述性结果：off-diagonal/diagonal 0.846–0.939；early→late 减 late→early 0.023–0.106；160M step 143000 middle block 0.6848、final-as-target 0.5938、final-as-source 0.5373；profile/direct-ridge 比值 0.680–0.789。

主增量结果：10 个矩阵 residual R² 均值全部为负，范围 −0.1057 至 −0.0317；810 个非对角单元中 0 个的 95% CI 高于零。相对 shuffle 的改善只作辅助诊断，不等于相对零预测的正增量。删除 ceiling、sufficient statistic、rules out redundancy、P4 confirmed。

### 4.9 Results §5.5：三个 composition estimand

Raw：末点 160M 0.4172、70M 0.2766；中位数 0.6757/0.4322；raw >0.3 比例 67.6%/58.8%。右尾只描述 raw alignment。

Aggregate：末点 0.0130/0.0170；64000→143000 变化为 160M −0.00357 [−0.00685, −0.00033]、p=0.0314，70M −0.00919 [−0.01390, −0.00442]、p=0.0008。raw 同期 +0.0974（CI 不含零）和 +0.0260（CI 含零），raw 晚升不等于 additive composition 增强。

Oracle sensitivity：末点 mean −0.00345/−0.04746；负值比例 43.1%/63.4%；附录报告分位数，中位数 +0.00483/−0.01463。结论为 raw 对齐、aggregate 优势和逐链收益必须分开。

### 4.10 Results §5.6：bridge

正式表：

| 模型 | Step | Headline [95% CI] | Split-half floor (p) | Control words (p) | 判定 |
|---|---:|---|---|---|---|
| 160M | 128 | 0.7084 [0.6896, 0.7275] | 0.6961 (0.0643) | 0.7148 (0.6196) | FAIL |
| 160M | 143000 | 0.6278 [0.5602, 0.6953] | 0.5202 (0.0013) | 0.5567 (0.1129) | FAIL |
| 410M | 128 | 0.6945 [0.6723, 0.7160] | 0.6580 (0.0009) | 0.6366 (0.0009) | PASS |
| 410M | 143000 | 0.4584 [0.4261, 0.4899] | 0.3739 (9.999e-5) | 0.3187 (9.999e-5) | PASS |
| 1B | 128 | 0.6254 [0.6002, 0.6504] | 0.5871 (0.0012) | 0.6065 (0.2201) | FAIL |
| 1B | 143000 | 0.4519 [0.4171, 0.4866] | 0.3471 (9.999e-5) | 0.2844 (9.999e-5) | PASS |

1B 全 18 点和其他尺度非正式点均为描述性。143000 的规模有序只适用于 pass/fail 格局；raw headline 为 160M 0.6278、410M 0.4584、1B 0.4519，并不随规模增加。

160M behavioral readout 总体升至 0.8997，但 512→2000 回落；410M 为 0.7925@512→0.4779；1B 为 0.7694@512→0.4812。均无确认性对照。magnitude ratio 范围为 3.08–3.99、3.19–4.27、3.20–5.08。P6 不等于完整行为条件分布实验。

### 4.11 Discussion 与 Limitations

Discussion 四段：时序结论；机制和跨层边界；fragment 与接口边界；A-only 和对照阶梯的方法论意义。 analogy 含义限于当前指标，induction 含义限于“所测 top-10 heads 的即时作用不能解释两个对比”这一简单账户。不得写 P1/P2/P4 confirmed。

Limitations 拆成五段：外部效度；统计与末段外推；因果识别；跨层与读出；composition/bridge 任务边界。Future work 保留训练期干预、多种子、第二概念集、70M bridge、密集晚期 checkpoint 和行为关系实验，不列为本轮新增实验义务。

## 5. 图表、表格和附录

1. Protocol 图保留 A-only 流程，图注区分 static high-frequency-50 和 Pythia mixed-136。
2. Dynamics 图增加 induction/collapse 窗口、step-2000 elbow 和关键实际 checkpoint 标签；说明 CI、ratio 和有效秩口径。
3. Static 图注说明 GloVe high-frequency、random-init 反例和 PCA 参考。
4. Crosslayer 图以 residual R² 为主；gain over shuffle 只作诊断；图注写 0/810。
5. Bridge 只在 128/143000 标正式判定；behavioral 无确认性控制。
6. Composition 图注分别定义 raw、aggregate-max、oracle，并给负值比例。
7. Robustness 图将重复的有效秩面板改为两个动态交互森林图；有效秩留在 dynamics 图。
8. 正文图号按首次引用排列：Figure 1 protocol、Figure 2 static、Figure 3 dynamics、Figure 4 robustness/ablation、Figure 5 crosslayer、Figure 6 composition、Figure 7 bridge。源文件名可保留，但必须记录映射。
9. 新增 `paper/appendix.md`，包括协议词表；静态/动力学全表；20 个消融条件与头 scores；10 个跨层矩阵和 810 单元摘要；composition 分位数；1B 18 点五对照；记号和复现信息。不得保留悬空 Appendix。

## 6. 同步文件和状态

- `paper/main.md`：完整改为 v2 正文。
- `paper/outline.md`：同步章节、数据源、图表和 claim 强度。
- `paper/glossary.md`：同步 A-only、reference、ratio、battery 和因果边界。
- `paper/category_positioning.md`：删除 induction/跨层强结论和 monotonic composition。
- `results_v2/figures/figure_captions.md`、`src/v2_figures.py`：同步图形和自动图注。
- `README.md`：Analysis map 改为 v2 主入口，v1 为冻结历史。
- `notes/reproducibility.md`：v2 为论文主复现路径，测试说明更新为 UT1–UT7。
- 旧源码/报告模板中 ceiling、sufficient statistic 等表述标记 legacy 或修正。
- 哈希验收区分受保护实验输入和已授权论文更新；默认严格模式不变，正式 promotion 使用显式允许论文变更的模式。
- `paper_modified`、`paper_figures_modified` 由实际文件状态决定，不修改冻结 config。

## 7. 实施顺序

1. G0：落盘方案，建立 claim→JSON 映射，核对工作区。
2. G1：重写 Framework、Methods、Results，再写 Discussion、Introduction、Abstract。
3. G2：新增附录并同步提纲、术语、范畴论定位。
4. G3：更新图形与图注，重建 v2 图，提升为论文图。
5. G4：同步复现文档、参考文献、README 和产物状态。
6. G5：运行测试、图重建、哈希、报告、manifest、文本和交叉引用验收。

## 8. 最终验收

```bash
env/bin/python -m src.tests
env/bin/python -m src.v2_figures
env/bin/python -m src.v2_pipeline verify-hashes --allow-paper-promotion
env/bin/python -m src.v2_paper_audit
env/bin/python -m src.v2_report
env/bin/python -m src.v2_manifest
```

验收要求：

- 除明确 v1 对比外，不出现旧 headline、旧 CI 或混合协议。
- 不出现 p=0、in-sample/direct-linear ceiling、sufficient statistic、causal rejection、late-emerging、nonlinearity buys nothing。
- 所有 monotonic 逐处核查；non-monotonic 不受限制。
- Bridge 正式判定只在 128/143000；表格加粗只对应完整通过。
- 消融同时报告两个动态交互和随机组间变异。
- 跨层同时报告负 residual R² 和 shuffle 诊断的正确含义。
- Composition 同时报告 raw、aggregate、oracle 和负值比例。
- 所有 Figure、Table、Appendix 引用有实际目标。
- v1 实验输入和结果哈希不变；论文变更仅在显式 promotion 模式中被允许。
- 参考文献不保留未说明的作者或 venue 占位；仓库链接和 DOI 在公开发布前保留为明确的发布事项，不伪造。
