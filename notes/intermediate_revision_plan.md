# 中间路线修订实施方案（v2 提案）

> 日期：2026-12-09
> 状态：v2 实验、图表、验收与修订建议报告已完成；2026-12-10 已按 `notes/draft_revision_plan_v2.md` 完成正文、附录和论文图片切换。实施结果见 `results_v2/intermediate_revision_report.md`。
> 当前论文主口径为 `results_v2/` 与 `paper/` 的 v2；`results/` 和 v1 原始缓存继续保持冻结。本文件保留为实验与修订的原始实施方案。

## 1. 目标与复核结论

中间路线适合当前草稿，理由是：

1. 草稿的大多数点值和区间能准确追溯到冻结产物，不需要推倒重做。
2. 主要问题可拆成四类：文字错误、评估预处理不严格、因果/跨层推断过强、交付物不完整。
3. 原始表示缓存完整，A-only 重算、跨层增量控制和 composition/bridge 补充分析大多不需要新模型前向。
4. 少量时间序列 zero-ablation 提取能以较低成本显著改善机制证据。

但中间路线的目标不是不惜代价保住草稿中的所有强句。它应当回答：

- 清洗后的零样本协议是否仍支持主要静态和动力学结果？
- induction heads 在所测阶段的即时必要贡献及其动态交互是否仍然很小？
- relational profile 是否提供超出 direct-linear 跨层预测的增量信息？
- 在新证据下，摘要和讨论中的哪些表述可以保留、必须收窄或需要删除？

### 必须保留的科学边界

1. **五个时点的推理期消融仍不能排除训练历史上的间接 driver。** 即使动态交互很小，也只能支持“所测头集合在这些阶段的即时必要贡献及动态交互很小”，不能恢复全称的“causal rejection of the training-dynamics driver”。真正的训练历史因果排除需要训练期干预或同等的反事实设计，不在本路线内。
2. **跨层残差化只处理 direct-linear redundancy。** 正向增量结果不支持“排除一切残差流冗余”，只支持“profile 包含超出 direct-linear 预测的增量信息”。
3. **A-only 是更严格的归纳式评估。** 原全 400 概念中心化保留为 transductive/population-centering 敏感性口径，不称为完全零样本。
4. **最终 checkpoint 上选择的 greedy 顺序仍是 post-hoc reference。** 即使只用 A 选择，它仍利用未来 checkpoint 的信息；不能把整个 probe battery 改称预注册、跨训练阶段的验证性实验。主动力学继续以预先固定的 mixed-136 为主。
5. 单训练 run、英文单 token 概念、有限的 bridge 词集和 checkpoint 抽样等外推边界不因本路线消失。

## 2. 不在本路线内的工作

- 重新训练模型或做训练期 induction 干预。
- 扩展到多种子、第二概念集、70M bridge 或更大模型。
- 为所有 checkpoint 扩展 mean ablation 和 top-30 扫描。
- 为证明渐近结晶而增加密集晚期 checkpoint。
- 将 unembedding drift 升级成完整条件概率行为实验。
- 通过选择性报告新分析来维护原有叙事。

## 3. 工作流 A：文字和交付物修正

这些修正不依赖新实验，但最终统一在 v2 文稿中提交，避免与新数值混杂：

- 将 160M behavioral readout 和 analogy 的“monotonic”改为总体趋势及局部回落。
- 删除 1B 的“late-emerging”；将正式判据限定于预指定的 step 128/143000，其他点标为描述性。
- 静态 headline 明确为 GPT-2、high-frequency、n=50；mixed-136 用于 Pythia 主动力学和 bridge。
- 修正 per-category spread、NSM 交叉引用、`n<=5` 的阈值含义、CI 半宽和 bootstrap `p=0`。
- `fit_A` 统一改为 in-sample fit/reference，不再称严格 ceiling。
- 主结果写成“表示方向重构”，与 cosine 输入和评价保持一致。
- compositionality 区分 raw alignment、aggregate additive gain 和逐链诊断；纠正右尾/左尾解释。
- 收窄 P2/P4 的范畴论对账，不把 held-out 回归泛化等同于 uniqueness up to isomorphism。
- 补齐图注、附录、参考文献、仓库链接和 DOI 占位。

## 4. 工作流 B：A-only 零样本协议与缓存重算

### 4.1 协议改造

增加显式、共享的中心化接口，至少支持：

```text
center_scope = "all_concepts"  # v1：保留旧复现能力
center_scope = "split_A"       # v2：新的归纳式主口径
```

不得在现有函数中无声更改默认行为。需要覆盖的入口包括：

- `src/m1_recon.py`
- `src/m2_dynamics.py`
- `src/m2_stats.py`
- `src/m2_410m.py`
- `src/m2_late_followup.py`
- `src/m2b_battery.py`
- `src/m2c_anisotropy.py` 和 `src/m2e_robustness.py` 中受预测预处理影响的部分
- `src/m2d_crosslayer.py`
- `src/m2d_direct_control.py`
- `src/induction_ablation.py` 和 `src/induction_ablation_topk.py`
- `src/m3_analysis.py`

A-only 均值必须同时应用于 A、B 和 probes。random-init、GloVe 和 Gaussian 对照也使用相同的数据划分逻辑，不能只修改主结果。

### 4.2 Greedy probe

- GPT-2：只在 A 的 profile 上选择 greedy probes，B 仅用于最终评价。
- Pythia：在 step 143000 的 A 上选择顺序，再冻结用于其他 checkpoint；该分析明确标为 final-A-referenced post-hoc battery。
- 新建 v2 vocab/order 文件，不覆盖 `data/module2_battery_vocab.json`，避免现有缓存逻辑直接返回旧顺序。

### 4.3 重算范围

需要重算：

- GPT-2 静态 headline、对照阶梯和 probe-efficiency。
- Pythia 三尺度、18 点 determinacy、fit_A、ratio、bootstrap 和末段对比。
- Probe battery、RBF 对照、跨层 profile/direct 矩阵。
- 已有 ablated representations 的指标。
- 160M/410M/1B bridge，包括必要的 W_U 投影。

不需要重算：

- induction score、collapse 和原始 analogy。
- WordNet composition 主指标，因为 offset 对均值平移不变。
- 描述性 raw concept-cloud anisotropy。

Effective rank 可继续描述全 400 概念云，但必须在方法中说明它是独立的几何描述，不是预测预处理；必要时附加 A-only 版本作敏感性分析。

### 4.4 验证门和试算

在 `src/tests.py` 增加：

1. 改变 B 表示时，A-only 均值不变。
2. 改变 B 表示时，greedy 顺序不变。
3. v1 模式至少在一个缓存 checkpoint 上逐位复现旧指标。
4. v2 与 v1 的原始表示 SHA-256 完全一致。
5. 所有 v2 输出带协议、词表、代码版本和输入哈希元数据。

先在 GPT-2 末层和 160M 的 `{128, 8000, 143000}` 试算，再运行全量。若主要曲线形态、末段方向或 bridge pass/fail 改变，先更新论断，再决定后续实验的优先级；不得隐藏不利结果。

## 5. 工作流 C：时间序列 induction zero-ablation

### 5.1 主设计

- 模型：Pythia-160M。
- checkpoint：`{128, 2000, 8000, 64000, 143000}`。
- 干预：每个 checkpoint 的 top-10 induction heads，zero ablation。
- 对照：3 组层匹配随机头，沿用现有选择规则，种子 42/43/44；报告各组 induction scores 以披露潜在 induction-adjacent 污染。
- 主指标：final-layer centered zero-shot cosine，使用 v2 A-only 口径。
- 既有 mean-ablation 和 top-k@2000 结果保留为局部辅助证据，不进入新的动态主判据。

条件总数为：

```text
5 checkpoints x (1 induction + 3 random) = 20 zero-ablation conditions
```

step 2000/143000 的 induction 和 seed-42 random zero 缓存可复用 4 个，因此新增 16 次提取，约 317 MB 原始缓存。若权重需要重新下载，另需约 2 GB 和网络时间。

### 5.2 动态分析

定义：

```text
delta_t = determinacy_ablated,t - determinacy_baseline,t
```

预先固定两个动态交互：

```text
下降阶段：delta_8000 - delta_128
末段回升：delta_143000 - delta_64000
```

报告 induction 与各随机头集合的效应、配对概念 bootstrap CI、随机集合间变异和完整的逐点结果。不能只报告对原叙事有利的 checkpoint 或随机集合。

解释规则：

- 若消融显著改变阶段间差异，修改原有机制叙事。
- 若即时效应和动态交互都很小，可写“top-10 heads 的 zero ablation 对这些阶段及对比影响很小”。
- 若结果不稳定或对照组变异较大，保留开放机制结论。
- 无论结果如何，都不将其写成训练历史 driver 的全称因果排除。

### 5.3 非核心可选项

只有在主结果完成后仍有明确科学问题需要回答时，才考虑 A-only 校准的 mean ablation。若实施，现有 mean 缓存不能默认复用；五个时点、四组条件约需 20 次新提取、约 400 MB 和额外 0.5–1.5 小时。

## 6. 工作流 D：跨层 direct-linear 增量控制

### 6.1 先修正旧控制含义

将 direct map 统一称为 `direct-ridge reference`，不再称为任意 readout 的理论 ceiling。原 profile/direct 比值保留为描述性结果。跨层 shuffled control 改为至少 10 次、最好 20 次置换，报告均值、区间和最大值；先 benchmark 一个矩阵再确定最终置换数。

### 6.2 Cross-fitted residual 分析

对两个既有模型和五个既有 checkpoint 的每个 `(source layer, target layer)`：

1. 在 A 内做固定 5-fold cross-fitting，训练 direct ridge `h^l -> h^l'`，生成 A 的 out-of-fold direct predictions。
2. 构造 `residual_A = h^l'_A - direct_prediction_A`。
3. 在完整 A 上拟合 direct map，构造 `residual_B = h^l'_B - direct_prediction_B`。
4. 用 source profile 拟合 `residual_A`，预测 `residual_B`。
5. 以 held-out residual R^2 为主指标、residual cosine 为辅助指标，与零预测和 shuffled profile 比较，并使用概念级 paired bootstrap。

该分析检验 profile 是否提供超出 direct-linear 的增量信息。正向结果只支持这一限定结论；零或负增量不反证关系结构，只要求退回描述性跨层表述。

## 7. 工作流 E：辅助分析、图表和论文同步

### 7.1 纯缓存补充分析

- 生成 1B 全 18 点五对照表，预指定判据与其他描述性结果分开。
- compositionality 同时展示 raw composition、aggregate-max additive gain、逐链 oracle 诊断、负值比例和分位数；oracle 只作敏感性诊断，不替换主指标。
- RBF 若不做嵌套调参，结论仅限当前 median-heuristic 配置。

### 7.2 图表和正文

- 所有 v2 数字从版本化 JSON 重建，不手工改图。
- Figure 4 增加 direct-ridge reference 和增量控制；不再使用“排除一切冗余”的标题或图注。
- Figure 5 展示 1B 全轨迹，并只给 step 128/143000 标正式 pass/fail。
- Figure 6 分开 raw、additive 和逐链分布。
- 更新摘要、贡献、Discussion 和 Limitations，使其与 v2 实际证据一致。
- 更新 `README.md` analysis map 和 `notes/reproducibility.md`，区分 v1/v2 入口。

## 8. 版本与产物策略

1. v1 的 `results/` 和 `paper/figures/` 不在重算过程中原地覆盖。
2. 新结果写入 `results_v2/` 或具有等价隔离性的版本目录；新 greedy vocab 和 manifest 同样版本化。
3. 原始 NPZ 继续按 `.gitignore` 留在本地，v2 的指标 JSON、报告和出版图纳入 Git。
4. 保存 `results_v2/manifest.json`：协议、代码 commit、输入哈希、种子、checkpoint、对照集合、输出清单及 v1→v2 数值变化。
5. 代码、结果和论文分独立提交，便于审计和必要时分步回退；本计划提交不代表 v2 已完成。

## 9. 执行顺序与决策门

1. **G0：冻结本计划和 v2 配置。** 不在看到新结果后更改主指标。
2. **G1：协议重构和小规模试算。** 先确认 B-invariance、v1 复现和输入哈希。
3. **G2：全量 A-only 重算。** 若核心形态改变，先修改故事，再继续后续工作。
4. **G3：时间序列 zero-ablation。** 报告完整动态交互，不限定原结论必须成立。
5. **G4：跨层增量控制。** 依据增量结果决定跨层章节的强度。
6. **G5：辅助分析、图表和正文。** 最后统一数字和措辞。
7. **G6：端到端验收。** 通过后再将 v2 设为论文主口径。

## 10. 工作量估算

估算基于当前 11 核 ARM CPU、18 GB 内存、约 44 GiB 可用磁盘及现有缓存。跨层多次置换和全矩阵 cross-fitting 需先 benchmark，因此计算时间给出区间而非承诺。

| 工作流 | 人工时间 | CPU 时间 | 新模型提取 |
|---|---:|---:|---:|
| 协议重构、测试与试算 | 1–1.5 天 | <1 小时 | 0 |
| A-only 全链路重算 | 已计入上项 | 1–4 小时 | 0 |
| 时间序列 zero-ablation | 0.5–1 天 | 0.5–1.5 小时 | 16 次 |
| 跨层增量控制 | 0.5–1 天 | 1–3 小时 | 0 |
| 辅助分析、图表和正文 | 1–1.5 天 | <1 小时 | 0 |
| 集成验证和返修缓冲 | 0.5 天 | 约 1 小时 | 0 |
| **合计** | **约 4–6 个专注工作日** | **约 4–10 小时** | **16 次** |

新增本地数据预计约 0.5–1.5 GB；若重新下载三个 160M checkpoint，另约 2 GB。无需复制现有约 16 GB 原始表示缓存。

若只做 A-only 重算和文字修正，不补新消融与跨层增量控制，则约 2–3 天可形成严谨弱化版，但不能保留强因果和强跨层冗余排除表述。

## 11. 最终验收标准

- `python -m src.tests` 通过。
- v1 模式可复现，v2 原始输入哈希未改变。
- B 不参与 v2 的均值估计、greedy 选择或 ridge 拟合。
- 所有新条件和 checkpoint 均完整报告，无选择性省略。
- `python -m src.fig_paper` 或明确的 v2 等价入口能从版本化指标重建全部图。
- 新旧 headline 差异有完整清单，正文只引用同一协议版本的主结果。
- 不再出现错误的 monotonic、probe 配置、`p=0`、悬空 Appendix 或不恰当的 ceiling/sufficient-statistic 表述。
- 因果结论限于所测头、干预和阶段；跨层结论限于 direct-linear 增量；其他外推边界仍在 Limitations 中。
