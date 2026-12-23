# 论文分段提纲（v2 修订版）

> 本文件是 v2 写作合同。正式英文草稿为 `main.md`，全量数值附录为 `appendix.md`。
> 主结果只使用 `../results_v2/` 的 split-A-only 产物；`../results/` 是 v1 冻结历史和敏感性口径。
> 详细执行方案为 `../notes/draft_revision_plan_v2.md`，实验报告为 `../results_v2/intermediate_revision_report.md`。
> 文体：venue-agnostic 的 ML 会议语域；引用采用 author-year，定 venue 后再转换格式。
> 当前正文约 7000 词，附录约 6000 词；附录由 `src/v2_appendix.py` 从 JSON 直接生成。

## 0. 元决策与主叙事

- **标题**：保留 *Concepts as Relational Profiles: Developmental Dynamics of a Yoneda-Inspired Structure in Language Models*。更稳备选为 *Relational Determinacy in Language Models: Developmental Dynamics and Boundary Tests*。
- **主术语**：relational determinacy (Yoneda-inspired)；Yoneda 只提供精确的问题形式，实验测量有限线性操作化。
- **主叙事**：关系决定性可在归纳式协议下测量，具有非单调训练轨迹；机制、跨层、组合和行为解释均有边界。
- **不再使用**“induction 因果否决”“跨层冗余被排除”“profile 是 sufficient statistic”“P1/P2/P4 confirmed”。
- **图表**：全部数据图由冻结 matplotlib 管线生成；F1 为自绘协议示意，不采用 AI 生成图。
- **附录**：不再是待办项。`appendix.md` 包含全量数值、头集合与分数、五对照和复现信息。

## 1. 章节骨架

### Abstract（约 230 词）

问题 → split-A-only 协议 → GPT-2 0.519/0.035 → 三尺度非单调轨迹 → 五时点局部消融 → 跨层 residual 无正增量 → composition 异质性 → 两个正式 bridge 点。结论落在 developmental dynamics and boundaries，不作全称因果或范畴论确认。

### 1. Introduction

1. Firth—Yoneda—内部表示的经验问题。
2. 三问：无泄漏的 held-out 重构、训练时序、机制/跨层/组合/语境边界。
3. A-only 协议：B 不参与中心化、greedy 或 ridge；未中心化反例。
4. 结果概览：静态保留、动力学保留、因果与跨层降调、composition 与 bridge 边界。

贡献四项：归纳协议与对照阶梯；三尺度 18 点动力学；局部机制和 direct-linear residual 边界；composition/bridge 接口。

### 2. Related Work

- 线性与关系表示：Paccanaro-Hinton、Mikolov、Levy-Goldberg、Hernandez、Park；Sakata 和 Nava-Wyart 对话 composition。
- 表征收敛：Huh、Huang、Gröger；跨层只是模型内类比，direct-ridge residual 不检验一般 PRH。
- 动力学：Olsson、Biderman、Hoogland、Chen、van der Wal、Gopalani-Hu、Chen-Liao-Hu。
- 范畴论：Bradley 谱系、Gaubert-Vlassopoulos、Lu et al. 2026 arXiv 版本；区分为语料/概率层与内部几何层。

### 3. Framework

- Lawvere 度量空间与 Kuratowski 嵌入的最小精确版。
- 角距离为理论锚，余弦为计算量；有限 probe 的充分性在引理之外。
- 明确 split-A 均值并同时作用于 A/B/probes。
- 三读数：zero-shot cosine、in-sample reference、generalization ratio；不作未经定义的加法分解。
- Table 1 的 P1–P6 是问题与证据状态，不是 theorem checklist。

### 4. Experimental Setup

- Pythia 三尺度 18 点、GPT-2 静态、跨层两尺度五时点、消融 160M 五时点、bridge 三尺度。
- 400 个英文单 token 概念、17 类；GPT-2 315/85，Pythia 309/91。
- static high-frequency-50；Pythia mixed-136；battery 四词策略 + PCA。
- Protocol B、伴随曲线、五类 bridge 对照。
- Table 2 区分 formal、descriptive、post-hoc 和 sensitivity。
- 双侧/单侧 bootstrap 与有限重抽样校正；CI 不覆盖训练 seed。

### 5. Results

#### 5.1 Held-out 静态重构

- 0.5186 / 0.5784 / 0.0352；random init 0.5842；Gaussian 0.1384。
- GloVe 0.4552 / 0.5605 / 0.5056。
- probe n=20/50 和最大 n 的完整对照；PCA 是参考。
- 结论为 held-out generalization，不写 universal，不把 random init 写成待击败 baseline。

#### 5.2 三尺度动力学

- 峰：0.7968@128 / 0.7842@128 / 0.8247@256。
- 谷：0.6719@32000 / 0.6129@8000 / 0.5667@16000。
- 末点：0.7081 / 0.6967 / 0.6029；elbow 全为 2000。
- 区分各自峰谷差与 128-vs-8000 预固定对比。
- 末段 determinacy、in-sample reference、ratio 三口径并陈。
- all-400 与 split-A 有效秩并陈；只称 late low-dimensional concentration。
- battery 只称 n=5 时五类读数均 >0.5；逐类 n=5–6 只作描述性。

#### 5.3 解耦、稳健性与局部消融

- analogy 为层均值 0.218→0.528、总体上升但四次局部下降；不推广到全部能力。
- raw cloud 与 dispersion 相关；不使用未版本化的旧 collapse 相关数。
- 固定 median-heuristic RBF 差于线性，范围为 −0.0830 至 −0.1383；不写非线性无益。
- 五时点 × 四组 zero ablation；induction 点效应 −0.00361 至 +0.00475。
- 两个动态交互跨零；完整随机组、局部特异性和组间变异同时报告。
- 训练历史 driver 不可识别；legacy mean/top-k 只入附录。

#### 5.4 描述性跨层迁移与增量边界

- off/diag 0.846–0.939；方向差 0.023–0.106；143k 界面为描述性。
- direct-ridge reference 不是 ceiling；profile/direct 比值不是充分性证明。
- 10 个矩阵 residual R² 均值全负，范围 −0.1057 至 −0.0317。
- 810 个非对角单元中 0 个 CI>0；shuffle 改善只作辅助诊断。
- 结论为当前 residual 设计未支持正增量，不反证一般关系结构。

#### 5.5 Composition 三口径

- raw：0.4172/0.2766；median 0.6757/0.4322；>0.3 为 67.6%/58.8%。
- aggregate：0.0130/0.0170；末段 −0.00357/−0.00919。
- oracle：mean −0.00345/−0.04746；负值 43.1%/63.4%。
- raw 右尾不等于逐链加法收益；oracle 只作敏感性诊断。

#### 5.6 Bridge 接口

- 正式判据仅在 step 128/143000。
- 160M ✗/✗，410M ✓/✓，1B ✗/✓。
- 1B 其余 16 点和其他尺度非正式点均描述性；不写 late-emerging。
- 143k 规模有序只指 pass/fail 格局；raw headline 不随规模增加。
- behavioral 无确认性控制；160M 总体上升但有回落，410M/1B step-512 峰后回落。
- P6 不是完整条件概率 Hom 实验。

### 6. Discussion

四段：时序而非因果地基；局部机制与跨层解释边界；composition 和 bridge 的异质性；A-only 与“导入形式框架后测定边界”的方法论。P1–P6 不再写 confirmed。

### 7. Limitations

五段：外部效度；统计/末段外推；因果识别；跨层与读出；composition/bridge 任务边界。Future work 不在本轮扩展为新实验义务。

## 2. 图表与表格映射

正文图号按首次引用排列；源文件名保持与现有管线兼容。

| 正文编号 | 内容 | 源文件/数据 | 必须表达的限制 |
|---|---|---|---|
| Figure 1 | A-only 协议 | `fig1_schematic` | B 不参与中心化、greedy、ridge；区分 static 与 mixed-136 |
| Figure 2 | 静态对照与 probe 效率 | `fig3_static` + module1 JSON | random-init 反例；GloVe high-frequency；PCA 参考 |
| Figure 3 | 三尺度动力学 | `fig2_dynamics` + module2 JSON | CI、两个窗口、step-2000 elbow、ratio 与有效秩口径 |
| Figure 4 | RBF、20 条件与动态交互 | `fig7_robustness` + robustness/ablation JSON | RBF 单配置；完整随机组；训练历史不可识别 |
| Figure 5 | 跨层与 residual | `fig4_crosslayer` + crosslayer JSON | residual 为主，shuffle 只辅助；0/810 CI>0 |
| Figure 6 | Composition 三口径 | `fig6_compositionality` + composition JSON | raw 右尾不等于 oracle 收益 |
| Figure 7 | Bridge 与 behavioral | `fig5_bridge` + 三个 bridge JSON | 只有两个正式点；behavioral 无确认性控制 |

正文表格依次为：Table 1 P1–P6；Table 2 分析状态；Table 3 动力学 landmarks；Table 4 末段对比；Table 5 动态交互；Table 6 bridge 正式结果。加粗只用于完整 bridge 判据通过的 headline。

## 3. 附录结构

A 协议/词表/记号；B 静态与 18 点全轨迹、battery、有效秩、逐类、RBF；C 20 个消融条件、动态交互、ind-vs-random、头 scores、legacy；D 10 个跨层矩阵与 810 单元摘要；E composition 全轨迹、末段对比、分位数；F 三尺度 bridge 全点五对照、行为读数、W_U；G 证据映射、图号映射、环境和复现命令。

## 4. 参考文献与发布

引用锚以 `../notes/literature_positioning.md` 和 arXiv 元数据为准。Lu et al. 按 arXiv v1 的 2026 年版本引用，不保留未经再次核实的 venue 断言。公开仓库链接和 DOI 是发布事项，不伪造、不在正文中声称已经存在。
