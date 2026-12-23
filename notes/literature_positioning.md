# 文献定位与新颖性评估（§13-0，2026-10-13）

> 任务：读 `archives/literature/` 两篇 PDF + 核实引用锚 + 评估新颖性风险
> （§11.3 排序第 1："新颖性未核实是当前最大的未管理风险——可能被 scoop 或重复"）。
> **结论先行：未发现 scoop。** 与本项目同构的工作（LLM 隐藏状态上的 Yoneda 式关系
> 决定性重构 + probe 效率 + 零样本共享映射 + 训练动力学 + fragment 边界测定）不存在。
> 最近邻居两个：**Indra（arXiv 2026，框架侧）** 与 **Gaubert & Vlassopoulos
> （2024，理论侧）**，均已定位区分点，写作时必须引用。
> 2026-12-03 增补：**Chen, Liao & Hu arXiv:2611.37934v1**（Quantum Duality for
> Grokking Transformers）——相邻的动力学物理分析，无 scoop 风险；详见 §3 第 6 条。

## 1. `archives/literature/` 两篇本地 PDF 裁决：均与本项目无关

| 文件 | 实际内容 | 裁决 |
|---|---|---|
| `2609.05328v1.pdf` | **Embedded Graph Flows (EGF)**，Ma et al.，分子图生成（flow matching + 可学习类别嵌入，QM9/ZINC250k）。标题里的 "categorical" 指**离散类别标签**（one-hot vs learned embedding geometry），与范畴论无关 | 零重叠，不引用 |
| `llms-cant-jump.pdf` | Tom Zahavy（Google DeepMind，2026-01）立场文：LLM 掌握归纳/演绎但缺**溯因**（abduction），以爱因斯坦广义相对论为案例，主张世界模型 | 零重叠，不引用 |

新颖性风险不在本地文献中；两篇为何入档不明（疑为一般阅读误存）。

## 2. 核实后的引用锚（arXiv ID / venue 已逐条验证）

| 引用 | 核实结果 | 本项目用途 |
|---|---|---|
| Park, Choe, Veitch, *The Linear Representation Hypothesis and the Geometry of LLMs* | **ICML 2024**，arXiv:2311.03658 ✓ | LRH 形式化 + causal inner product；我们的线性共享读出与之呼应（审稿 Q4） |
| Park, Choe, Jiang, Veitch, *The Geometry of Categorical and Hierarchical Concepts in LLMs* | **ICLR 2025 Oral**，arXiv:2406.01506 ✓ | "层级→正交"：正交编码预测复合不该强，我们 T1 的"勉强超出部分之和"恰好落中间态——T1 讨论的直接对话对象 |
| Hernandez et al., *Linearity of Relation Decoding in Transformer LMs* | **ICLR 2024 Spotlight**，arXiv:**2308.09124** ✓（原清单缺 ID，补上） | 关系方向的线性解码（LRE）；我们的 ridge 共享映射是其近亲 |
| Bradley, Terilla, Vlassopoulos, *An enriched category theory of language* | arXiv:2106.07890 ✓（已出版 *La Matematica* 1(2):551–580, 2022） | Yoneda×语言的直接先行——但在**语料/文本延拓概率**层面；§1.1 必须引用区分：我们=内部表示的实证对应物 |
| Bradley & Vigneaux, *The Magnitude of Categories of Texts Enriched by Language Models* | arXiv:2501.06662 ✓（原清单写"Bradley 2025"，**更正作者为 Bradley & Vigneaux**） | 同一谱系后续（magnitude 计算），理论侧 |
| Olsson et al., *In-context learning and induction heads* | arXiv:2209.11895（标准引用） | induction 相变曲线来源 |
| Huh, Cheung, Wang, Isola, *The Platonic Representation Hypothesis* | **ICML 2024**，arXiv:2405.07987 ✓ | L×L = PRH 的模型内层间 analog（§4.2） |
| Paccanaro & Hinton, *Learning Distributed Representations of Concepts Using Linear Relational Embedding* | IEEE TKDE 2002（NIPS 2001 版；标准引用） | linear relational embedding 历史根 |

## 3. 本次检索新增：必须引用/区分

1. **Lu et al., *The Indra Representation Hypothesis for Multimodal Alignment*，arXiv:2604.04496v1（2026）** ——**最近的邻居**。2026-12-10 经 arXiv API 复核作者为 Jianglin Lu、Hailing Wang、Kuo Yang、Yitian Zhang、Simon Jenni、Yun Fu，v1 发布于 2026-04-06；当前按 arXiv 版本引用，不再保留此前未再次核实的 NeurIPS 2025 venue 断言。用 V-enriched Yoneda embedding 把样本表示定义为其对所有样本的关系 profile，**以角距离实例化**，做跨模型/跨模态（视觉-语言-音频）training-free 对齐。区分四点：(i) 对象=样本/跨模型，我们=单一 LLM 内部的概念表示；(ii) 目标=对齐（假定关系 profile 即为表示），我们=**测量**关系决定性本身（零样本共享映射 + 五类对照 + 动力学）；(iii) 无训练动力学/无 fragment 边界测定；(iv) 其角距离实例化恰好支持我们 §1.1 的度量锚修正（角距离而非余弦）。引用落点：§1.1 与 §4.2。
2. **Gaubert & Vlassopoulos, *Directed Metric Structures arising in Large Language Models*，arXiv:2405.12264（2024）** —— 从 LLM next-token 条件概率导出 **directed metric structures**（quasi-metric / Lawvere 风格，接 Isbell 伴随与 tight span）。我们的 Lawvere 框架**最近的理论先行**；区分：他们处理语言作为文本延拓的 enriched 结构（语料层面），我们处理内部几何表示（模型层面）。引用落点：§1.1。
3. **Bradley, Gastaldi, Terilla, *The structure of meaning in language: Parallel narratives in linear algebra and category theory*，Notices of the AMS 71(2):174–185（2024）** —— 线性代数语义 × 范畴语义的平行叙事，引言定位引用的最佳选择。
4. ***Linear Representations of Hierarchical Concepts in Language Models*，arXiv:2604.07886（2026-04）** —— 层级关系可从模型表示线性恢复；T1 复合性讨论的直接邻居（与 2406.01506 并引）。
5. 可选（诚实边界用）：*Cross-model transferability among LLMs on the platonic representations of concepts*（ACL 2025，arXiv:2501.02009）；*Revisiting the PRH: An Aristotelian View*（arXiv:2602.14486，2026——PRH 批评面）。
6. **Chen, Liao & Hu, *A Quantum Duality for Grokking Transformers*，arXiv:2611.37934v1（2026-11-27，预印本，2026-12-03 入档 `literature/`）** ——**相邻的动力学物理分析，无重叠，无 scoop 风险**。把 attention 的核形式精确对偶到玻色相干态量子系统（query/key 作相干态），借量子混沌 OTOC 思路定义两个 ETOC 关联函数（key-key 不可交换性、query-key 变化相关性），用于刻画/预测/定位 grokking。实验：单 block Transformer（d_model=128、4 头）× 模加法/模乘法/复制任务；结论 T_KK < T_g < T_QK（8 种子中 7 个成立；拉长到 T=20000 后仅 4/8 满足）。区分三点：(i) 对象=玩具任务的 grokking 相变（train/test 准确率差定义），我们=真实 LLM 概念表示的关系决定性（表示几何曲线，窗口由 induction score 标定）——现象不同类；(ii) 方法=attention q/k 几何的不可交换性，我们=probe 档案的零样本共享映射重构；(iii) 无相同构念。**三档用途**：(a) related work 引用——"用物理工具分析训练相变"的相邻工作，把文献覆盖更新到 2026-11；(b) 审稿防御词汇——审稿人若问"峰→降→回升是否即 grokking"，可据 (i) 划界；(c) 机制开放问题（§8-5）的 future work 候选诊断——其 ETOC 定义在 attention q/k 上，改造到残差流概念表示的可行性未验证，且排序规律在其自身设定下也不稳定（7/8→4/8），引用时不得写成无条件结论。引用落点：related work/讨论节 + future work 段。

## 4. Relational Shadow 来源核实

项目理论工具（probe set / relational shadow / ambiguity / generators 定理）的来源论文
*The Relational Shadow: An Approximate Yoneda Framework for Representation Learning
from Incomplete Data* 确认存在，但**非 arXiv 正式预印本**（Academia.edu / Scribd 手稿，
2025）。内容核对一致（有限 probe 的影子近似、生成元充分性定理）。引用时须注明
非正式出版物，并把其定理仅作动机而非依据——我们的证据全是实证的。

## 5. 新颖性风险结论与区分声明

- **未被 scoop**：检索（Yoneda×LLM 表示、relational determinacy、relational profile
  重构、训练动力学）未发现与本项目同构的工作。四个增量声明保持成立：
  操作化（标量 profile + 中心化 + 零样本共享映射）、对照阶梯、训练动力学
  （时序优先/解耦）、fragment 边界实证测定（T1/T2）。
- **"Yoneda ≈ Firth 分布假设"是民俗联想**（Indra 论文同样以 Yoneda 开篇），不宣称
  新颖；写作时一句话带过并立即落到我们的操作化增量。
- **Act 侧定位不变**（§11.1）： Bradley/Gaubert-Vlassopoulos 是理论先行，我们是其实证
  对应物——引用以示尊重并划界，不向 ACT 审稿人推销贡献。
