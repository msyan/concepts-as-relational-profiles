# 术语表（v2）— 论文用词的唯一权威表

> 用途：`main.md`、`appendix.md`、`outline.md`、`category_positioning.md` 的术语一致以本表为准。
> 主术语为 **relational determinacy (Yoneda-inspired)**。内部工作术语 *Yoneda-ness* 不出现在正式正文构念宣称中。
> v2 主协议为 `center_scope=split_A`；v1 `all_concepts` 仅作冻结复现和 transductive sensitivity。

## A. 构念与理论锚

| English (paper) | 中文 | 工作定义与边界 |
|---|---|---|
| relational determinacy (Yoneda-inspired) | 关系决定性 | 概念表示由有限关系 profile 经共享线性读出重构的程度；不是完整 Yoneda 定理的实验验证 |
| Lawvere metric space | Lawvere 度量空间 | [0,∞]-enriched category：对象为点、hom 为距离、复合为三角不等式 |
| angular distance | 角距离 | 理论锚 d=arccos(cos)；余弦非度量但与其单调等价，计算使用余弦 |
| Kuratowski embedding | Kuratowski 嵌入 | 度量空间中 enriched Yoneda 的特化，点由完整距离 profile 等距决定 |
| operational instantiation | 操作性实例化 | 用有限 probe 和共享 ridge 测量可提取信息；有限 probe 充分性在引理之外 |
| fragment boundary | fragment 边界 | 实验界定机制、跨层、复合和语境接口的适用范围，不把边界结果写成定理反证 |

## B. 协议与读数

| English (paper) | 中文 | 工作定义与边界 |
|---|---|---|
| split-A-only centering | 仅 A 集中心化 | 每层、每 checkpoint 估计 μ_A，并同时从 A、B、probes 减去；B 不参与均值估计 |
| all-concepts centering | 全概念中心化 | v1 transductive/population-centering 口径，不称完全零样本 |
| relational profile φ(t) | 关系档案 | 概念与 n 个 probe 的中心化余弦向量 |
| shared linear readout R | 共享线性读出 | ridge α=1.0，A 拟合 φ→h，B 零样本使用 |
| zero-shot reconstruction cosine | 零样本重构余弦 | B 上预测与真实中心化表示的余弦；headline |
| in-sample fit/reference | 样本内拟合/参考 | 同一 R 在 A 上的表现；不是理论上界或任意读出的上界 |
| generalization ratio | 泛化比值 | zero-shot B / in-sample A reference；不称唯一性证明，薄锥上须与有效秩并陈 |
| static headline | 静态头条 | GPT-2 small、final layer、high-frequency n=50；0.5186 vs shuffled 0.0352 |
| mixed-136 | mixed-136 probe 集 | high-frequency-100 与 NSM-62 的去重并集；Pythia 主动力学与 bridge 使用 |
| battery | probe 效率组 | 四种词策略 highfreq/random/NSM/greedy + PCA 参考；Pythia greedy 为 final-A-referenced post-hoc |
| Protocol B | 协议 B | 12 模板均值 × target span 均值，split-half reliability 0.992 |

## C. 对照、机制与跨层

| English (paper) | 中文 | 工作定义与边界 |
|---|---|---|
| induction score | induction 分数 | 重复随机序列协议，max over heads；相变窗口 512–2000 |
| representation collapse | 表示坍缩 | 固定文本表示的两两余弦；早期混淆窗口 8–128 |
| raw concept-cloud anisotropy | 原始概念云各向异性 | 全 400 概念原始表示的几何描述，独立于预测预处理 |
| profile dispersion | profile 离散度 | A-only 中心化 profile 条目的标准差；描述性 |
| layer-matched random heads | 层匹配随机头 | zero ablation 的非特异扰动对照，seeds 42/43/44；完整报告 scores |
| immediate ablation effect | 即时消融效应 | 同 checkpoint 上 ablated−baseline；只适用于所测头与干预 |
| dynamic interaction | 动态交互 | 预固定 δ8000−δ128 与 δ143000−δ64000；非显著不等于等效或训练历史排除 |
| direct-ridge reference | direct-ridge 参考 | h^l→h^l' 的 ridge 映射；不是任意读出的理论上界 |
| cross-fitted residual R² | 交叉拟合残差 R² | A 内固定 5-fold direct 预测构造残差，B 上 pooled R²；零预测为 0 |
| residual cosine | 残差余弦 | 预测与真实 held-out residual 的逐概念余弦，辅助指标 |
| incremental R² vs shuffle | 相对 shuffle 的 R² 改善 | 只作诊断；优于错误配对不等于相对零预测有正 R² |
| descriptive cross-layer transfer | 描述性跨层迁移 | 非对角 profile 重构；不自动推出坐标自由或同一关系对象被确认 |

## D. Composition 与 bridge

| English (paper) | 中文 | 工作定义与边界 |
|---|---|---|
| raw composition | 原始复合对齐 | mean cos(d1+d2,d12)；右尾只表示方向对齐 |
| aggregate additive gain | 聚合加法增益 | mean composition − max(mean baseline_d1, mean baseline_d2) |
| per-chain oracle gain | 逐链 oracle 增益 | 每链 composition − max(该链两个单级 baseline)；敏感性诊断，不替换 aggregate 主指标 |
| temporal misalignment | 时序错位 | raw composition 与 determinacy 的发育节奏不同；趋势相关不作因果证据 |
| bridge headline | bridge 头条 | cos(Δh_obs, Δh_pred)，R 仅在 neutral A 概念上拟合 |
| split-half floor | 劈半地板 | 无语义切换时的噪声/通用跟踪参考；非零不等于语义特异 |
| formal bridge verdict | 正式 bridge 判定 | 仅在 step 128/143000 要求 headline 以 CI 下界击败全部五对照 |
| descriptive bridge trajectory | 描述性 bridge 轨迹 | 其他 checkpoint 的结果，不得追认为新正式判据 |
| behavioral readout | 行为读数 | 两种漂移经 W_U 投影后的余弦；无确认性对照，非完整条件概率行为实验 |
| magnitude ratio | 幅度比 ‖Δh_obs‖/‖Δh_pred‖ | 方向可预测不表示幅度被决定 |
| phase- and scale-dependent interface | 阶段与规模依赖接口 | 128=160M✗/410M✓/1B✗；143000=160M✗/410M✓/1B✓；raw 余弦不随规模单调 |

## E. 几何与证据强度

| English (paper) | 中文 | 工作定义与边界 |
|---|---|---|
| participation ratio (PR) | 参与比/有效秩 | (Σλ)²/Σλ²；all-400 为描述性几何，split-A 为敏感性分析 |
| late low-dimensional concentration | 末段低维集中 | 64k→143k determinacy/ratio 回升且 PR 降低；不表示渐近结晶或稳定终态 |
| temporal priority | 时序优先 | 早期峰先于或贴近 induction 窗口左缘；不等于因果地基 |
| descriptive dissociation | 描述性解耦 | determinacy 与所测 induction/analogy 曲线不同形；不推广到所有能力 |
| formal/pre-specified | 正式/预指定 | 分析代码或新结果前冻结的判据与对比 |
| post-hoc exploratory | 事后探索 | 64k→143k 对比等；明确标记，不伪装成预注册 |
| sensitivity/auxiliary | 敏感性/辅助 | all-400 有效秩、per-chain oracle、legacy mean/top-k 等，不取代主指标 |

证据表述优先使用“supported within this operationalization”“descriptive”“no detectable contribution under this design”，避免“confirmed universally”“causal rejection”“sufficient statistic”等超出设计的句式。
