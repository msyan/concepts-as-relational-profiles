# 中间路线 v2：实验结果与文稿修订建议报告

> 实验日期：2026-12-09；文稿切换：2026-12-10  
> 状态：按 `notes/intermediate_revision_plan.md` 完成隔离重算与补充实验，并已按 `notes/draft_revision_plan_v2.md` 完成论文 v2 切换。  
> 实验阶段的 `results/` 未覆盖；`paper/main.md`、`paper/appendix.md` 和 `paper/figures/` 现为 v2 文稿口径。新原始消融缓存位于 `data/reps_ablation_v2/`。

## 1. 总结论

1. **A-only 协议保留主要静态与动力学事实，但所有 headline 必须换成 v2 数值。** GPT-2 high-frequency n=50 的末层零样本余弦为 **0.5186**，shuffled 为 **0.0352**；三尺度仍呈早期峰值、induction 窗口附近下降、末段回升，step-2000 二段 elbow 不变。
2. **Induction 结论必须收窄为即时、局部干预结论。** top-10 heads 在五时点的逐点效应绝对值均不超过约 0.005 cos，两个预固定动态交互均小且 95% CI 跨零；这支持“所测头集合的即时贡献及阶段间交互很小”，不支持排除训练历史上的间接 driver。局部时点的特异性与随机组间变异必须一起报告。
3. **跨层强增量结论未获支持。** 所有 10 个矩阵的非对角 held-out residual R² 均值均为负，810 个非对角单元中没有任何单元的 residual R² 95% CI 高于零。虽然相对 shuffled profile 的改善常为正，但它不足以产生相对零预测的正 held-out R²；应退回描述性跨层迁移，删除“survives redundancy control”“sufficient statistic”“same relational object confirmed”等强句。
4. **Bridge 的正式判定仍只在 step 128/143000 报告。** A-only 下 160M 两点均失败，410M 两点均通过，1B 在 128 失败、143000 通过；正式 pass/fail 格局与 v1 一致。1B 全 18 点只作描述性轨迹，不使用“late-emerging”作为正式判据。
5. **Composition 必须区分三种估计量。** raw composition 的右尾仍存在；aggregate additive gain 小且末段下降；逐链 oracle gain 在 143000 的负值比例为 43.1%（160M）和 63.4%（70M），不能把 raw 的右尾解释成普遍逐链加法收益。

## 2. 协议、版本与验证门

- v2 主口径为 `center_scope=split_A`：均值只由 A 估计，并同时应用于 A、B 和 probes；B 不参与 ridge 拟合或 greedy 选择。v1 的 `all_concepts` 默认路径保留。
- GPT-2 greedy 只用 A 的末层 profile；Pythia greedy 在 step 143000 的 A 上选择并冻结至其他时点，明确是 **final-A-referenced post-hoc battery**。
- `python -m src.tests` 全部通过（含真实模型加载）：改变 B 不改变 A-only 均值或 greedy 顺序；160M step-128 v1 重放差异 `<1e-6`；重算前后原始 SHA-256 不变。
- 跨层 profile 对角线与 v2 动力学逐层结果最大差为 **0**；direct diagonal 作为 sanity reference 记录于 JSON。
- 消融恰好包含 5×4=20 个条件，其中 4 个复用 v1 缓存、16 次新提取；新缓存约 302 MB。所有随机头的 induction scores 均保存在 `induction_zero_ablation.json`。
- 410M W_U 通过 safetensors 范围读取并按 TransformerLens 的 final-LN/双轴中心化规则处理；step 0 与完整模型最大差 `7.45e-09`，step 128 为 0，其余时点复用同一已验证实现。
- 最终机器可读验收见 `validation.json`，完整产物和 v1→v2 差异见 `manifest.json`。

## 3. 静态决定性：主结果保留，更新对照数值

| 指标（GPT-2 末层，high-frequency n=50） | v1 | v2 A-only |
|---|---:|---:|
| zero-shot B | 0.5147 | 0.5186 |
| in-sample A reference | 0.5788 | 0.5784 |
| shuffled | 0.0208 | 0.0352 |
| random init | 0.5812 | 0.5842 |
| i.i.d. Gaussian | 0.1168 | 0.1384 |


GloVe high-frequency / random / NSM 在 v2 分别为 0.4552 / 0.5605 / 0.5056。random-init 仍高于 trained model，故仍应解释为退化低秩几何的反例，而不是待击败的下限。fit_A 只能称 **in-sample fit/reference**，不能称严格 ceiling。


Probe battery 在 143000 的五类策略 n=5 仍全部超过 0.5：
- pythia-70m: random=0.5537, highfreq=0.5283, NSM=0.5368, greedy=0.5549, PCA=0.6114
- pythia-160m: random=0.5979, highfreq=0.5846, NSM=0.5886, greedy=0.6164, PCA=0.6517


因此“末点低 probe 成本”保留，但 greedy 是末点 A 参考的 post-hoc 顺序，不能据此把整个 battery 改称预注册、跨阶段验证性实验。

## 4. 三尺度动力学：形态与末段方向保留

| 模型 | 早期峰值（step） | 后期谷值（step） | 143000 | elbow | v1→v2 末点变化 |
|---|---:|---:|---:|---:|---:|
| pythia-70m | 0.7968 (128) | 0.6719 (32000) | 0.7081 | 2000 | +0.0040 |
| pythia-160m | 0.7842 (128) | 0.6129 (8000) | 0.6967 | 2000 | +0.0054 |
| pythia-410m | 0.8247 (256) | 0.5667 (16000) | 0.6029 | 2000 | +0.0049 |


128-vs-8000 的配对概念对比仍为：
- pythia-70m: +0.1246 [0.1101, 0.1397]; p=0.0002
- pythia-160m: +0.1713 [0.1519, 0.1905]; p=0.0002
- pythia-410m: +0.2106 [0.1933, 0.2270]; p=0.0002


64000→143000 的 v2 结果：

| 模型 | determinacy 差值 [95% CI]; p | fit_A 差值 [95% CI]; p | ratio 差值 [95% CI]; p |
|---|---|---|---|
| pythia-70m | +0.0232 [0.0033, 0.0439]; p=0.0214 | -0.0055 [-0.0138, 0.0030]; p=0.1996 | +0.0369 [0.0092, 0.0662]; p=0.0088 |
| pythia-160m | +0.0390 [0.0127, 0.0646]; p=0.0028 | +0.0038 [-0.0093, 0.0164]; p=0.5771 | +0.0493 [0.0089, 0.0899]; p=0.0138 |
| pythia-410m | +0.0203 [0.0137, 0.0268]; p=0.0002 | +0.0089 [0.0057, 0.0121]; p=0.0002 | +0.0185 [0.0079, 0.0293]; p=0.0010 |


早期峰值、谷深随尺度增加、step-2000 elbow 和末段恢复均可保留；410M 的最深单点谷在 v2 为 step 16000，不能再写成 8000–16000 并列的精确点值。所有区间只覆盖概念抽样，不覆盖训练种子；末段仍是观察到的 endpoint trend，不是渐近结晶证据。

## 5. 五时点 induction zero-ablation

### 5.1 全部 20 个逐点结果

| step | 条件 | ablated mean | Δ vs baseline [95% CI] | p |
|---|---|---:|---|---:|
| 128 | ind_zero | 0.7867 | +0.00249 [0.0014, 0.0036] | 0.0002 |
| 128 | rnd42_zero | 0.7862 | +0.00200 [0.0011, 0.0029] | 0.0002 |
| 128 | rnd43_zero | 0.7853 | +0.00108 [0.0002, 0.0020] | 0.0222 |
| 128 | rnd44_zero | 0.7856 | +0.00142 [0.0005, 0.0023] | 0.0020 |
| 2000 | ind_zero | 0.6662 | -0.00361 [-0.0054, -0.0018] | 0.0002 |
| 2000 | rnd42_zero | 0.6689 | -0.00088 [-0.0021, 0.0003] | 0.1560 |
| 2000 | rnd43_zero | 0.6657 | -0.00414 [-0.0054, -0.0028] | 0.0002 |
| 2000 | rnd44_zero | 0.6647 | -0.00513 [-0.0065, -0.0038] | 0.0002 |
| 8000 | ind_zero | 0.6161 | +0.00317 [0.0004, 0.0059] | 0.0274 |
| 8000 | rnd42_zero | 0.6112 | -0.00171 [-0.0031, -0.0002] | 0.0212 |
| 8000 | rnd43_zero | 0.6089 | -0.00398 [-0.0057, -0.0023] | 0.0002 |
| 8000 | rnd44_zero | 0.6106 | -0.00230 [-0.0040, -0.0006] | 0.0104 |
| 64000 | ind_zero | 0.6585 | +0.00083 [-0.0036, 0.0051] | 0.6989 |
| 64000 | rnd42_zero | 0.6561 | -0.00158 [-0.0038, 0.0006] | 0.1552 |
| 64000 | rnd43_zero | 0.6522 | -0.00550 [-0.0083, -0.0028] | 0.0002 |
| 64000 | rnd44_zero | 0.6493 | -0.00835 [-0.0119, -0.0048] | 0.0002 |
| 143000 | ind_zero | 0.7014 | +0.00475 [-0.0112, 0.0208] | 0.5677 |
| 143000 | rnd42_zero | 0.6916 | -0.00509 [-0.0110, 0.0005] | 0.0784 |
| 143000 | rnd43_zero | 0.6921 | -0.00455 [-0.0129, 0.0034] | 0.2782 |
| 143000 | rnd44_zero | 0.6954 | -0.00132 [-0.0083, 0.0054] | 0.7243 |


### 5.2 预固定动态交互与随机组间变异

| 交互 | 条件 | 效应差 [95% CI] | p |
|---|---|---|---|
| decline_8000_minus_128 | ind_zero | +0.00068 [-0.0024, 0.0037] | 0.6637 |
| decline_8000_minus_128 | rnd42_zero | -0.00370 [-0.0054, -0.0021] | 0.0002 |
| decline_8000_minus_128 | rnd43_zero | -0.00506 [-0.0070, -0.0031] | 0.0002 |
| decline_8000_minus_128 | rnd44_zero | -0.00372 [-0.0057, -0.0017] | 0.0004 |
| decline_8000_minus_128 | 随机组间 range / SD | 0.00136 / 0.00078 | — |
| late_143000_minus_64000 | ind_zero | +0.00392 [-0.0118, 0.0195] | 0.6363 |
| late_143000_minus_64000 | rnd42_zero | -0.00351 [-0.0089, 0.0018] | 0.2010 |
| late_143000_minus_64000 | rnd43_zero | +0.00095 [-0.0076, 0.0089] | 0.8093 |
| late_143000_minus_64000 | rnd44_zero | +0.00703 [0.0002, 0.0132] | 0.0446 |
| late_143000_minus_64000 | 随机组间 range / SD | 0.01054 / 0.00529 | — |


**解释。** induction 的下降阶段交互为 +0.00068 [-0.0024, 0.0037]，末段交互为 +0.00392 [-0.0118, 0.0195]；两者均跨零。step 8000 的 induction 效应对三组随机对照均为正且区间不含零，step 2000 则只有 seed-42 对照复现 v1 的反向特异性，说明局部特异性不能跨对照泛化。末段随机交互 range 为 0.01054，大于 induction 点估计的绝对值。建议写“top-10 的即时必要贡献较小，未检测到其解释两个阶段对比的证据；机制仍开放”，不要写“causal rejection of the training-dynamics driver”。完整头集合、scores、shuffled 和 ind-vs-random 对比均在 JSON。

## 6. 跨层 direct-linear 增量控制

| 模型 / step | profile off-diag | direct-ridge off-diag | residual R² mean | residual R² median | residual cosine | R² CI>0 比例 |
|---|---:|---:|---:|---:|---:|---:|
| pythia-70m/step0 | 0.5989 | 0.8353 | -0.1057 | -0.1062 | -0.0517 | 0.0% |
| pythia-70m/step128 | 0.6153 | 0.8442 | -0.0839 | -0.0857 | -0.0322 | 0.0% |
| pythia-70m/step512 | 0.6080 | 0.8117 | -0.0797 | -0.0769 | -0.0554 | 0.0% |
| pythia-70m/step2000 | 0.6508 | 0.8249 | -0.0702 | -0.0722 | -0.0559 | 0.0% |
| pythia-70m/step143000 | 0.5756 | 0.7544 | -0.0591 | -0.0574 | -0.0704 | 0.0% |
| pythia-160m/step0 | 0.5459 | 0.8027 | -0.0860 | -0.0849 | -0.0339 | 0.0% |
| pythia-160m/step128 | 0.5764 | 0.8115 | -0.0673 | -0.0656 | -0.0205 | 0.0% |
| pythia-160m/step512 | 0.6170 | 0.8135 | -0.0617 | -0.0623 | -0.0306 | 0.0% |
| pythia-160m/step2000 | 0.6400 | 0.8311 | -0.0660 | -0.0663 | -0.0426 | 0.0% |
| pythia-160m/step143000 | 0.5924 | 0.7579 | -0.0317 | -0.0342 | -0.0373 | 0.0% |


主指标是 A 内固定 5-fold direct cross-fitting 后的 held-out pooled residual R²，零预测的 R² 定义为 0；零向量没有余弦定义，辅助表按实现约定记为 0。所有矩阵均完成 20 次 profile、20 次 direct 和 10 次 residual profile 置换。相对 shuffle 的 R² 改善在不少单元显著为正，但其点估计仍低于零预测；这属于“比错误配对好，但不足以泛化预测 direct residual”，不能选择性用来恢复强增量叙事。正向或负向 residual 结果都不反证关系结构本身，只要求把 §5.4 退回描述性跨层迁移。direct map 应统一称 **direct-ridge reference**，不是任意 readout 的理论 ceiling。

## 7. Bridge：正式判据与完整 1B 轨迹

| 模型 | step | headline [95% CI] | split-half floor (p) | control words (p) | 正式判定 |
|---|---:|---|---|---|---|
| 160M | 128 | 0.7084 [0.6896, 0.7275] | 0.6961 (0.06429) | 0.7148 (0.6196) | FAIL |
| 160M | 143000 | 0.6278 [0.5602, 0.6953] | 0.5202 (0.0013) | 0.5567 (0.1129) | FAIL |
| 410M | 128 | 0.6945 [0.6723, 0.7160] | 0.6580 (0.0008999) | 0.6366 (0.0008999) | PASS |
| 410M | 143000 | 0.4584 [0.4261, 0.4899] | 0.3739 (9.999e-05) | 0.3187 (9.999e-05) | PASS |
| 1B | 128 | 0.6254 [0.6002, 0.6504] | 0.5871 (0.0012) | 0.6065 (0.2201) | FAIL |
| 1B | 143000 | 0.4519 [0.4171, 0.4866] | 0.3471 (9.999e-05) | 0.2844 (9.999e-05) | PASS |


### 1B 全 18 点五对照表（除两个正式点外均描述性）

| step | headline | split-half | random dir. | control words | mismatched | shuffled coords |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.2898 | 0.2812 | 0.0174 | 0.2790 | 0.0005 | 0.0021 |
| 2 | 0.2898 | 0.2812 | 0.0174 | 0.2790 | 0.0005 | 0.0021 |
| 8 | 0.2882 | 0.2818 | 0.0173 | 0.2799 | -0.0019 | 0.0026 |
| 32 | 0.3454 | 0.3165 | 0.0175 | 0.3255 | -0.0405 | 0.0065 |
| 64 | 0.6006 | 0.5700 | 0.0176 | 0.5590 | -0.0899 | 0.0071 |
| 128 | 0.6254 | 0.5871 | 0.0175 | 0.6065 | -0.0732 | 0.0414 |
| 256 | 0.6009 | 0.5550 | 0.0177 | 0.5639 | 0.0008 | 0.0267 |
| 512 | 0.5566 | 0.4842 | 0.0177 | 0.5233 | -0.0538 | 0.0284 |
| 1000 | 0.4088 | 0.3713 | 0.0176 | 0.3696 | -0.0003 | 0.0236 |
| 2000 | 0.3330 | 0.2666 | 0.0176 | 0.2818 | -0.0196 | 0.0245 |
| 3000 | 0.3103 | 0.2613 | 0.0177 | 0.2766 | -0.0169 | 0.0238 |
| 4000 | 0.3439 | 0.2687 | 0.0176 | 0.2731 | -0.0094 | 0.0326 |
| 5000 | 0.3403 | 0.2691 | 0.0176 | 0.2831 | -0.0221 | 0.0332 |
| 8000 | 0.3405 | 0.2549 | 0.0175 | 0.2466 | -0.0340 | 0.0440 |
| 16000 | 0.3593 | 0.2629 | 0.0176 | 0.2512 | -0.0322 | 0.0419 |
| 32000 | 0.3890 | 0.2900 | 0.0177 | 0.2576 | -0.0408 | 0.0498 |
| 64000 | 0.4116 | 0.3147 | 0.0176 | 0.2645 | -0.0378 | 0.0575 |
| 143000 | 0.4519 | 0.3471 | 0.0177 | 0.2844 | -0.0368 | 0.0579 |


正式格局未变，但正文所有 bridge 点值、CI、p 和 behavioral readout 应重新从 v2 JSON 引用。其他时点的 `formal_pass` 字段仅为完整诊断计算，不得挑选为新的正式判据。“late-emerging”应删除；可写“1B 在预指定的末点通过、在早期点未通过”。

## 8. Composition 与稳健性

| 模型 | step | raw composition | aggregate gain | oracle gain mean | oracle 负值比例 | raw median | raw >0.3 比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pythia-160m | 64000 | 0.3198 | 0.0166 | -0.0071 | 53.4% | 0.3807 | 58.8% |
| pythia-160m | 143000 | 0.4172 | 0.0130 | -0.0035 | 43.1% | 0.6757 | 67.6% |
| pythia-70m | 64000 | 0.2507 | 0.0262 | -0.0112 | 54.6% | 0.3058 | 51.1% |
| pythia-70m | 143000 | 0.2766 | 0.0170 | -0.0475 | 63.4% | 0.4322 | 58.8% |

143000−64000 的 aggregate additive gain 对比：
- pythia-160m: -0.0036 [-0.0068, -0.0003]; p=0.0314
- pythia-70m: -0.0092 [-0.0139, -0.0044]; p=0.0008


因此可保留“raw alignment 上升、aggregate additive gain 小且末段下降”，但应把“heavy-tailed/right tail”限定于 raw composition。oracle 只作敏感性诊断，其负值比例和分位数必须同报。

固定 median-heuristic RBF 在三个尺度、两个时点均差于线性，差值范围为 -0.1383 至 -0.0830。没有嵌套调参，所以只能说该配置未显示优势，不能推广成“非线性无益”或“线性充分”。


## 9. `paper/main.md` 修订执行记录（2026-12-10 已实施）

以下原建议已纳入 v2 正文、附录和图表，具体成文以 `paper/main.md` 为准。

1. **摘要、§1（原第 7、17–19 行）**：将 0.515/0.021 更新为 0.519/0.035；删除“causal rejection”和“cross-layer survives redundancy control”；把贡献改为五时点即时消融与 direct-linear residual 的边界结果。
2. **§3（第 52–54 行）**：把“concept-distribution mean”明确为“split-A mean，并同样减去于 A/B/probes”；fit_A 改为 in-sample reference；P2 不把 held-out 回归泛化写成 uniqueness up to isomorphism 的验证。
3. **§4（第 60、68 行）**：静态 headline 标明 GPT-2、high-frequency、n=50；说明 greedy 的 final-A post-hoc 性质；bootstrap p 使用有限重抽样校正，不再出现 `p=0`，CI 半宽按 v2 实际值更新。
4. **§5.1（第 74–78 行）**：更新 static 全套对照与 greedy 数值；RBF 限定 median-heuristic 单配置，不写“nonlinearity buys nothing”。
5. **§5.2（第 82–90 行）**：用 v2 三尺度 18 点统一替换；410M 谷点改为 16000；保留非单调形态、scale-deepened valley、step-2000 elbow 和末段恢复，但不宣称渐近稳定。analogy/behavioral 的“monotonic”改为“总体上升，存在局部回落”。
6. **§5.3（第 98 行）**：整段改写为五时点、四组 zero-ablation 的完整结果；保留局部效应，但强调两个动态交互跨零、随机组间变异和训练历史因果不可识别。旧 top-k/mean ablation 只作辅助。
7. **§5.4（第 102–104 行）**：删除“ceiling”“sufficient statistic”“rules out redundancy”“P4 confirmed”。可保留 profile/direct 描述矩阵，并明确 residual R² 主分析未提供正向增量证据。P4 与 PRH 的对应降为动机性类比。
8. **§5.5（第 108–112 行）**：raw、aggregate 和 per-chain oracle 分段报告；右尾仅限 raw，补 oracle 负值比例与分位数；aggregate 末段下降结论保留。
9. **§5.6（第 118–139 行）**：替换为 v2 表；正式判定只给 128/143000；删除 1B“late-emerging”；1B 全 18 点和其他尺度非正式点均标描述性。
10. **§6–7（第 143–153 行）**：同步收窄因果、跨层和范畴论对账；新增限制：final-A-referenced battery、直接线性残差无正 R²、有限 bridge 词集、单 run/单 token/英文概念集。补齐图注、附录、参考文献、仓库链接和 DOI 占位。

### 摘要核心句建议稿（英文，仅供后续修订）

> Using an inductive split-A-only centering protocol, relational determinacy remains non-monotonic across three Pythia scales. Five-checkpoint zero ablation shows small immediate effects of the measured top-10 induction heads and no detectable contribution to the two pre-specified dynamic contrasts, without excluding training-history drivers. Cross-layer profiles transfer descriptively, but cross-fitted residual analysis does not yield positive held-out R² beyond direct-ridge prediction. Compositionality is weak at the aggregate level and heterogeneous across chains, while the bridge criterion remains phase- and scale-dependent at the two pre-specified checkpoints.

## 10. 产物导航

- 主配置与验收：`config.json`、`validation.json`、`manifest.json`
- 静态：`01_static_determinacy/module1_metrics.json`
- 动力学：`02_training_dynamics/module2_{metrics,stats,late_followup}.json`
- 消融与稳健性：`03_robustness_and_mechanism/`
- 跨层：`04_crosslayer/module2_crosslayer_v2.json`（含全部单元与置换汇总）
- Composition：`05_compositionality/module2_compositionality.json`
- Bridge：`06_context_drift/`
- 七张 v2 图及图注：`figures/`（PNG + PDF，经 `promote-paper` 同步至 `paper/figures/`）
