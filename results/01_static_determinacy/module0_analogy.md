# Module 0 — Analogy Baseline (GPT-2 small, protocol B)

Questions: 10885/19544 after single-token filter; vocab 640. Candidates for argmax: the filtered analogy vocabulary minus the 3 query words. Seed 42, float32.

| category | n | 3CosAdd mean (layers) | 3CosAdd layer 11 | direction consistency mean |
|----------|---|----------------------|------------------|---------------------------|
| capital-common-countries | 462 | 0.981 | 0.939 | 0.544 |
| capital-world | 537 | 0.988 | 0.953 | 0.503 |
| city-in-state | 1409 | 0.799 | 0.754 | 0.379 |
| currency | 54 | 0.199 | 0.185 | 0.384 |
| family | 306 | 0.972 | 0.833 | 0.412 |
| gram1-adjective-to-adverb | 870 | 0.881 | 0.687 | 0.436 |
| gram2-opposite | 380 | 0.799 | 0.716 | 0.292 |
| gram3-comparative | 1332 | 0.992 | 0.953 | 0.561 |
| gram4-superlative | 600 | 0.990 | 0.912 | 0.594 |
| gram5-present-participle | 930 | 0.922 | 0.781 | 0.509 |
| gram6-nationality-adjective | 967 | 0.996 | 0.967 | 0.739 |
| gram7-past-tense | 1406 | 0.866 | 0.779 | 0.500 |
| gram8-plural | 930 | 0.999 | 0.990 | 0.491 |
| gram9-plural-verbs | 702 | 0.988 | 0.940 | 0.562 |

**overall accuracy**: mean 0.925, best layer 3 (0.943), layer 0 0.923, layer 11 0.854
**semantic mean**: 0.788; **grammatical mean**: 0.937
**random-pair control consistency**: mean 0.050 (category consistency should clearly exceed this)

## king - man + woman, top-5 neighbors per layer

- L0: queen (0.957), princess (0.89), wife (0.855), women (0.848), girl (0.839)
- L1: queen (0.957), princess (0.884), prince (0.819), wife (0.803), girl (0.799)
- L2: queen (0.96), princess (0.896), prince (0.823), wife (0.808), women (0.805)
- L3: queen (0.967), princess (0.9), prince (0.821), women (0.804), girl (0.802)
- L4: queen (0.965), princess (0.902), prince (0.834), women (0.818), wife (0.81)
- L5: queen (0.96), princess (0.9), prince (0.83), girl (0.821), women (0.82)
- L6: queen (0.966), princess (0.907), women (0.847), prince (0.846), girl (0.842)
- L7: queen (0.976), princess (0.923), prince (0.871), wife (0.862), girl (0.859)
- L8: queen (0.98), princess (0.932), prince (0.893), girl (0.88), wife (0.879)
- L9: queen (0.988), princess (0.949), prince (0.921), wife (0.916), women (0.909)
- L10: queen (0.987), princess (0.964), prince (0.955), wife (0.951), daughter (0.949)
- L11: queen (0.994), princess (0.984), wife (0.983), daughter (0.981), prince (0.981)

## Module-2 reference curve (frozen definition)

For each Pythia checkpoint: re-filter this question set by the Pythia tokenizer's single-token rule, re-extract protocol-B reps, then replay (1) overall 3CosAdd accuracy per layer and (2) semantic/grammatical direction consistency per layer. Random-pair control with the same seed.

Figure: `results/01_static_determinacy/module0_layerwise.png`. Reps: `data/reps/analogy_words_gpt2small.npz`. Filtered set: `data/analogy_filtered.json`.

## 术语与阅读指南（2026-09-22 补）

- **Google Analogy Test（questions-words）**：Mikolov et al. 2013 的类比测验集，19544 题、14 类。每题形如"a 之于 b 如同 c 之于 ?"（记作 a:b::c:d，例 man:woman::king:queen）；答对 = 在候选词表中 argmax 命中 d。本项目用 tomasmcz/word2vec_analogy 镜像。
- **单token过滤（spaced form）**：只保留四个词在 GPT-2 BPE 下都是单 token 的题（词形取带前导空格的句中形式，如 " king"）；过滤后 10885 题、640 词。3CosAdd 的候选词表 = 这 640 词减去该题的 3 个查询词（a、b、c）。
- **协议B（protocol B，表示提取）**：把词 w 填入 12 个模板句的 X 槽（句首 X 不加前导空格），逐层取目标词 token span 上残差流的均值，再对 12 个模板取均值 → 每词每层一个 768 维向量。层 l 的表示 = `blocks.{l}.hook_resid_post`（第 l 个 transformer block 的输出残差流）：L0 = 第一个 block 的输出，L11 = 最后一个 block 的输出（未经 ln_final）。
- **3CosAdd**：Mikolov et al. 2013 的类比求解规则。对 a:b::c:d，先把每个词的表示 L2 归一化得 ê(·)，查询向量 q = normalize(ê(b) − ê(a) + ê(c))，在候选词表中取与 q 余弦最大者；准确率 = 命中率。（本实现两次归一化，是"真余弦"版 3CosAdd。）
- **direction consistency（方向一致性）**：检验"关系 = 单一线性方向"假说（parallelogram 模型）。类别内每个词对 (a,b) 取偏移 o = rep(b) − rep(a)（原始、未归一化表示之差），把每个 o 归一化后计算类别内平均两两余弦（不含自身对）。≈1 = 该关系共享同一方向；≈0 = 各词对方向互不相关。逐层计算，表中为 12 层均值。
- **random-pair control（随机词对对照）**：从 640 词随机抽 200 对做同一统计（seed 42）→ 0.050。类别一致性必须显著超过它才有意义。
- **semantic / grammatical 类别**：前 5 类（capital-common-countries、capital-world、city-in-state、currency、family）是语义关系；gram1–gram9 是语法/形态关系。
- **"高准确率 + 中等一致性"为何不矛盾**：3CosAdd 是 argmax——只要求查询向量离正确答案最近，不要求所有词对的偏移严格平行。一致性 ~0.5（远高于随机的 0.05）说明关系方向只被部分共享。这正是本项目的入口：若概念身份不完全由单一线性方向承载，它可能由"与全部 probe 的标量关系整体"（关系档案）承载——即模块1测量的 Yoneda-ness。
- **currency 为何失败（0.199）**：已知难点：货币词低频且多义（won、dram 等），且在仅 640 词的候选表中 argmax 易被高频词抢占。其余相对较低的是 city-in-state（0.799）与 gram2-opposite（0.799）。
- **本模块定位**：管道验证（复现已知现象：king−man+woman≈queen 全层成立、语法类 0.937 > 语义类 0.788）+ 冻结模块2参照曲线的定义（见上节）。不是论文卖点（notes §4）。