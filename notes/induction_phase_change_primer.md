# Induction相变：现象、解释与参考文献

> 背景读物，面向不熟悉机制可解释性（MI）领域的读者。
> 关联：`../archives/notes/yoneda_brainstorm_notes.md`（主研究方案，§3术语、§4模块2）

---

## 1. 什么是Induction Head

### 1.1 直觉例子

假设语言模型读到：

> "……Harry Potter 走进房间……（若干句后）……这时 Harry"

要预测 "Harry" 之后的 token，一个有效策略是：**回看 "Harry" 上一次出现时后面跟的是什么**（"Potter"），把它复制过来。这种"在上下文中查找重复模式并复制延续"的操作称为 **induction**（归纳）。

### 1.2 电路实现：跨层双head配合

Elhage et al. (2021) 在 "A Mathematical Framework for Transformer Circuits" 中识别出完成该操作的具体电路，由两层中各一个 attention head 配合实现：

1. **Previous token head**（较浅层）：每个位置都注意自己**前一个** token，把"我前面是 X"这条信息写进当前位置的残差流表示。
2. **Induction head**（较深层）：当序列中再次出现 token A 时，它用"前面是 A"这条信息去匹配——即注意到**上一次 A 出现之后的那个位置**（那里存着"我前面是 A，我是 B"），并把 B 的信息复制/提升到当前预测中。

形式上它实现的是 `[A][B] …… [A] → 预测 B`。这个电路被认为是 **in-context learning（上下文学习）的核心机制**——模型能从 prompt 里的几个例子"现场学会"任务，正是靠这类模式匹配与复制。

## 2. 什么是Induction相变

### 2.1 观察到的现象（Olsson et al., 2022）

Anthropic 团队在 "In-context Learning and Induction Heads"（2022）中追踪了几十个大小的模型在训练全程的内部结构，发现：

- **训练早期（约2B token之前）**：不存在 induction head，attention 模式无结构，模型几乎不具备 in-context learning 能力；
- **相变窗口（约2-2.5B token）**：在一个**非常窄**的训练窗口内，induction head 突然成型，in-context learning 度量急剧提升，训练 loss 出现可见的小拐点；
- **相变之后**：induction head 稳定存在，ICL 能力持续增强。

借用物理学比喻：这不是水温缓慢上升，而是水在沸点**突然汽化**——模型内部组织发生了一次质的重组。Olsson et al. 还排除了若干平凡解释：相变窗口不对应学习率调度、warmup 或 weight decay 的计划变化。

### 2.2 为什么这被认为是"相变"而非渐进改良

Olsson et al. 给出了三条论据链支持"induction head 的形成**导致**了 ICL 的跃升"（而非仅相关）：

1. **共变**：跨几十个不同规模、不同数据集的模型，induction head 度量与 ICL 度量在训练中紧密共同变化；
2. **消融**：人为移除/干预 induction head，会特异性地损害 ICL 能力；
3. **机制**：直接解析电路，确认其实现的就是"查找—复制"算法。

### 2.3 换算到 Pythia

Pythia 每训练步约 210 万 token（batch 1024 × 序列长 2048），故 2-2.5B token ≈ **step 950-1200**。注意该区域恰好在 Pythia 公开 checkpoint 的稀疏区（512 之后直接跳到 1000），公开 checkpoint 的时间分辨率（1000 步）可能不足以精确定位相变点——只能建立"先后关系"。

## 3. 文献中对相变的解释

### 3.1 电路协同形成门槛（composition barrier）

最常被援引的直觉解释：induction 电路需要**两个 head 跨层配合**才能工作。单独的 previous token head 没有直接用途，单独的 induction head 没有可读的信息——只有当两者**同时**开始形成时，彼此才为对方提供梯度信号。这种"鸡生蛋"的相互依赖导致：

- 形成前：任一组件孤立改进的收益接近于零，学习缓慢（平台期）；
- 一旦两者初步成形：互相强化，正反馈导致快速提升（相变）。

Olsson et al. 原文及相关后续讨论（如 2026 年 memo "Why induction heads emerge as a phase change"）均采用这类协同形成/阈值动力学的解释框架。

### 3.2 统计学习的阶段论（Edelman et al., 2024）

"The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains" 在受控的 Markov 链数据上训练 Transformer，解析出清晰的学习阶段：

1. 先学 **unigram** 统计（词的平均频率）；
2. 再学 **bigram** 统计（固定的一阶转移概率）；
3. 最后形成 induction head，学会**利用当前上下文**做推断（in-context 估计转移概率）。

相变被解释为：模型从"记忆固定统计量"转向"利用上下文动态推断"的算法切换。该工作在玩具设定下给出了阶段划分的理论刻画。

### 3.3 发育可解释性 / 奇异学习理论（Hoogland et al., 2024）

"The Developmental Landscape of In-Context Learning" 将 ICL 的获得刻画为**离散的发育阶段**（developmental stages），并提出用奇异学习理论（Singular Learning Theory）的局部学习系数（LLC）等指标**自动检测**阶段间的里程碑。该视角下，相变是损失地形（loss landscape）简并结构发生拓扑变化的外在表现。其里程碑检测方法可直接借用于我们的 Yoneda-ness 曲线拐点分析。

### 3.4 简单性偏置（Chen et al., 2024）

"Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs"（ICLR 2024，研究对象为掩码语言模型）发现：模型按**简单性顺序**获取能力，每种能力的获得伴随 loss 的突然下降。这为"能力涌现为何呈现阶梯状"提供了一般性解释：简单结构先被学到，复杂结构后学到，每次获得都是离散的。

### 3.5 平台期的机制：注意力配置的慢学习（Gopalani & Hu, NeurIPS 2025）

"What Happens During the Loss Plateau? Understanding Abrupt Learning in Transformers" 揭示了平台期内部的隐藏动力学：

- 平台期中模型常形成**可解释的部分解**，同时输出呈现强烈的**重复偏置**；
- 内部伴随**表示坍缩**（representation collapse）：不同 token 的隐藏状态趋于平行（两两余弦接近 1）；
- **最优注意力配置的缓慢学习是关键瓶颈**——注意力配置在平台期持续"暗中"进步，一旦越过阈值便触发快速收敛；
- 干预注意力可显著改变平台期长度；
- 这些现象在 Pythia 和 OLMo 的真实预训练早期同样得到验证（表示坍缩约在 step 1000 附近恢复）。

对我们项目的直接意义：训练早期的"表示坍缩"是重构类度量的**重大混淆变量**——坍缩期所有标量 profile 的余弦值都接近 1，profile 失去信息量。我们的 Yoneda-ness 曲线必须与坍缩度量同图呈现，才能区分"关系结构的真正涌现"与"各向同性的恢复"。

### 3.6 质疑与告诫

- **度量伪影之争**：Schaeffer et al. (2023) "Are Emergent Abilities of Large Language Models a Mirage?" 指出部分"涌现"是不连续度量造成的假象。但 Olsson et al. 使用的 induction/ICL 度量本身较连续，induction 相变的真实性在业内被较广泛接受；引用时仍宜提及该争论。
- **涌现的瞬时性**：Singh et al. (2023) "The Transient Nature of Emergent In-Context Learning in Transformers" 表明在某些训练设定下涌现能力会在后续训练中消退——训练动力学曲线的形态对超参敏感。
- **跨种子稳定性**：PolyPythias（van der Wal et al., 2025）用 50 个独立训练 run 表明 Pythia 的学习阶段跨随机种子总体稳定，但也存在离群 run——单模型曲线的普适性声明需要此类证据支撑。

## 4. 与本研究（Yoneda×LLM）的关系

1. **概念咬合**：induction head 字面上就是一个"查关系"的电路——"这个 token 上次跟谁共现？"它是 Transformer 把 token 间关系转化为预测的电路级实现。若 Yoneda-ness（表示的关系组织）与 induction score（关系的电路利用）同步涌现，则提示"按关系组织表示"与"用关系做计算"是同一次发育事件的两面（共涌现假设，见 notes §3）。
2. **里程碑对齐**：induction 相变窗口（≈step 950-1200）与表示坍缩恢复期（≈step 1000）都落在 Pythia 训练早期，是我们 checkpoint 抽样在 5000 步内加密的直接理由。
3. **方法借用**：induction score 的重复随机序列协议、Hoogland et al. 的里程碑检测方法，均可直接在相同 checkpoint、相同协议下自计算，避免与文献粗粒度数字的不可靠比较。

## 5. 参考文献

- Elhage, Nanda, Olsson et al. (2021), "A Mathematical Framework for Transformer Circuits", [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html)
- Olsson et al. (2022), "In-context Learning and Induction Heads", [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) / [arXiv:2209.11895](https://arxiv.org/abs/2209.11895)
- Edelman, Edelman, Goel, Malach & Tsilivis (2024), "The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains", [arXiv:2402.11004](https://arxiv.org/abs/2402.11004)
- Hoogland et al. (2024), "The Developmental Landscape of In-Context Learning", [PDF](https://www.suswei.com/publication/hoogland-2024-icl1/hoogland-2024-icl1.pdf)
- Chen, Shwartz-Ziv, Cho, Leavitt & Saphra (2024), "Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs" (ICLR 2024), [arXiv:2309.07311](https://arxiv.org/abs/2309.07311)
- Gopalani & Hu (NeurIPS 2025), "What Happens During the Loss Plateau? Understanding Abrupt Learning in Transformers", [arXiv:2506.13688](https://arxiv.org/abs/2506.13688)
- Biderman et al. (2023), "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling", [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)
- van der Wal et al. (2025), "PolyPythias: Stability and Outliers Across Fifty Language Model Pre-Training Runs", [arXiv:2503.09543](https://arxiv.org/pdf/2503.09543)
- Schaeffer, Miranda & Koyejo (2023), "Are Emergent Abilities of Large Language Models a Mirage?" (NeurIPS 2023), [arXiv:2304.15004](https://arxiv.org/abs/2304.15004)
- Singh et al. (2023), "The Transient Nature of Emergent In-Context Learning in Transformers", [arXiv:2311.08360](https://arxiv.org/abs/2311.08360)
