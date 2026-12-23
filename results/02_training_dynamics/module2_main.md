# Module 2 — Training Dynamics: Yoneda-ness over Pythia checkpoints

**Question**: when and in what form does Yoneda structure (relational
determination of representations) emerge during training? The frozen module-1
pipeline is replayed at 18 checkpoints of Pythia-160m and Pythia-70m
(stage-1 global scan of 16 + stage-2 densification {64, 256} around the
step-128 peak: [0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, 143000]). Per checkpoint: protocol-B extraction,
per-checkpoint centering, ridge(alpha=1.0) fit on concept set A
(309 words), zero-shot reconstruction of held-out set B (91
words). **Yoneda-ness(t) = centered zero-shot reconstruction cosine; headline =
final layer.** Probe set: frozen "highfreq100 + NSM65" mixed (136
probes after dedup). seed 42, float32, CPU.

## Main figure: Yoneda-ness(t) with companion curves

![main](module2_main.png)

All four curves are computed by us on the same checkpoints under the same
protocol (no literature numbers): Yoneda-ness with per-checkpoint shuffled
control; induction score (max over heads, 64 repeat sequences); fixed-text
collapse (mean pairwise cosine, 100 frozen sentences); self-computed fixed-text
loss. Gray band: representation-collapse window (steps 8-128, pilot). Purple
band: induction phase-change window (steps 512-2000, pilot).

## pythia-160m

| step | 0 | 2 | 8 | 32 | 64 | 128 | 256 | 512 | 1000 | 2000 | 3000 | 4000 | 5000 | 8000 | 16000 | 32000 | 64000 | 143000 |
|---|------|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Yoneda-ness (final layer) | 0.657 | 0.657 | 0.659 | 0.649 | 0.762 | 0.783 | 0.782 | 0.750 | 0.721 | 0.666 | 0.642 | 0.632 | 0.620 | 0.608 | 0.622 | 0.642 | 0.652 | 0.691 |
| shuffled control | -0.010 | -0.010 | -0.010 | -0.016 | -0.018 | -0.049 | -0.072 | -0.028 | -0.026 | -0.045 | -0.047 | -0.062 | -0.065 | -0.025 | -0.066 | -0.045 | -0.055 | -0.154 |
| fit-on-A reference | 0.803 | 0.803 | 0.804 | 0.799 | 0.828 | 0.838 | 0.833 | 0.826 | 0.810 | 0.765 | 0.747 | 0.734 | 0.722 | 0.713 | 0.712 | 0.713 | 0.715 | 0.718 |

Two-segment changepoint fit (x = log10(step+1)): elbow at **step 2000**,
slope 0.041 before vs 0.018 after.

## pythia-70m

| step | 0 | 2 | 8 | 32 | 64 | 128 | 256 | 512 | 1000 | 2000 | 3000 | 4000 | 5000 | 8000 | 16000 | 32000 | 64000 | 143000 |
|---|------|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Yoneda-ness (final layer) | 0.717 | 0.717 | 0.717 | 0.707 | 0.737 | 0.796 | 0.788 | 0.746 | 0.758 | 0.702 | 0.696 | 0.687 | 0.678 | 0.669 | 0.672 | 0.668 | 0.681 | 0.704 |
| shuffled control | 0.023 | 0.023 | 0.025 | 0.029 | 0.066 | 0.086 | 0.060 | -0.005 | 0.010 | -0.030 | -0.048 | -0.031 | -0.053 | -0.047 | -0.054 | -0.025 | -0.026 | -0.119 |
| fit-on-A reference | 0.834 | 0.834 | 0.834 | 0.832 | 0.830 | 0.852 | 0.842 | 0.826 | 0.836 | 0.790 | 0.787 | 0.781 | 0.776 | 0.766 | 0.765 | 0.757 | 0.767 | 0.761 |

Two-segment changepoint fit (x = log10(step+1)): elbow at **step 2000**,
slope 0.021 before vs -0.002 after.

## Per-layer trajectories at key checkpoints

![perlayer](module2_perlayer.png)

## Module-0 analogy reference curve

![analogy](module2_analogy.png)

## Findings

| landmark | pythia-160m | pythia-70m |
|---|---|---|
| near-init plateau (step 0) | 0.657 | 0.717 |
| peak | step 128: 0.783 | step 128: 0.796 |
| post-peak minimum | step 8000: 0.608 | step 32000: 0.668 |
| final (143000) | 0.691 | 0.704 |
| max abs(shuffled control) | 0.154 | 0.119 |

The qualitative pattern is shared by both scales: a near-init plateau, a small
dip at the collapse peak (step 32), a **Yoneda-ness peak at step 128 — right
after the collapse window closes and well before the induction phase change
(512-2000)** — then a decline through the induction window to a broad minimum
plateau (steps ~8000-32000), followed by slow late recovery. Per-layer
trajectories show the decline is led by the late layers: early/mid layers keep
gaining relational determinacy through the induction window while the final
layers reorganize.

Against the three candidate narratives (notes §4): relational determinacy of
the final layer is already high — indeed maximal — **before** the induction
mechanism forms, so Yoneda structure is not a byproduct of the phase change;
the data favor the "foundation" ordering, with the twist that the final-layer
signal then partially dissolves as the induction circuitry installs (recovery
resumes later). The analogy reference curve rises monotonically through the
same window — a dissociation: relational determinacy of representations is not
task capability. One companion-curve novelty: the 70m induction score decays
late in training (0.96 at step 5000 -> 0.40 at 32000 -> 0.57 at 143000) while
160m's stays high (~0.93-0.97) — induction heads can be partially transient at
smaller scale.

Controls: the shuffled control stays small at every checkpoint (|cos| <= 0.15
vs signal 0.6-0.8; slightly negative late — anticorrelation also counts as
failure), so the curve is not a metric artifact. Step 0 is
the random-init natural control; per module 1, degenerate low-rank geometry can
make reconstruction *easy* without relational organization, so the near-init
plateau is an interpretation anchor, not a lower bound. Centering is per
checkpoint.

## Data & method notes

- Weights: EleutherAI/pythia-{70m,160m} (standard, non-deduped revisions),
  loaded via the mirror fallback path (`src/extract.py`).
- Extraction: batched protocol B (groups of equal token length; no padding, no
  attention mask), gated per model against the validated single-text path
  (max abs diff ~1e-4, cosine 1.0).
- Pythia vocab: `data/module2_vocab_pythia.json` — m1 concepts re-filtered under
  the GPT-NeoX tokenizer (10/400 rejected, topped up from the same pools), A/B
  inherited for survivors; probes highfreq100 + NSM62 -> mixed 136 after dedup.
- Analogy: question set re-filtered under the Pythia tokenizer
  (`data/analogy_filtered_pythia.json`), replayed per the module-0 frozen
  definition (3CosAdd per layer + direction consistency, random-pair control).
- Raw numbers: `results/02_training_dynamics/module2_metrics.json`, `results/02_training_dynamics/module2_companions.json`.

## 术语与阅读指南

- **Yoneda-ness(t)**：训练步数 t 处，"关系档案 → 表示"共享映射的零样本重构精度（中心化余弦）。每个 checkpoint 内重新拟合 ridge——跨 checkpoint 比较的是该训练阶段**可达**的精度，不是同一个映射的表现。
- **逐checkpoint中心化（per-checkpoint centering）**：每个 checkpoint 分别减去该 checkpoint 的概念分布均值（400 概念逐层平均）。不这样做指标会被窄锥几何污染（模块1的核心教训）。
- **头条 = 末层（headline = final layer）**：主读数取最后一个 block 输出层（160m 的 L11，70m 的 L5）；全层轨迹见逐层图。
- **probe 集（mixed 136）**：冻结决策"高频100+NSM65"：wordfreq 高频前 100 词 + NSM 语义 primes（Pythia 过滤后 62 个），去重后 136。模块1发现 NSM 在 GPT-2 规模效率垫底，本模块在更大模型上复查该假说。
- **伴随曲线（companion curves）**：同一 checkpoint、同一协议下自计算的三条参照——induction score（重复随机序列协议，max over heads）、表示坍缩（100 句冻结文本的平均两两余弦）、固定文本 loss（同一文本集的逐 token 交叉熵均值）。用来区分"Yoneda 涌现"与"各向同性恢复"等混淆。
- **打乱对照（shuffled control）**：把概念与 profile 错配后重跑重构。各 checkpoint 都保持小值（|cos|≤0.15，相对 0.6-0.8 的信号）；明显非零即度量伪影。末段略偏负——反相关同样算"失败"。
- **step 0**：随机初始化对照。注意它**不是下限**（模块1：退化低秩几何反而使重构偏易），只作解释锚点。
- **拐点检测（changepoint）**：x = log10(step+1) 上对 Yoneda-ness 做两段线性最小二乘拟合，取 SSE 最小的切分点；分辨率上限 1000 步（512→1000 有缝隙，notes §4 已声明）。
- **symlog 横轴**：linthresh=1——0 与 2 等早期步线性显示，之后对数展开。
- **坍缩窗口 / induction 窗口**：pilot 实测锚点（坍缩 step 8-128 峰在 32；induction 相变 512-2000），图中灰/紫底纹。两窗口时间分离是 pilot 的关键发现：它让 Yoneda-ness 曲线的解读不受两混淆重叠之苦。
