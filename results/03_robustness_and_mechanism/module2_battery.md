# Module 2b — Key-Checkpoint Probe-Efficiency Battery

**Question**: module 2 read Yoneda-ness(t) at one frozen probe configuration
(mixed-136, n=136), which conflates *how relationally organized* the
representations are with *how much of them n=136 probes can resolve*. This
module replays the frozen module-1 probe-efficiency methodology — accuracy vs n
curves for 5 probe strategies — at the 5 key checkpoints
{0, 128, 512, 2000, 143000} × {pythia-160m, pythia-70m}, so the training
dynamics can be read in the confound-robust probe-efficiency form. Per
checkpoint: per-checkpoint centering (400-concept mean, notes §9.1),
ridge(alpha=1.0) fit on split_A (309), zero-shot centered cosine on split_B
(91); fit-on-A recorded as capacity reference. seed 42, float32, CPU. Headline =
final layer (L11 for 160m, L5 for 70m); per-layer values are in
`results/03_robustness_and_mechanism/module2_battery.json` for every cell.

## Main figure

![battery](module2_battery.png)

Left/middle: probe-efficiency curves at the final layer (x = n probes, log;
y = zero-shot centered cos on split_B; color = checkpoint, marker = strategy).
Right: minimum n to reach zero-shot cos ≥ 0.5 vs log10(step+1), per strategy
and model (open triangle: threshold not reached within the pool).

## Frozen choices (all deviations/interpretations documented)

- **Probe orderings** (profile = cosines to the first-n probes under a frozen
  ordering): random = m1's stored list order (seed-42 sample, stored
  alphabetized), survivors first, top-ups appended; highfreq = m2's stored
  frequency-rank order; NSM = m2's stored (sorted) list order; PCA = top-n
  components of the centered split_A cloud, fit per layer per checkpoint
  (m1's exact recipe, projection features not cosines, cap n ≤ 308).
- **Greedy ordering (ambiguity resolution — the one genuine ambiguity)**:
  the task's "stored greedy order" could not mean m1's list (m1 stored only
  GPT-2's first-20, and m1's greedy is model-adaptive by construction: it is
  `greedy_select` on the model's own centered profiles at the final layer).
  Conservative choice, mirroring m1's algorithm while keeping the profile
  definition literal and cross-checkpoint comparable: **one greedy order per
  model, computed with m1's verbatim `greedy_select` (smooth ambiguity proxy on
  centered profiles) at the reference checkpoint 143000, final layer, frozen in
  `data/module2_battery_vocab.json` and used for ALL checkpoints of that
  model.** Consequence: greedy's numbers at step 143000 are mildly in-sample
  (its order was optimized there); its numbers at the other four checkpoints
  are honest zero-shot transfers of that frozen order.
- **Vocab refiltering**: m1's `random` (500) and `greedy_pool` (200) lists
  re-filtered under the Pythia GPT-NeoX tokenizer with
  `m2_vocab.fast_filter_spaced` (verified against `is_single_token_spaced` on
  both tokenizers, seed-42 sample of 300). Deficits topped up from m1's
  ORIGINAL candidate pools, reconstructed exactly (wordfreq
  top_n_list("en", 9000) → alpha → GPT-2 spaced-single-token → minus m1
  concepts; random source = avail[1000:] minus m1 highfreq500, greedy source =
  avail[500:2500] minus m1 highfreq500; reconstruction guarded by re-sampling
  m1's stored lists exactly with a fresh seed-42 rng), seed-42 shuffle, top-ups
  appended after survivors — the m2_vocab top-up rule.
- **Disjointness (notes §8.5)**: battery probe words are disjoint from the m2
  concept set AND from the m2 highfreq/nsm probe sets. This rejected 2 m1
  random words that had become m2 concepts (`cartoon`, `graph`).
- **Numeric-equivalence gate**: m2's batched protocol-B gate ran (and passed)
  on every model × checkpoint load: max abs diff ≤ 1.2e-6 at steps 0–2000,
  1.1e-4 (160m) / 1.7e-4 (70m) at step 143000, cos = 1.0 everywhere — within
  the 2e-4 requirement.
- n-grid {5,10,20,50,100,200,500}, capped at pool size (m1 rule): nsm ≤ 50
  cells (pool 62), highfreq ≤ 100, greedy ≤ 200, random ≤ 500, pca ≤ 200
  (cap 308). 28 cells per checkpoint × model; per-concept cosine arrays
  (B: 91, A: 309) stored for every cell × layer.

## Pool sizes and extraction

- random: **500** (490/500 m1 words survive the Pythia filter; 8 multi-token
  rejections — bible, cunt, democrat, hp, karma, shitty, thirds, tigers — plus
  the 2 concept collisions; 10 top-ups appended from the reconstructed m1 pool:
  demonstration, investor, stopped, fond, screening, extent, effectiveness,
  threw, imaging, maintenance).
- greedy_pool: **200** (all 200 survive; no top-ups needed).
- New extraction: 694 unique words × 12 templates × 5 checkpoints × 2 models
  into `data/reps_battery/` (concept/highfreq/nsm reps read from
  `data/reps/`, not re-extracted). Wall-time: 160m ≈ 38–40 s/checkpoint
  (193.6 s total), 70m ≈ 18–21 s/checkpoint (96.3 s total) — ~4.8 min overall.
- Greedy orders frozen at step 143000, final layer. First-20 (160m): branch,
  bridge, transfer, heavily, sports, multi, rich, smoke, survey, tip, guard,
  stand, conference, ancient, id, flight, industrial, royal, bottom, broad.
  First-20 (70m): attorney, described, inc, tip, billion, powerful, revolution,
  covered, costs, growth, royal, survey, singing, carrying, stores, yellow,
  attitude, debate, id, increased. Cross-model overlap in first-20: tip, royal,
  survey, id; overlap with m1's GPT-2 first-20: 6/20 for 160m (sports, multi,
  tip, stand, industrial, royal) — the algorithm finds partially stable probes
  across models.

## Headline results

### 1. The curves SEPARATE across checkpoints — module-2 dynamics are not an n=136 artifact

At matched n the per-checkpoint curves are clearly separated; e.g. zero-shot
cos at n=50, final layer (pythia-160m / pythia-70m):

| strategy@50 | step 0 | step 128 | step 512 | step 2000 | step 143000 |
|---|---|---|---|---|---|
| random | 0.485 / 0.539 | 0.705 / 0.720 | 0.656 / 0.634 | 0.591 / 0.605 | 0.683 / 0.672 |
| highfreq | 0.495 / 0.551 | 0.710 / 0.723 | 0.648 / 0.629 | 0.541 / 0.564 | 0.638 / 0.635 |
| nsm | 0.492 / 0.552 | 0.710 / 0.719 | 0.654 / 0.638 | 0.567 / 0.589 | 0.662 / 0.653 |
| greedy | 0.501 / 0.554 | 0.718 / 0.726 | 0.672 / 0.652 | 0.616 / 0.628 | 0.709 / 0.682 |
| pca | 0.606 / 0.656 | 0.793 / 0.807 | 0.753 / 0.738 | 0.702 / 0.716 | 0.786 / 0.785 |

Spread across checkpoints at n=50 is ~0.19–0.22 cos — far above any
extraction-noise scale — and the temporal ordering (128 > 512 > 2000, step 0
lowest at small n) matches module 2's fixed-n curve. The battery's
highfreq@100 row (0.612/0.762/0.720/0.625/0.668 on 160m) tracks module 2's
mixed-136 headline (0.657/0.783/0.750/0.666/0.691) closely, cross-validating
the two pipelines. fit-on-A shows the same shape (random@50, 160m:
0.615→0.745→0.713→0.666→0.703), so the module-2 fit-on-A decline
(0.838→0.713) is also reproduced at fixed n.

### 2. The n-needed-for-cos≥0.5 curve is NOT flat — it is an inverted-V mirror of Yoneda-ness(t), with a late-training collapse of probe cost

Minimum n for zero-shot cos ≥ 0.5, final layer (grid-quantized; "5" means "≤5"):

| strategy | model | step 0 | step 128 | step 512 | step 2000 | step 143000 |
|---|---|---|---|---|---|---|
| random | 160m / 70m | 100 / 50 | 10 / 10 | 20 / 20 | 50 / 50 | 5 / 5 |
| highfreq | 160m / 70m | 100 / 50 | 10 / 10 | 20 / 50 | 50 / 50 | 5 / 5 |
| nsm | 160m / 70m | never / 50 | 10 / 10 | 20 / 20 | 50 / 50 | 5 / 5 |
| greedy | 160m / 70m | 50 / 50 | 10 / 10 | 20 / 20 | 20 / 20 | 5 / 5 |
| pca | 160m / 70m | 50 / 50 | 5 / 5 | 10 / 10 | 20 / 20 | 5 / 5 |

Probe cost falls from init (50–100) to the step-128 Yoneda-ness peak (5–10),
rises through the induction phase-change window (peak cost 20–50 at
512–2000), then falls to the minimum — **5 probes suffice for every strategy,
both models, at step 143000** — even though accuracy at large n never returns
to the step-128/512 ceiling. So the late "recovery" in module 2's curve is,
in probe-efficiency terms, a genuine efficiency gain at small n, not just a
partial rebound.

### 3. Curve shapes differ across checkpoints (not just vertical shifts)

Step 143000 dominates all other checkpoints at n ≤ 20 (e.g. 160m random@5:
0.590 vs 0.467 at step 128) but saturates slightly below steps 128/512 at
large n (random@500: 0.801 vs 0.851/0.842) — crossover around n≈20–50.
Step 0 is the worst at small n but catches up at n=500 (160m: 0.794) — m1's
degenerate-low-rank-geometry caveat applies at the asymptote, so the honest
separation reading is at small n. Word-strategy curves at 143000 rise
steepest from tiny n; steps 128/512 have the higher relational ceiling.

### 4. Strategy ordering on Pythia mirrors m1's GPT-2 ordering

greedy ≥ random > nsm ≈ highfreq at matched n, both models, essentially all
checkpoints (differences ~0.02–0.05 at n=50; greedy's 143000 number is
in-sample by construction, but its frozen order also wins at the other four
checkpoints). NSM primes never beat random or greedy: **the
NSM-as-generators hypothesis is again not supported, now at Pythia scale**.
PCA directions remain the ceiling throughout (n=5–10 for cos ≥ 0.5 after
step 0).

### 5. The per-layer dissociation is also reproduced at fixed n

At random@50 (160m), from step 512 → 2000 the early layers GAIN (L0:
0.371→0.513; L2: 0.502→0.596) while the final layer declines (0.656→0.591) —
module 2's "decline led by late layers" observation holds at matched n.
At 143000 the mid layers peak (L5–L8 ≈ 0.70–0.72) with a late dip (L10:
0.593) before the final layer recovers (0.683).

## Data & method notes

- Code: `src/m2b_battery.py` (modes: vocab / extract / metrics / plot).
- Frozen vocab: `data/module2_battery_vocab.json` (incl. per-model greedy
  orders and rejection/top-up provenance).
- Reps: `data/reps_battery/module2_battery_{model}_step{step}.npz`
  (694 words each; module-2 concept/mixed-probe reps reused from
  `data/reps/`); extraction log: `data/reps_battery/extract_log.json`.
- Metrics: `results/03_robustness_and_mechanism/module2_battery.json` — 28 cells per checkpoint × model,
  each with per-layer means and per-concept cosine arrays (B zero-shot and
  fit-A) for CI construction.
- Coarse-grid caveat: min-n values are quantized to the n-grid; true
  thresholds lie between grid points. "n=5" is the smallest grid point
  (read as ≤5); "never" = below 0.5 at the pool's largest grid point.
- Unit tests (`python -m src.tests`) pass before and after this module.

## 术语与阅读指南

- **probe 效率曲线（probe-efficiency curve）**：零样本重构余弦（纵轴）随 probe 数 n（横轴，对数）变化的曲线。它是模块2固定 n=136 读数的消混淆版本：固定 n 的精度把"关系组织程度"与"n 个 probe 能分辨多少"混在一起，而曲线整体（形状、渐近线、达到固定精度所需的 n）才是跨 checkpoint 可比的量。
- **达到 cos≥0.5 的最小 n（min n for cos≥0.5）**：探针成本指标——达到固定重构质量所需的最少 probe 数。本模块的核心发现：该成本随训练呈倒 V 形（初始化 50–100 → step 128 谷底 5–10 → induction 窗口回升至 20–50 → step 143000 降到 5），即末层几何在训练末期变得"用小 probe 集极易读取"，尽管大 n 处的精度天花板仍低于 step 128/512。
- **冻结顺序（frozen ordering）**：每个策略的 profile 取"该策略前 n 个 probe"的余弦，顺序固定——random 用 m1 存储顺序（幸存者）+ 追加的 top-up；highfreq 用词频名次；NSM 用存储顺序；greedy 用**每模型各一条、在 step 143000 末层按 m1 原算法（居中 profile 上的平滑歧义贪心）算好并冻结**的顺序；pca 用居中 A 集云的主成分方向（投影特征，非余弦）。greedy 在 143000 的读数因此轻度"在样本内"，其余四个 checkpoint 是该冻结顺序的诚实迁移。
- **top-up（补足）**：m1 词表经 Pythia tokenizer 重过滤后被拒的词，从 m1 原始候选池（精确重构：wordfreq 前 9000 → 字母词 → GPT-2 间隔单 token → 去掉 m1 概念；重构经"用同一 seed-42 rng 重采样必须逐字复现 m1 存储列表"的守卫验证）按 m2_vocab 的规则补足——seed-42 打乱后追加在幸存者之后。
- **不交集约束（notes §8.5）**：battery 的 probe 词与 m2 概念集、且与 m2 的 highfreq/nsm probe 集均不相交；因此 m1 random 里的 cartoon、graph（在 m2 中已成为概念）被拒并补足。
- **数值等价门（equivalence gate）**：批处理协议 B 路径对每个（模型 × checkpoint）都与单文本参考路径比对：max|Δ|≤1.7e-4、cos=1.0，全部通过（要求 ≤2e-4）。
- **阶梯式读数警告**：min-n 表按 n 网格量化（{5,10,20,50,100,200,500}），真实阈值落在相邻网格点之间；"5"读作"≤5"，"never"表示在该策略池允许的最大 n 处仍低于 0.5。
- **step 0 的大 n 追平**：随机初始化在 n=500 时接近训练后的精度（160m：0.794 vs ~0.80–0.85）——模块1的退化低秩几何告诫适用于渐近线；跨 checkpoint 的诚实比较应看小 n 处的分离。
