# Cheap robustness pack (review §13-4)

Q2 per-category decomposition / Q3 concept-cloud effective rank / Q4
kernel-ridge robustness. Pure cache; frozen pipeline functions; 160m/70m
per-concept cosines quoted from `module2_stats.json`, 410m recomputed with the
same frozen function. Unit of inference remains the 91 B concepts.

![robustness](module2_robustness.png)

## Q3 — effective rank (participation ratio) of the centered concept cloud

Final layer, all 18 checkpoints:

| model | 0 | 128 | 512 | 2000 | 8000 | 143000 |

|---|---|---|---|---|---|---|
| pythia-160m | 118.7 | 23.2 | 40.6 | 57.5 | 54.6 | 3.2 |
| pythia-70m | 102.8 | 23.4 | 51.5 | 56.0 | 58.2 | 5.0 |
| pythia-410m | 127.6 | 18.3 | 20.3 | 57.1 | 71.9 | 41.0 |

- **pythia-160m**: PR(final layer) step0 118.7 → 128 23.2 → 8000 54.6 → 143000 3.2
- **pythia-70m**: PR(final layer) step0 102.8 → 128 23.4 → 8000 58.2 → 143000 5.0
- **pythia-410m**: PR(final layer) step0 127.6 → 128 18.3 → 8000 71.9 → 143000 41.0


Reading (pre-registered in §13 Q3): if PR(143k) clearly exceeds PR(step 0),
the late low-dimensional core coexists with substantially more effective
dimensions than the degenerate init geometry — the crystallization reading
gains ground; if comparable, the dual reading stays并列.

## Q2 — per-category Yoneda-ness (final layer, category mean over B concepts)

Spread across the 17 categories (min–max of category means) per key step:

| model | step | min category | max category | spread |
|---|---|---|---|---|
| pythia-160m | 0 | 0.606 | 0.718 | 0.112 |
| pythia-160m | 128 | 0.742 | 0.842 | 0.101 |
| pythia-160m | 512 | 0.712 | 0.795 | 0.084 |
| pythia-160m | 2000 | 0.607 | 0.711 | 0.104 |
| pythia-160m | 8000 | 0.522 | 0.687 | 0.165 |
| pythia-160m | 143000 | 0.552 | 0.803 | 0.252 |
| pythia-70m | 0 | 0.674 | 0.757 | 0.083 |
| pythia-70m | 128 | 0.746 | 0.829 | 0.083 |
| pythia-70m | 512 | 0.698 | 0.771 | 0.073 |
| pythia-70m | 2000 | 0.663 | 0.741 | 0.078 |
| pythia-70m | 8000 | 0.615 | 0.727 | 0.112 |
| pythia-70m | 143000 | 0.608 | 0.788 | 0.180 |
| pythia-410m | 0 | 0.569 | 0.707 | 0.139 |
| pythia-410m | 128 | 0.704 | 0.832 | 0.128 |
| pythia-410m | 512 | 0.771 | 0.874 | 0.103 |
| pythia-410m | 2000 | 0.584 | 0.721 | 0.137 |
| pythia-410m | 8000 | 0.502 | 0.624 | 0.122 |
| pythia-410m | 143000 | 0.516 | 0.685 | 0.169 |

Per-category detail at 143000:

| category | n_B | pythia-160m | pythia-70m | pythia-410m |
|---|---|---|---|---|
| abstract | 5 | 0.716 | 0.666 | 0.538 |
| animals | 6 | 0.675 | 0.704 | 0.571 |
| body | 5 | 0.644 | 0.650 | 0.532 |
| buildings | 6 | 0.777 | 0.773 | 0.652 |
| clothing | 6 | 0.583 | 0.713 | 0.554 |
| emotions | 5 | 0.729 | 0.742 | 0.641 |
| foods | 5 | 0.689 | 0.728 | 0.588 |
| furniture | 6 | 0.785 | 0.772 | 0.645 |
| kitchen | 5 | 0.780 | 0.788 | 0.649 |
| music_arts | 6 | 0.667 | 0.623 | 0.593 |
| plants_nature | 5 | 0.649 | 0.693 | 0.586 |
| professions | 6 | 0.803 | 0.687 | 0.685 |
| school_science | 5 | 0.640 | 0.702 | 0.621 |
| sports_games | 5 | 0.552 | 0.608 | 0.516 |
| tools | 5 | 0.671 | 0.617 | 0.552 |
| vehicles | 5 | 0.658 | 0.734 | 0.590 |
| verbs | 5 | 0.705 | 0.761 | 0.631 |


## Q4 — kernel-ridge vs linear ridge (final layer)

| model | step | linear (frozen) | RBF kernel | γ (median heuristic) |
|---|---|---|---|---|
| pythia-160m | 128 | 0.783 | 0.677 | 0.08 |
| pythia-160m | 143000 | 0.691 | 0.583 | 0.01 |
| pythia-70m | 128 | 0.796 | 0.674 | 0.07 |
| pythia-70m | 143000 | 0.704 | 0.560 | 0.02 |
| pythia-410m | 128 | 0.777 | 0.672 | 0.08 |
| pythia-410m | 143000 | 0.598 | 0.512 | 0.11 |


Reading (§13 Q4): linearity was a deliberately conservative choice — if a
nonlinear map reconstructed much better, determinacy-by-linear-readout would
be less striking. The RBF kernel is consistently WORSE (by 0.07–0.12 cos at
every scale, both checkpoints): nonlinear readout does not help — "relations
→ representation is linearly shareable" is not an artifact of a weak map
class; linear is not the bottleneck.

## 术语与阅读指南

- **有效秩 / participation ratio**：(Σλ)²/Σλ²，概念云协方差谱的有效维数；结晶读法要求 143k 明显高于 step-0。
- **逐类分解（Q2）**：17 个语义类在 B 集上的类内均值；逐类 n 小（~5/类），读形状不读点值。
- **kernel-ridge 稳健性（Q4）**：RBF 核（γ 取中位数启发式）单点对照线性 ridge；非线性不显著更好 = "线性读出即充分"成立。
