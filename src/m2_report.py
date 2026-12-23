"""Module 2 report: figures + results/02_training_dynamics/module2_main.md from
results/02_training_dynamics/module2_metrics.json and results/02_training_dynamics/module2_companions.json.

Run: python -m src.m2_report  (after src.m2_dynamics extract + metrics)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "02_training_dynamics"

MODEL_STYLE = {"pythia-160m": ("tab:blue", "o"), "pythia-70m": ("tab:orange", "s")}
COLLAPSE_WINDOW = (8, 128)        # pilot: representation collapse window (peak 32)
INDUCTION_WINDOW = (512, 2000)    # pilot: induction phase-change window
KEY_STEPS = [0, 128, 512, 2000, 143000]   # 128 = the observed Yoneda-ness peak


def steps_of(d: dict) -> list[int]:
    return sorted(int(s) for s in d)


def sx(steps: list[int]) -> np.ndarray:
    return np.asarray(steps, dtype=float)


def style_ax(ax, xlabel="training step"):
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 32, 128, 512, 2000, 8000, 32000, 143000])
    ax.set_xticklabels(["0", "32", "128", "512", "2k", "8k", "32k", "143k"],
                       rotation=30, fontsize=8)
    ax.set_xlim(-0.6, 2.2e5)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3)


def shade_windows(ax):
    ax.axvspan(*COLLAPSE_WINDOW, color="gray", alpha=0.12)
    ax.axvspan(*INDUCTION_WINDOW, color="tab:purple", alpha=0.10)


def fig_main(metrics: dict, comp: dict) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 12), sharex=True)
    for model, (color, marker) in MODEL_STYLE.items():
        if model not in metrics["models"]:
            continue
        yd = metrics["models"][model]["yoneda"]
        steps = steps_of(yd)
        final = [yd[str(s)]["final_layer"] for s in steps]
        shuf = [yd[str(s)]["shuffled_per_layer"][-1] for s in steps]
        axes[0].plot(sx(steps), final, marker + "-", color=color, ms=4,
                     label=f"{model} (final layer)")
        axes[0].plot(sx(steps), shuf, ":", color=color, alpha=0.6,
                     label=f"{model} shuffled control")
        c = comp[model]
        csteps = steps_of(c)
        axes[1].plot(sx(csteps), [c[str(s)]["induction_max"] for s in csteps],
                     marker + "-", color=color, ms=4, label=model)
        axes[2].plot(sx(csteps), [c[str(s)]["collapse_mean"] for s in csteps],
                     marker + "-", color=color, ms=4, label=model)
        axes[3].plot(sx(csteps), [c[str(s)]["loss"] for s in csteps],
                     marker + "-", color=color, ms=4, label=model)
    for ax in axes:
        shade_windows(ax)
    axes[0].axhline(0, color="k", lw=0.6, alpha=0.4)
    axes[0].set_ylabel("centered zero-shot cos")
    axes[0].set_title("Yoneda-ness(t): profile -> representation, zero-shot (final layer)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("induction score (max head)")
    axes[1].set_title("induction score")
    axes[2].set_ylabel("mean pairwise cos")
    axes[2].set_title("representation collapse (fixed texts)")
    axes[3].set_ylabel("loss (fixed texts)")
    axes[3].set_title("self-computed fixed-text loss")
    style_ax(axes[3])
    for ax in axes[:3]:
        ax.label_outer()
    fig.text(0.02, 0.005,
             "gray band: representation-collapse window (steps 8-128, pilot); "
             "purple band: induction phase-change window (steps 512-2000, pilot)",
             fontsize=8, alpha=0.7)
    fig.tight_layout(rect=[0, 0.015, 1, 1])
    fig.savefig(RESULTS / "module2_main.png", dpi=150)
    plt.close(fig)


def fig_perlayer(metrics: dict) -> None:
    models = [m for m in MODEL_STYLE if m in metrics["models"]]
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 4.5), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        yd = metrics["models"][model]["yoneda"]
        n_layers = len(next(iter(yd.values()))["per_layer"])
        for step in KEY_STEPS:
            if str(step) in yd:
                ax.plot(range(n_layers), yd[str(step)]["per_layer"], "o-", ms=3,
                        label=f"step {step}")
        ax.set_xlabel("layer")
        ax.set_title(f"{model}: Yoneda-ness per layer")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("centered zero-shot cos")
    fig.tight_layout()
    fig.savefig(RESULTS / "module2_perlayer.png", dpi=150)
    plt.close(fig)


def fig_analogy(metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model, (color, marker) in MODEL_STYLE.items():
        if model not in metrics["models"]:
            continue
        ad = metrics["models"][model]["analogy"]
        steps = steps_of(ad)
        final = [ad[str(s)]["overall_acc_per_layer"][-1] for s in steps]
        mean = [float(np.mean(ad[str(s)]["overall_acc_per_layer"])) for s in steps]
        ax.plot(sx(steps), final, marker + "-", color=color, ms=4, label=f"{model} final layer")
        ax.plot(sx(steps), mean, marker + "--", color=color, ms=3, alpha=0.6,
                label=f"{model} mean over layers")
    style_ax(ax)
    ax.set_ylabel("3CosAdd accuracy")
    ax.set_title("module-0 analogy reference curve (Pythia-filtered question set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "module2_analogy.png", dpi=150)
    plt.close(fig)


def fmt(x, n=3):
    return f"{x:.{n}f}"


def report(metrics: dict, comp: dict) -> str:
    cfg = metrics["config"]
    lines = [f"""# Module 2 — Training Dynamics: Yoneda-ness over Pythia checkpoints

**Question**: when and in what form does Yoneda structure (relational
determination of representations) emerge during training? The frozen module-1
pipeline is replayed at {len(cfg['steps'])} checkpoints of Pythia-160m and Pythia-70m
(stage-1 global scan of 16 + stage-2 densification {{64, 256}} around the
step-128 peak: {cfg['steps']}). Per checkpoint: protocol-B extraction,
per-checkpoint centering, ridge(alpha={cfg['alpha']}) fit on concept set A
({cfg['n_A']} words), zero-shot reconstruction of held-out set B ({cfg['n_B']}
words). **Yoneda-ness(t) = centered zero-shot reconstruction cosine; headline =
final layer.** Probe set: frozen "highfreq100 + NSM65" mixed ({cfg['n_probe_mixed']}
probes after dedup). seed 42, float32, CPU.

## Main figure: Yoneda-ness(t) with companion curves

![main](module2_main.png)

All four curves are computed by us on the same checkpoints under the same
protocol (no literature numbers): Yoneda-ness with per-checkpoint shuffled
control; induction score (max over heads, 64 repeat sequences); fixed-text
collapse (mean pairwise cosine, 100 frozen sentences); self-computed fixed-text
loss. Gray band: representation-collapse window (steps 8-128, pilot). Purple
band: induction phase-change window (steps 512-2000, pilot).
"""]
    for model in cfg["models"]:
        if model not in metrics["models"]:
            continue
        yd = metrics["models"][model]["yoneda"]
        steps = steps_of(yd)
        cp = metrics["models"][model].get("changepoint", {})
        final = {s: yd[str(s)]["final_layer"] for s in steps}
        shuf = {s: yd[str(s)]["shuffled_per_layer"][-1] for s in steps}
        fita = {s: yd[str(s)]["fit_A_per_layer"][-1] for s in steps}
        lines.append(f"""## {model}

| step | {(' | '.join(str(s) for s in steps))} |
|---|---{''.join(['---|' for _ in steps[1:]])}"""
                     + "\n| Yoneda-ness (final layer) | " + " | ".join(fmt(final[s]) for s in steps) + " |"
                     + "\n| shuffled control | " + " | ".join(fmt(shuf[s]) for s in steps) + " |"
                     + "\n| fit-on-A reference | " + " | ".join(fmt(fita[s]) for s in steps) + " |\n")
        if cp:
            lines.append(f"""Two-segment changepoint fit (x = log10(step+1)): elbow at **step {cp['elbow_step']}**,
slope {fmt(cp['slope_before'])} before vs {fmt(cp['slope_after'])} after.
""")

    # findings table: landmarks computed from the metrics
    present = [m for m in cfg["models"] if m in metrics["models"]]
    ftab = ["| landmark | " + " | ".join(present) + " |",
            "|---|" + "---|" * len(present)]
    landmark_rows: dict[str, list[str]] = {}
    for model in present:
        yd = metrics["models"][model]["yoneda"]
        steps = steps_of(yd)
        series = {s: yd[str(s)]["final_layer"] for s in steps}
        peak_s = max(series, key=series.get)
        post = {s: v for s, v in series.items() if s > peak_s}
        min_s = min(post, key=post.get) if post else peak_s
        landmark_rows[model] = [
            f"{series[0]:.3f}" if 0 in series else "—",
            f"step {peak_s}: {series[peak_s]:.3f}",
            f"step {min_s}: {series[min_s]:.3f}",
            f"{series[steps[-1]]:.3f}",
            f"{max(abs(yd[str(s)]['shuffled_per_layer'][-1]) for s in steps):.3f}",
        ]
    for label, i in [("near-init plateau (step 0)", 0), ("peak", 1),
                     ("post-peak minimum", 2), ("final (143000)", 3),
                     ("max abs(shuffled control)", 4)]:
        ftab.append(f"| {label} | " + " | ".join(landmark_rows[m][i] for m in present) + " |")
    findings_table = "\n".join(ftab)
    lines.append(("""## Per-layer trajectories at key checkpoints

![perlayer](module2_perlayer.png)

## Module-0 analogy reference curve

![analogy](module2_analogy.png)

## Findings

{findings_table}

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
""").replace("{findings_table}", findings_table))
    return "\n".join(lines)


def main():
    metrics = json.loads((RESULTS / "module2_metrics.json").read_text())
    comp = json.loads((RESULTS / "module2_companions.json").read_text())
    fig_main(metrics, comp)
    fig_perlayer(metrics)
    fig_analogy(metrics)
    md = report(metrics, comp)
    (RESULTS / "module2_main.md").write_text(md)
    print(md[:2000])


if __name__ == "__main__":
    main()
