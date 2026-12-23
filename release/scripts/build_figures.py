from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import src.v2_figures as base

OUT = ROOT / "release" / "figures"
COLORS = base.COLORS
STEPS = base.STEPS
sx = base.sx
label = base.label


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, xy, width, height, text, edge, face, fontsize=11, weight="normal") -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax.transAxes, facecolor=face, edgecolor=edge, linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, transform=ax.transAxes,
            ha="center", va="center", fontsize=fontsize, color="#17202A", weight=weight,
            linespacing=1.35)


def arrow(ax, start, end, color="#566573") -> None:
    ax.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": color,
                            "shrinkA": 2, "shrinkB": 2})


def graphical_abstract() -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    ax.text(0.5, 0.94, "Concepts as relational profiles", transform=ax.transAxes,
            ha="center", va="center", fontsize=24, weight="bold", color="#003366")
    ax.text(0.5, 0.875, "A Yoneda-inspired measurement of directional decodability and its limits",
            transform=ax.transAxes, ha="center", fontsize=13, color="#424949")

    xs = [0.025, 0.275, 0.525, 0.775]
    labels = [
        "Concept representation\n+ finite probe relations",
        "Split-A centering\n+ cosine profiles",
        "Shared ridge readout\nfit on A only",
        "Held-out split B\ndirectional cosine",
    ]
    for x, text in zip(xs, labels):
        box(ax, (x, 0.57), 0.20, 0.19, text, COLORS[0], "#EAF2F8", fontsize=12, weight="bold")
    for i in range(3):
        arrow(ax, (xs[i] + 0.205, 0.665), (xs[i + 1] - 0.006, 0.665))

    box(ax, (0.035, 0.19), 0.28, 0.25,
        "CONTROL LESSON\nUncentered shuffled: 0.975\nCentered shuffled: 0.035\n\nPreprocessing determines\nwhat the score means",
        COLORS[2], "#E8F6F3", fontsize=11)
    box(ax, (0.36, 0.19), 0.28, 0.25,
        "DEVELOPMENTAL HYPOTHESIS\nEarly peak → valley → partial rebound\nThree Pythia scales\n\nDescriptive: one training run each",
        COLORS[0], "#EAF2F8", fontsize=11)
    box(ax, (0.685, 0.19), 0.28, 0.25,
        "EVIDENTIAL BOUNDARY\nDirection, not full reconstruction\nNot a proof of Yoneda or mechanism\n\nIndependent seed replication needed",
        COLORS[1], "#FDF2E9", fontsize=11)
    for x in [0.175, 0.50, 0.825]:
        arrow(ax, (0.875, 0.565), (x, 0.445), color="#7B7D7D")
    ax.text(0.5, 0.075, "Yoneda supplies the question; the measurements define where the interpretation stops.",
            transform=ax.transAxes, ha="center", fontsize=12, style="italic", color="#424949")
    save(fig, "graphical_abstract")


def protocol_figure() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    ax.axis("off")
    boxes = [
        (0.015, "Split A concepts\nand probes"),
        (0.215, "Subtract $\\mu_A$\nfrom A, B, probes"),
        (0.415, "Cosine profiles\n$\\phi(t)$"),
        (0.60, "Shared ridge\nfit on A only"),
        (0.80, "Held-out B\ndirectional cosine"),
    ]
    for i, (x, text) in enumerate(boxes):
        box(ax, (x, 0.43), 0.16, 0.30, text, COLORS[0], "#EAF2F8", fontsize=11)
        if i < len(boxes) - 1:
            arrow(ax, (x + 0.165, 0.58), (boxes[i + 1][0] - 0.008, 0.58))
    ax.text(0.5, 0.83, "Inductive relational-profile protocol", transform=ax.transAxes,
            ha="center", fontsize=17, weight="bold", color="#003366")
    ax.text(0.5, 0.19,
            "Held-out concepts never enter centering, probe selection, or ridge fitting.\nThe score measures direction only; representation norms are not reconstructed.",
            transform=ax.transAxes, ha="center", fontsize=11, color=COLORS[1], linespacing=1.5)
    save(fig, "fig1_schematic")


def dynamics_figure() -> None:
    stats = base.load("02_training_dynamics/module2_stats.json")
    late = base.load("02_training_dynamics/module2_late_followup.json")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7))
    for model, (color, marker, ls) in base.MODEL_STYLE.items():
        m = stats["models"][model]
        means = [m["bootstrap_final_layer"][str(s)]["mean"] for s in STEPS]
        lo = [m["bootstrap_final_layer"][str(s)]["ci_lo"] for s in STEPS]
        hi = [m["bootstrap_final_layer"][str(s)]["ci_hi"] for s in STEPS]
        axes[0].plot(sx(STEPS), means, marker=marker, ls=ls, ms=3, color=color, label=model)
        axes[0].fill_between(sx(STEPS), lo, hi, color=color, alpha=0.12)
        axes[1].plot(sx(STEPS), [m["ratio_final_layer"][str(s)] for s in STEPS],
                     marker=marker, ls=ls, ms=3, color=color, label=model)
        axes[2].plot(sx(STEPS), [late["models"][model]["trajectory"][str(s)]["effective_rank_split_A"]
                                  for s in STEPS], marker=marker, ls=ls, ms=3, color=color,
                     label="A-only" if model == "pythia-70m" else None)
        axes[2].plot(sx(STEPS), [late["models"][model]["trajectory"][str(s)]["effective_rank_all400"]
                                  for s in STEPS], marker="x", ls=":", ms=3, color=color, alpha=0.65,
                     label="all-400 descriptive" if model == "pythia-70m" else None)
    axes[0].axvspan(sx([8])[0], sx([128])[0], color="gray", alpha=0.08)
    axes[0].axvspan(sx([512])[0], sx([2000])[0], color=COLORS[0], alpha=0.06)
    axes[0].axvline(sx([2000])[0], color="black", ls="--", lw=0.8)
    axes[0].text(sx([35])[0], 0.852, "collapse window", ha="center", fontsize=6, color="dimgray")
    axes[0].text(sx([900])[0], 0.852, "induction window", ha="center", fontsize=6, color=COLORS[0])
    axes[0].text(sx([2000])[0] + 0.03, 0.835, "descriptive elbow 2000", fontsize=6, rotation=90, va="top")
    axes[0].set_ylim(0.54, 0.86)
    axes[0].set_ylabel("held-out directional cosine")
    axes[0].set_title("Directional decodability across training")
    axes[1].set_ylabel("held-out / in-sample fit")
    axes[1].set_title("Generalization ratio (reference, not upper bound)")
    axes[2].set_ylabel("participation ratio")
    axes[2].set_title("Effective-rank sensitivity")
    key_steps = [0, 32, 128, 512, 2000, 8000, 32000, 143000]
    for i, ax in enumerate(axes):
        ax.set_xlabel("log10(training step + 1)")
        ax.set_xticks(sx(key_steps), [str(s) for s in key_steps], rotation=30, ha="right")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
        label(ax, chr(65 + i))
    fig.tight_layout()
    save(fig, "fig2_dynamics")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = OUT
    graphical_abstract()
    protocol_figure()
    dynamics_figure()
    for function in (base.fig3, base.fig4, base.fig5, base.fig6, base.fig7):
        function()
    outputs = sorted(p for p in OUT.iterdir() if p.suffix in {".png", ".pdf"})
    report = {
        "source": "Local Matplotlib rendering; no external image-generation service used",
        "numerical_data_unchanged": True,
        "outputs": [{"path": p.name, "bytes": p.stat().st_size} for p in outputs],
    }
    (OUT / "figure_build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Built {len(outputs)} figure files in {OUT}")


if __name__ == "__main__":
    main()
