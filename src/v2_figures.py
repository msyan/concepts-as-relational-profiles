"""Rebuild all seven v2 figures from versioned JSON without touching paper/figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.v2_common import PAPER_FIGURE_MAP, RESULTS_V2, paper_figures_synchronized, save_json

OUT = RESULTS_V2 / "figures"
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MODEL_STYLE = {"pythia-70m": (COLORS[0], "o", "-"),
               "pythia-160m": (COLORS[1], "s", "--"),
               "pythia-410m": (COLORS[2], "^", "-.")}
STEPS = [0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000,
         16000, 32000, 64000, 143000]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def load(path: str) -> dict:
    return json.loads((RESULTS_V2 / path).read_text())


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def sx(steps) -> np.ndarray:
    return np.log10(np.asarray(steps, dtype=float) + 1)


def label(ax, text: str) -> None:
    ax.text(-0.14, 1.04, text, transform=ax.transAxes, fontweight="bold", fontsize=10, va="top")


def fig1() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.axis("off")
    boxes = [(0.02, "Split A concepts\nand probes"), (0.22, "Subtract μA\nfrom A, B, probes"),
             (0.42, "Cosine profiles\nφ(t)"), (0.60, "Shared ridge\nfit on A only"),
             (0.80, "Zero-shot B\ncentered cosine")]
    for i, (x, text) in enumerate(boxes):
        ax.text(x + 0.08, 0.62, text, ha="center", va="center", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.55", "facecolor": "#EAF2F8", "edgecolor": COLORS[0]})
        if i < len(boxes) - 1:
            ax.annotate("", xy=(boxes[i + 1][0] - 0.01, 0.62), xytext=(x + 0.17, 0.62),
                        xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 1.3})
    ax.text(0.5, 0.18, "V2: B never enters centering, greedy selection, or ridge fitting; raw representation caches are unchanged",
            ha="center", transform=ax.transAxes, color=COLORS[1])
    ax.set_title("A-only relational-profile reconstruction protocol")
    save(fig, "fig1_schematic")


def fig2() -> None:
    stats = load("02_training_dynamics/module2_stats.json")
    late = load("02_training_dynamics/module2_late_followup.json")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for model, (color, marker, ls) in MODEL_STYLE.items():
        m = stats["models"][model]
        means = [m["bootstrap_final_layer"][str(s)]["mean"] for s in STEPS]
        lo = [m["bootstrap_final_layer"][str(s)]["ci_lo"] for s in STEPS]
        hi = [m["bootstrap_final_layer"][str(s)]["ci_hi"] for s in STEPS]
        axes[0].plot(sx(STEPS), means, marker=marker, ls=ls, ms=3, color=color, label=model)
        axes[0].fill_between(sx(STEPS), lo, hi, color=color, alpha=0.12)
        axes[1].plot(sx(STEPS), [m["ratio_final_layer"][str(s)] for s in STEPS],
                     marker=marker, ls=ls, ms=3, color=color, label=model)
        axes[2].plot(sx(STEPS), [late["models"][model]["trajectory"][str(s)]["effective_rank_split_A"]
                                  for s in STEPS], marker=marker, ls=ls, ms=3, color=color, label="A-only" if model == "pythia-70m" else None)
        axes[2].plot(sx(STEPS), [late["models"][model]["trajectory"][str(s)]["effective_rank_all400"]
                                  for s in STEPS], marker="x", ls=":", ms=3, color=color, alpha=0.65,
                     label="all-400 descriptive" if model == "pythia-70m" else None)
    axes[0].axvspan(sx([8])[0], sx([128])[0], color="gray", alpha=0.08)
    axes[0].axvspan(sx([512])[0], sx([2000])[0], color=COLORS[0], alpha=0.06)
    axes[0].axvline(sx([2000])[0], color="black", ls="--", lw=0.8)
    axes[0].text(sx([35])[0], 0.852, "collapse window", ha="center", fontsize=6, color="dimgray")
    axes[0].text(sx([900])[0], 0.852, "induction window", ha="center", fontsize=6, color=COLORS[0])
    axes[0].text(sx([2000])[0] + 0.03, 0.835, "elbow 2000", fontsize=6, rotation=90, va="top")
    axes[0].set_ylim(0.54, 0.86)
    axes[0].set_ylabel("centered zero-shot cosine")
    axes[0].set_title("Determinacy across training")
    axes[1].set_ylabel("zero-shot / in-sample fit")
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


def fig3() -> None:
    m = load("01_static_determinacy/module1_metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    c = m["controls"]["highfreq@50"]
    values = [c["zeroshot_B"][-1], c["fit_A"][-1], c["shuffled"][-1], c["random_init"][-1],
              m["controls"]["synthetic_iid@50"]["zeroshot_B"],
              m["controls"]["glove_highfreq@50"]["zeroshot_B"]]
    names = ["zero-shot B", "in-sample A", "shuffled", "random init", "Gaussian", "GloVe"]
    axes[0].bar(np.arange(len(values)), values, color=[COLORS[0], COLORS[2], COLORS[3], COLORS[1], COLORS[4], COLORS[5]])
    axes[0].set_xticks(np.arange(len(values)), names, rotation=25, ha="right")
    axes[0].set_ylabel("final-layer cosine")
    axes[0].set_title("GPT-2 high-frequency probes, n=50")
    axes[0].grid(axis="y", alpha=0.2)
    for strat, color, marker in (("random", "gray", "o"), ("highfreq", COLORS[0], "s"),
                                 ("nsm", COLORS[2], "^"), ("greedy", COLORS[4], "d"),
                                 ("pca", COLORS[1], "x")):
        cells = []
        for n in m["config"]["n_grid"]:
            key = f"{strat}@{n}"
            if key in m["curves"]:
                cells.append((n, m["curves"][key]["cos"][-1]))
        axes[1].plot([x[0] for x in cells], [x[1] for x in cells], marker=marker,
                     color=color, ms=4, label=strat)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("number of probes (log scale)")
    axes[1].set_ylabel("zero-shot B cosine")
    axes[1].set_title("A-only probe-efficiency curves")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.2)
    label(axes[0], "A")
    label(axes[1], "B")
    fig.tight_layout()
    save(fig, "fig3_static")


def _matrix(cells, key):
    L = max(c["source"] for c in cells) + 1
    M = np.full((L, L), np.nan)
    for c in cells:
        M[c["source"], c["target"]] = c[key]
    return M


def fig4() -> None:
    x = load("04_crosslayer/module2_crosslayer_v2.json")
    steps = x["config"]["steps"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for model, (color, marker, ls) in MODEL_STYLE.items():
        if model not in x["config"]["models"]:
            continue
        sums = [x["summaries"][f"{model}/step{s}"] for s in steps]
        axes[0, 0].plot(range(len(steps)), [s["profile_offdiag_mean"] for s in sums],
                        marker=marker, ls=ls, color=color, label=f"{model} profile")
        axes[0, 0].plot(range(len(steps)), [s["direct_offdiag_mean"] for s in sums],
                        marker="x", ls=":", color=color, alpha=0.7, label=f"{model} direct-ridge")
        axes[0, 1].plot(range(len(steps)), [s["residual_r2_offdiag_mean"] for s in sums],
                        marker=marker, ls=ls, color=color, label=model)
        axes[0, 1].fill_between(range(len(steps)),
                                [s["residual_r2_offdiag_quantiles"]["25"] for s in sums],
                                [s["residual_r2_offdiag_quantiles"]["75"] for s in sums],
                                color=color, alpha=0.15)
    for ax in axes[0]:
        ax.set_xticks(range(len(steps)), [str(s) for s in steps])
        ax.set_xlabel("checkpoint")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("off-diagonal zero-shot cosine")
    axes[0, 0].set_title("Profile and direct-ridge references")
    axes[0, 1].axhline(0, color="k", lw=0.8)
    axes[0, 1].set_ylabel("held-out residual R² (mean; IQR)")
    axes[0, 1].set_title("Held-out residual prediction beyond direct-ridge")
    cells = x["checkpoints"]["pythia-160m/step143000"]["cells"]
    for ax, key, title in ((axes[1, 0], "residual_r2", "160M step 143000: residual R²"),
                           (axes[1, 1], "incremental_r2_vs_shuffle", "160M step 143000: R² gain over shuffle")):
        M = _matrix(cells, key)
        lim = float(np.nanmax(np.abs(M)))
        im = ax.imshow(M, origin="lower", cmap="PuOr", vmin=-lim, vmax=lim)
        ax.set_xlabel("target layer")
        ax.set_ylabel("source profile layer")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)
    for i, ax in enumerate(axes.ravel()):
        label(ax, chr(65 + i))
    fig.tight_layout()
    save(fig, "fig4_crosslayer")


def fig5() -> None:
    b1 = load("06_context_drift/module3_drift_1b.json")
    steps = [int(s) for s in b1["config"]["steps"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = sx(steps)
    hm = [b1["steps"][str(s)]["headline_final"]["mean"] for s in steps]
    lo = [b1["steps"][str(s)]["headline_final"]["ci_lo"] for s in steps]
    hi = [b1["steps"][str(s)]["headline_final"]["ci_hi"] for s in steps]
    axes[0].plot(x, hm, color=COLORS[0], marker="o", ms=3, label="headline")
    axes[0].fill_between(x, lo, hi, color=COLORS[0], alpha=0.15)
    for name, color, label_text in (("splithalf_floor", COLORS[1], "split-half floor"),
                                    ("control_words", COLORS[4], "control words")):
        axes[0].plot(x, [b1["steps"][str(s)]["comparisons"][name]["control_mean"] for s in steps],
                     ls="--", color=color, label=label_text)
    for s, passed in b1["pre_registered_success"].items():
        y = b1["steps"][s]["headline_final"]["mean"]
        axes[0].scatter([sx([int(s)])[0]], [y], s=85, facecolors="none" if not passed else COLORS[2],
                        edgecolors=COLORS[2] if passed else COLORS[1], linewidths=1.8,
                        label=f"formal {'pass' if passed else 'fail'} @{s}")
    axes[0].set_xlabel("log10(training step + 1)")
    axes[0].set_ylabel("drift-direction cosine")
    axes[0].set_title("1B full 18-point trajectory; formal tests only at 128/143000")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.2)
    for model, file, (color, marker, ls) in (("pythia-160m", "module3_drift.json", MODEL_STYLE["pythia-160m"]),
                                             ("pythia-410m", "module3_drift_410m.json", MODEL_STYLE["pythia-410m"]),
                                             ("pythia-1b", "module3_drift_1b.json", (COLORS[0], "o", "-"))):
        b = load(f"06_context_drift/{file}")
        ss = [int(s) for s in b["config"]["steps"]]
        axes[1].plot(sx(ss), [b["steps"][str(s)]["behavioral_final"]["mean"] for s in ss],
                     color=color, marker=marker, ls=ls, ms=3, label=model)
    axes[1].set_xlabel("log10(training step + 1)")
    axes[1].set_ylabel("unembedding-projected drift cosine")
    axes[1].set_title("Behavioral readout (descriptive; no controls)")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.2)
    label(axes[0], "A")
    label(axes[1], "B")
    fig.tight_layout()
    save(fig, "fig5_bridge")


def fig6() -> None:
    c = load("05_compositionality/module2_compositionality.json")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for model, (color, marker, ls) in MODEL_STYLE.items():
        if model not in c["models"]:
            continue
        rows = [c["models"][model]["trajectory"][str(s)] for s in STEPS]
        axes[0].plot(sx(STEPS), [r["composition"] for r in rows], color=color,
                     marker=marker, ls=ls, ms=3, label=model)
        axes[1].plot(sx(STEPS), [r["aggregate_additive_gain"] for r in rows], color=color,
                     marker=marker, ls=ls, ms=3, label=model)
        values = c["models"][model]["trajectory"]["143000"]["per_chain"]
        axes[2].hist(values["oracle_gain"], bins=35, histtype="step", density=True,
                     color=color, label=f"{model} oracle")
        axes[2].hist(values["composition"], bins=35, histtype="step", density=True,
                     color=color, ls=":", label=f"{model} raw")
    axes[0].set_ylabel("raw composition cosine")
    axes[0].set_title("Raw relational alignment")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("aggregate-max additive gain")
    axes[1].set_title("Additive advantage over single-level means")
    axes[2].axvline(0, color="k", lw=0.8)
    axes[2].set_xlabel("per-chain value at step 143000")
    axes[2].set_ylabel("density")
    axes[2].set_title("Raw and per-chain oracle distributions")
    for i, ax in enumerate(axes):
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
        if i < 2:
            ax.set_xlabel("log10(training step + 1)")
        label(ax, chr(65 + i))
    fig.tight_layout()
    save(fig, "fig6_compositionality")


def fig7() -> None:
    r = load("03_robustness_and_mechanism/module2_robustness.json")
    a = load("03_robustness_and_mechanism/induction_zero_ablation.json")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    models = r["config"]["models"]
    x = np.arange(len(models))
    axes[0].bar(x - 0.18, [r["q4_kernel_ridge"][m]["128"]["rbf_minus_linear"] for m in models],
                width=0.36, color=COLORS[0], label="step 128")
    axes[0].bar(x + 0.18, [r["q4_kernel_ridge"][m]["143000"]["rbf_minus_linear"] for m in models],
                width=0.36, color=COLORS[1], label="step 143000")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x, models)
    axes[0].set_ylabel("RBF - linear cosine")
    axes[0].set_title("Fixed median-heuristic RBF only")
    axes[0].legend(fontsize=7)
    steps = a["config"]["steps"]
    for i, condition in enumerate(a["config"]["conditions"]):
        vals = [a["checkpoints"][str(s)]["conditions"][condition]["vs_baseline"] for s in steps]
        means = [v["mean_diff"] for v in vals]
        lo = [v["ci_lo"] for v in vals]
        hi = [v["ci_hi"] for v in vals]
        axes[1].errorbar(np.arange(len(steps)) + (i - 1.5) * 0.04, means,
                         yerr=[np.array(means) - lo, np.array(hi) - means],
                         marker="o", ms=3, capsize=2, color=COLORS[i], label=condition)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(np.arange(len(steps)), [str(s) for s in steps])
    axes[1].set_ylabel("ablated - baseline cosine")
    axes[1].set_title("Top-10 induction zero ablation")
    axes[1].legend(fontsize=7)
    interactions = [("decline_8000_minus_128", "8000−128"),
                    ("late_143000_minus_64000", "143000−64000")]
    for i, condition in enumerate(a["config"]["conditions"]):
        means = [a["dynamic_interactions"][name][condition]["mean_diff"] for name, _ in interactions]
        lo = [a["dynamic_interactions"][name][condition]["ci_lo"] for name, _ in interactions]
        hi = [a["dynamic_interactions"][name][condition]["ci_hi"] for name, _ in interactions]
        positions = np.arange(len(interactions)) + (i - 1.5) * 0.10
        axes[2].errorbar(positions, means, yerr=[np.array(means) - lo, np.array(hi) - means],
                         marker="o", ms=4, capsize=3, ls="none", color=COLORS[i], label=condition)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xticks(np.arange(len(interactions)), [label_text for _, label_text in interactions])
    axes[2].set_ylabel("difference of ablation effects")
    axes[2].set_title("Pre-specified dynamic interactions")
    axes[2].legend(fontsize=6)
    for i, ax in enumerate(axes):
        ax.grid(alpha=0.2)
        label(ax, chr(65 + i))
    fig.tight_layout()
    save(fig, "fig7_robustness")


def captions() -> None:
    text = """# V2 figure captions

All panels use split-A centering unless explicitly described as raw or all-400 descriptive geometry. Bootstrap bands are 95% percentile intervals over held-out concepts or bridge words (10,000 resamples); they do not include training-seed uncertainty. Main-text figure numbers follow order of first citation; source filenames are retained for pipeline compatibility.

- **Figure 1 (`fig1_schematic`).** A-only protocol: the split-A mean is subtracted from A, B, and probes; B does not enter fitting or greedy selection. Static GPT-2 uses high-frequency-50 for the headline, while Pythia dynamics and bridge use mixed-136.
- **Figure 2 (`fig3_static`).** GPT-2 high-frequency-50 headline and A-only probe-efficiency curves. Random initialization is a degenerate-geometry counterexample, GloVe uses the same high-frequency set, PCA is a reference, and greedy order is selected on A only.
- **Figure 3 (`fig2_dynamics`).** Three-scale, 18-checkpoint determinacy with concept-bootstrap intervals, generalization ratio, and effective-rank sensitivity. Shading marks the collapse window (8–128) and induction window (512–2000); the dashed line marks the step-2000 elbow. In-sample reference and ratio are not upper bounds, and all-400 rank is descriptive geometry.
- **Figure 4 (`fig7_robustness`).** Fixed median-heuristic RBF comparison, all 20 zero-ablation conditions with concept-bootstrap 95% CIs, and both pre-specified dynamic interactions. RBF has no nested tuning; pointwise and interaction effects do not identify training-history causes.
- **Figure 5 (`fig4_crosslayer`).** Cross-layer profile transfer, direct-ridge references, and cross-fitted held-out residual R². Zero denotes no improvement over zero residual prediction. R² gain over shuffle is diagnostic only; zero of 810 off-diagonal cells has residual-R² 95% CI above zero.
- **Figure 6 (`fig6_compositionality`).** Raw composition, aggregate-max additive gain, and per-chain oracle diagnostics are distinct estimands. Raw trajectories are not strictly monotonic, aggregate gain declines in the final interval, and oracle is sensitivity analysis only; negative oracle fractions are 43.1% at 160M and 63.4% at 70M.
- **Figure 7 (`fig5_bridge`).** The full 1B trajectory is descriptive except at steps 128 and 143000, the only formal pass/fail points. The complete three-scale verdicts appear in main-text Table 6. Behavioral readout has no confirmatory controls.
"""
    (OUT / "figure_captions.md").write_text(text)


def main() -> None:
    inputs = ["01_static_determinacy/module1_metrics.json",
              "02_training_dynamics/module2_stats.json",
              "02_training_dynamics/module2_late_followup.json",
              "04_crosslayer/module2_crosslayer_v2.json",
              "05_compositionality/module2_compositionality.json",
              "06_context_drift/module3_drift.json",
              "06_context_drift/module3_drift_410m.json",
              "06_context_drift/module3_drift_1b.json",
              "03_robustness_and_mechanism/module2_robustness.json",
              "03_robustness_and_mechanism/induction_zero_ablation.json"]
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); captions()
    outputs = sorted(p for p in OUT.glob("*") if p.suffix in (".png", ".pdf", ".md"))
    save_json(RESULTS_V2 / "figure_manifest.json", {
        "config": {"n_figures": 7, "formats": ["PNG 300 dpi", "PDF vector"],
                   "output_root": "results_v2/figures",
                   "paper_figures_modified": paper_figures_synchronized(),
                   "display_number_map": PAPER_FIGURE_MAP},
        "outputs": [str(p.relative_to(RESULTS_V2)) for p in outputs]},
        input_paths=[RESULTS_V2 / p for p in inputs])
    print(f"saved seven figures and captions -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
