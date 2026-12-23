"""Paper figures (m5): publication-grade panels from grouped results JSON into paper/figures/.

Reads only frozen or validated follow-up artifacts; writes only files under paper/figures/. No recompute of metrics.
Conventions: symlog step axis (linthresh=1, as m2_report.py); colorblind-safe palette;
collapse window (8-128) and induction phase-change window (512-2000) shaded; elbow at 2000 marked.

Usage: env/bin/python -m src.fig_paper
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULT_GROUPS = {
    "module1_metrics.json": "01_static_determinacy",
    "module2_stats.json": "02_training_dynamics",
    "module2_410m.json": "02_training_dynamics",
    "module2_late_followup.json": "02_training_dynamics",
    "module2_robustness.json": "03_robustness_and_mechanism",
    "induction_ablation.json": "03_robustness_and_mechanism",
    "induction_ablation_topk.json": "03_robustness_and_mechanism",
    "module2_crosslayer.json": "04_crosslayer",
    "module2_crosslayer_direct.json": "04_crosslayer",
    "module3_drift.json": "06_context_drift",
    "module3_drift_410m.json": "06_context_drift",
    "module3_drift_1b.json": "06_context_drift",
}
FIGDIR = ROOT / "paper" / "figures"

STEPS18 = [0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, 143000]
STEPS5 = [0, 128, 512, 2000, 143000]
MODELS3 = ["pythia-70m", "pythia-160m", "pythia-410m"]
MODEL_LABEL = {"pythia-70m": "Pythia-70M", "pythia-160m": "Pythia-160M", "pythia-410m": "Pythia-410M", "pythia-1b": "Pythia-1B"}
MODEL_COLOR = {"pythia-70m": "#009E73", "pythia-160m": "#0072B2", "pythia-410m": "#D55E00", "pythia-1b": "#009E73"}
BRIDGE_MODELS = ["pythia-160m", "pythia-410m", "pythia-1b"]

COLLAPSE_WINDOW = (8, 128)
INDUCTION_WINDOW = (512, 2000)
ELBOW = 2000

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def load(name: str) -> dict:
    with open(RESULTS / RESULT_GROUPS[name] / name) as f:
        return json.load(f)


def step_axis(ax) -> None:
    ax.set_xscale("symlog", linthresh=1)
    ticks = [0, 8, 32, 128, 512, 2000, 8000, 32000, 143000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0", "8", "32", "128", "512", "2000", "8000", "32000", "143000"], rotation=45)
    ax.set_xlabel("training step")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)


def shade_windows(ax, label: bool = True) -> None:
    ax.axvspan(*COLLAPSE_WINDOW, color="0.75", alpha=0.35, zorder=0,
               label="representation collapse" if label else None)
    ax.axvspan(*INDUCTION_WINDOW, color="#E69F00", alpha=0.18, zorder=0,
               label="induction phase change" if label else None)
    ax.axvline(ELBOW, color="k", linestyle=":", linewidth=0.8, zorder=1,
               label="elbow @2000" if label else None)


def save(fig, name: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.pdf")
    fig.savefig(FIGDIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"[fig] {name}")


# ---------------------------------------------------------------- F1: schematic
def fig1_schematic() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)

    def box(x, y, w, h, text, fc="#F2F2F2", fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    facecolor=fc, edgecolor="0.25", linewidth=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, color="0.25", linewidth=1.0))

    box(0.15, 2.2, 1.9, 1.3, "concept $t$\n12 templates\n(Protocol B)", "#E8F0FE")
    box(0.15, 0.2, 1.9, 1.3, "probe set\n$n=136$\n(disjoint from concepts)", "#E8F0FE")
    box(2.9, 2.2, 1.7, 1.3, "$h_t$\nresidual-stream\nrepresentation")
    box(2.9, 0.2, 1.7, 1.3, "$h_{p_1}\\ldots h_{p_n}$")
    box(5.3, 1.15, 2.0, 1.4, "relational profile\n$\\varphi(t)=[\\cos(h_t,h_{p_i})]$\n(centered per layer $\\times$ ckpt)", "#FFF3E0")
    box(7.9, 1.15, 1.9, 1.4, "shared ridge $R$\nfit on split A only\n($\\alpha=1.0$)", "#E8F5E9")
    box(7.9, 2.75, 1.9, 0.95, "zero-shot $\\hat h_t=R\\varphi(t)$\non held-out split B", "#F3E5F5")

    arrow(2.05, 2.85, 2.9, 2.85)
    arrow(2.05, 0.85, 2.9, 0.85)
    arrow(4.6, 2.85, 5.6, 2.55)
    arrow(4.6, 0.85, 5.6, 1.55)
    arrow(7.3, 1.85, 7.9, 1.85)
    arrow(8.85, 2.55, 8.85, 2.75)
    ax.text(8.85, 0.62, "metric: $\\cos(\\hat h_t, h_t)$, mean over B\nvs. fit$_A$ ceiling and 9-control ladder",
            ha="center", va="center", fontsize=7.2, style="italic")
    arrow(8.85, 1.15, 8.85, 0.92)
    save(fig, "fig1_schematic")


# ---------------------------------------------------------------- F2: dynamics
def fig2_dynamics() -> None:
    stats = load("module2_stats.json")
    m410 = load("module2_410m.json")
    steps = [int(s) for s in stats["config"]["steps"]]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.45, 1.0]})

    for model in ["pythia-160m", "pythia-70m"]:
        boot = stats["models"][model]["bootstrap_final_layer"]
        mean = np.array([boot[str(s)]["mean"] for s in steps])
        lo = np.array([boot[str(s)]["ci_lo"] for s in steps])
        hi = np.array([boot[str(s)]["ci_hi"] for s in steps])
        axA.plot(steps, mean, color=MODEL_COLOR[model], label=MODEL_LABEL[model])
        axA.fill_between(steps, lo, hi, color=MODEL_COLOR[model], alpha=0.18, linewidth=0)
    boot = m410["pythia_410m"]["bootstrap_final_layer"]
    mean = np.array([boot[str(s)]["mean"] for s in steps])
    lo = np.array([boot[str(s)]["ci_lo"] for s in steps])
    hi = np.array([boot[str(s)]["ci_hi"] for s in steps])
    axA.plot(steps, mean, color=MODEL_COLOR["pythia-410m"], label=MODEL_LABEL["pythia-410m"])
    axA.fill_between(steps, lo, hi, color=MODEL_COLOR["pythia-410m"], alpha=0.18, linewidth=0)

    shade_windows(axA)
    step_axis(axA)
    axA.set_ylabel("zero-shot reconstruction cosine\n(final layer, centered)")
    axA.set_title("A  relational determinacy across training", loc="left")
    axA.set_ylim(0.45, 0.90)
    axA.legend(loc="lower left", frameon=False, ncol=1)

    for model in MODELS3:
        curve = m410["compare"][model]["induction_max_curve"]
        ys = [curve[str(s)] for s in steps]
        axB.plot(steps, ys, color=MODEL_COLOR[model], label=MODEL_LABEL[model])
    shade_windows(axB, label=False)
    axB.axvspan(*INDUCTION_WINDOW, color="#E69F00", alpha=0.18, zorder=0, label="induction phase change")
    step_axis(axB)
    axB.set_ylabel("induction score (max over heads)")
    axB.set_title("B  induction companion curve", loc="left")
    axB.set_ylim(-0.02, 1.05)
    axB.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    save(fig, "fig2_dynamics")


# ---------------------------------------------------------------- F3: static core
def fig3_static() -> None:
    m1 = load("module1_metrics.json")
    n_grid = m1["config"]["n_grid"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    strat_style = {
        "random": ("#0072B2", "-", "random"),
        "greedy": ("#009E73", "-", "greedy coverage"),
        "highfreq": ("#D55E00", "-", "high-frequency"),
        "nsm": ("#CC79A7", "-", "NSM primitives"),
        "pca": ("0.35", "--", "PCA ceiling"),
    }
    for strat, (color, ls, label) in strat_style.items():
        ns, ys = [], []
        for n in n_grid:
            key = f"{strat}@{n}"
            if key in m1["curves"]:
                ns.append(n)
                ys.append(m1["curves"][key]["cos"][-1])
        axA.plot(ns, ys, color=color, linestyle=ls, marker="o", markersize=3, label=label)
    axA.set_xscale("log")
    axA.set_xticks(n_grid)
    axA.set_xticklabels([str(n) for n in n_grid])
    axA.set_xlabel("number of probes $n$")
    axA.set_ylabel("zero-shot reconstruction cosine\n(final layer, centered, GPT-2)")
    axA.set_title("A  probe efficiency", loc="left")
    axA.grid(alpha=0.25, linewidth=0.5)
    axA.legend(frameon=False, loc="lower right")

    c = m1["controls"]["highfreq@50"]
    cr = m1["controls_raw"]["highfreq@50"]
    labels = ["trained\n(headline)", "shuffled\nprofiles", "random-init\nmodel", "i.i.d.\nGaussian", "GloVe"]
    centered = [c["zeroshot_B"][-1], c["shuffled"][-1], c["random_init"][-1],
                m1["controls"]["synthetic_iid@50"]["zeroshot_B"], np.nan]
    raw = [cr["zeroshot_B"][-1], cr["shuffled"][-1], cr["random_init"][-1], np.nan, np.nan]
    glove_vals = [m1["controls"][k]["zeroshot_B"] for k in ("glove_highfreq@50", "glove_random@50", "glove_nsm@50")]

    x = np.arange(len(labels))
    w = 0.38
    axB.bar(x - w / 2, raw, width=w, color="0.75", hatch="//", edgecolor="0.45", label="uncentered (vacuous)")
    axB.bar(x + w / 2, np.nan_to_num(centered, nan=0.0), width=w, color="#0072B2", label="centered (ours)")
    gv = np.array(glove_vals)
    axB.bar(x[4] + w / 2, gv.max(), width=w, color="#0072B2")
    axB.errorbar([x[4] + w / 2], [gv.mean()], yerr=[[gv.mean() - gv.min()], [gv.max() - gv.mean()]],
                 fmt="none", ecolor="0.2", elinewidth=1.0, capsize=3)
    axB.set_xticks(x)
    axB.set_xticklabels(labels)
    axB.set_ylabel("zero-shot cosine @ $n$=50")
    axB.set_title("B  control ladder and the centering lesson", loc="left")
    axB.set_ylim(0, 1.1)
    axB.grid(axis="y", alpha=0.25, linewidth=0.5)
    axB.legend(frameon=False, loc="upper left")
    for xi, v in zip(x + w / 2, centered):
        if not np.isnan(v):
            axB.text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=6.4)

    fig.tight_layout()
    save(fig, "fig3_static")


# ---------------------------------------------------------------- F4: cross-layer
def fig4_crosslayer() -> None:
    xl = load("module2_crosslayer.json")
    xld = load("module2_crosslayer_direct.json")

    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25])
    axA, axB, axC = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    for ax, model, title in ((axA, "pythia-160m", "A  Pythia-160M @143k"), (axB, "pythia-70m", "B  Pythia-70M @143k")):
        mat = np.array(xl["models"][model]["143000"]["zeroshot"])
        im = ax.imshow(mat, vmin=0.0, vmax=0.9, cmap="viridis")
        n = mat.shape[0]
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([f"L{i}" for i in range(n)], fontsize=5.4, rotation=90)
        ax.set_yticklabels([f"L{i}" for i in range(n)], fontsize=5.4)
        ax.set_xlabel("target layer")
        ax.set_title(title, loc="left")
        for i in range(n):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=0.7))
    axA.set_ylabel("source layer")
    fig.colorbar(im, ax=[axA, axB], shrink=0.85, label="zero-shot cosine")

    for model in ["pythia-160m", "pythia-70m"]:
        ratio = []
        ceiling = []
        for s in STEPS5:
            su = xl["summaries"][model][str(s)]
            ratio.append(su["offdiag_mean"] / su["diag_mean"])
            ceiling.append(su["offdiag_mean"] / xld["summaries"][model][str(s)]["offdiag_mean"])
        axC.plot(STEPS5, ratio, "o-", color=MODEL_COLOR[model], markersize=3.5,
                 label=f"{MODEL_LABEL[model]}: off-diag / diag")
        axC.plot(STEPS5, ceiling, "s--", color=MODEL_COLOR[model], markersize=3.5, alpha=0.75,
                 label=f"{MODEL_LABEL[model]}: profile / direct ceiling")
    axC.set_xscale("symlog", linthresh=1)
    axC.set_xticks(STEPS5)
    axC.set_xticklabels([str(s) for s in STEPS5], rotation=45)
    axC.set_xlabel("training step")
    axC.set_ylabel("ratio")
    axC.set_ylim(0.5, 1.0)
    axC.grid(alpha=0.25, linewidth=0.5)
    axC.set_title("C  transfer ratios", loc="left")
    axC.legend(frameon=False, fontsize=6.0, loc="lower left")

    fig.tight_layout()
    save(fig, "fig4_crosslayer")


# ---------------------------------------------------------------- F5: bridge
def fig5_bridge() -> None:
    artifacts = {
        "pythia-160m": load("module3_drift.json"),
        "pythia-410m": load("module3_drift_410m.json"),
        "pythia-1b": load("module3_drift_1b.json"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    panels = {
        "pythia-160m": (axes[0, 0], "A"),
        "pythia-410m": (axes[0, 1], "B"),
        "pythia-1b": (axes[1, 0], "C"),
    }

    for model in BRIDGE_MODELS:
        ax, panel = panels[model]
        m3 = artifacts[model]
        steps = sorted(int(s) for s in m3["steps"])
        head_mean = [m3["steps"][str(s)]["headline_final"]["mean"] for s in steps]
        head_lo = [m3["steps"][str(s)]["headline_final"]["ci"][0] for s in steps]
        head_hi = [m3["steps"][str(s)]["headline_final"]["ci"][1] for s in steps]
        floor = [m3["steps"][str(s)]["comparisons"]["splithalf_floor"]["control_mean"] for s in steps]
        ctrl = [m3["steps"][str(s)]["comparisons"]["control_words"]["control_mean"] for s in steps]
        color = MODEL_COLOR[model]
        ax.plot(steps, head_mean, "o-", color=color, markersize=3.5,
                label="headline cos($\\Delta h_{obs}, \\Delta h_{pred}$)")
        ax.fill_between(steps, head_lo, head_hi, color=color, alpha=0.2, linewidth=0)
        ax.plot(steps, floor, "v--", color="0.35", markersize=3, label="split-half floor")
        ax.plot(steps, ctrl, "s--", color="#CC79A7", markersize=3, label="control words")
        ax.axhline(0, color="0.5", linewidth=0.6)
        for s in (128, 143000):
            ok = m3["pre_registered_success"][str(s)]
            ax.annotate("pass" if ok else "fail",
                        (s, m3["steps"][str(s)]["headline_final"]["mean"]),
                        textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=6.5, color="#009E73" if ok else "#D55E00", fontweight="bold")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(STEPS5)
        ax.set_xticklabels(["0", "128", "512", "2000", "143k"], rotation=45)
        ax.set_xlabel("training step")
        ax.set_ylim(-0.05, 0.85)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.set_title(f"{panel}  {MODEL_LABEL[model]} ({len(steps)} checkpoints)", loc="left")
    axes[0, 0].set_ylabel("cosine (final layer)")
    axes[1, 0].set_ylabel("cosine (final layer)")
    axes[0, 0].legend(frameon=False, fontsize=6.0, loc="lower left")

    ax = axes[1, 1]
    for model in BRIDGE_MODELS:
        m3 = artifacts[model]
        steps = sorted(int(s) for s in m3["steps"])
        beh = [m3["steps"][str(s)]["behavioral_final"]["mean"] for s in steps]
        ax.plot(steps, beh, "o-", color=MODEL_COLOR[model], markersize=3.5,
                label=MODEL_LABEL[model])
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(STEPS5)
    ax.set_xticklabels(["0", "128", "512", "2000", "143k"], rotation=45)
    ax.set_xlabel("training step")
    ax.set_ylabel("behavioral readout\n(logit-space drift cosine)")
    ax.set_ylim(0.2, 1.0)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.set_title("D  behavioral readout (descriptive)", loc="left")
    ax.legend(frameon=False, fontsize=6.2, loc="lower left")

    fig.text(0.01, 0.005,
             "Pass/fail marks apply the frozen five-control criterion separately at steps 128 and 143000.",
             fontsize=7, alpha=0.75)
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    save(fig, "fig5_bridge")


# ---------------------------------------------------------------- F6: compositionality
def fig6_compositionality() -> None:
    followup = load("module2_late_followup.json")
    steps = [int(s) for s in followup["config"]["steps"]]
    models = ["pythia-160m", "pythia-70m"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for model in models:
        trajectory = followup["compositionality"]["models"][model]["trajectory"]
        rows = [trajectory[str(s)] for s in steps]
        color = MODEL_COLOR[model]
        comp = [row["composition"] for row in rows]
        b1 = [row["baseline_d1"] for row in rows]
        b2 = [row["baseline_d2"] for row in rows]
        gains = [row["additive_gain"] for row in rows]
        axA.plot(steps, comp, "o-", color=color, markersize=2.8,
                 label=f"{MODEL_LABEL[model]}: raw composition")
        axA.plot(steps, b1, "--", color=color, alpha=0.65, linewidth=1.0,
                 label=f"{MODEL_LABEL[model]}: baseline $d_1$")
        axA.plot(steps, b2, ":", color=color, alpha=0.65, linewidth=1.0,
                 label=f"{MODEL_LABEL[model]}: baseline $d_2$")
        axB.plot(steps, gains, "o-", color=color, markersize=2.8,
                 label=MODEL_LABEL[model])
    for ax in (axA, axB):
        shade_windows(ax, label=False)
        step_axis(ax)
    axA.set_ylabel("cosine (final layer)")
    axA.set_title("A  raw composition and partial baselines", loc="left")
    axA.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=1)
    axB.axhline(0, color="0.4", linewidth=0.7)
    axB.set_ylabel("additive gain")
    axB.set_title("B  gain over the strongest single-level baseline", loc="left")
    axB.legend(frameon=False, fontsize=6.2, loc="upper right")
    fig.text(0.01, 0.005,
             "Gain = raw composition − max(baseline $d_1$, baseline $d_2$); raw alignment and additive gain answer different questions.",
             fontsize=7, alpha=0.75)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save(fig, "fig6_compositionality")


# ---------------------------------------------------------------- F7: robustness
def fig7_robustness() -> None:
    rb = load("module2_robustness.json")
    tk = load("induction_ablation_topk.json")
    stats = load("module2_stats.json")
    steps = [int(s) for s in stats["config"]["steps"]]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # Q2 per-category
    ax = axes[0][0]
    cats = rb["q2_categories"]["categories"]
    mpc = rb["q2_categories"]["mean_per_category"]
    for j, s in enumerate(("128", "143000")):
        for model in MODELS3:
            vals = [mpc[model][s][c] for c in cats]
            x = np.full(len(cats), j) + (MODELS3.index(model) - 1) * 0.22
            ax.scatter(x, vals, s=9, color=MODEL_COLOR[model], alpha=0.8,
                       label=MODEL_LABEL[model] if j == 0 else None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["step 128 (peak)", "step 143k (late)"])
    ax.set_ylabel("per-category mean cosine")
    ax.set_title("A  Q2: no category carries or collapses", loc="left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=6.2)

    # Q3 participation ratio
    ax = axes[0][1]
    for model in MODELS3:
        pr = rb["q3_effective_rank"][model]["per_layer_pr"]
        ys = [pr[str(s)][-1] for s in steps]
        ax.plot(steps, ys, color=MODEL_COLOR[model], label=MODEL_LABEL[model])
    ax.set_yscale("log")
    shade_windows(ax, label=False)
    step_axis(ax)
    ax.set_ylabel("participation ratio (final layer)")
    ax.set_title("B  Q3: late effective-rank reduction", loc="left")
    ax.legend(frameon=False, fontsize=6.2)

    # Q4 kernel ridge
    ax = axes[1][0]
    q4 = rb["q4_kernel_ridge"]
    labels = ["128", "143k"]
    w = 0.18
    x = np.arange(2)
    for i, model in enumerate(MODELS3):
        lin = [q4[model]["128"]["linear"], q4[model]["143000"]["linear"]]
        rbf = [q4[model]["128"]["rbf_kernel"], q4[model]["143000"]["rbf_kernel"]]
        ax.bar(x + (i - 1) * 2 * w - w / 2, lin, width=w, color=MODEL_COLOR[model], label=f"{MODEL_LABEL[model]} linear")
        ax.bar(x + (i - 1) * 2 * w + w / 2, rbf, width=w, color=MODEL_COLOR[model], alpha=0.45,
               hatch="//", edgecolor="0.4", label=f"{MODEL_LABEL[model]} RBF")
    ax.set_xticks(x)
    ax.set_xticklabels([f"step {s}" for s in labels])
    ax.set_ylabel("zero-shot cosine")
    ax.set_ylim(0.4, 0.9)
    ax.set_title("C  Q4: RBF kernel never beats linear", loc="left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=5.6, ncol=2)

    # Q5 top-k ablation
    ax = axes[1][1]
    ks = [1, 5, 10, 30]
    ind, ind_lo, ind_hi, rndm = [], [], [], []
    for k in ks:
        st = tk["frozen_k10"]["ind_zero"] if k == 10 else tk[str(k)]["stats"]["ind_zero"]
        vb = st["vs_baseline"]
        ind.append(vb["mean_diff"])
        ind_lo.append(vb["ci_lo"])
        ind_hi.append(vb["ci_hi"])
        if k == 10:
            rv = tk["frozen_k10"]["ind_zero_vs_rnd_zero"]
            rndm.append(np.nan)  # k=10 random control plotted from frozen ablation stats below
        else:
            rvb = tk[str(k)]["stats"]["rnd_zero"]["vs_baseline"]
            rndm.append(rvb["mean_diff"])
    # k=10 random-control diff from the frozen top-10 ablation report
    ab10 = load("induction_ablation.json")
    try:
        rnd_k10 = ab10["2000"]["stats"]["rnd_zero"]["vs_baseline"]["mean_diff"]
    except Exception:
        rnd_k10 = np.nan
    rndm[2] = rnd_k10
    ind = np.array(ind)
    ind_lo = np.array(ind_lo)
    ind_hi = np.array(ind_hi)
    ax.errorbar(ks, ind, yerr=[ind - ind_lo, ind_hi - ind], fmt="o-", color="#0072B2",
                capsize=3, markersize=4, label="induction heads (zero abl.)")
    ax.plot(ks, rndm, "s--", color="0.4", markersize=4, label="layer-matched random heads")
    ax.axhline(0, color="0.5", linewidth=0.6)
    ax.axhline(-0.175, color="#D55E00", linestyle=":", linewidth=1.0,
               label="dynamics to explain (valley drop)")
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("k ablated heads @ step 2000")
    ax.set_ylabel("$\\Delta$ determinacy vs baseline")
    ax.set_title("D  Q5: distributed but an order too small", loc="left")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=6.2)

    fig.tight_layout()
    save(fig, "fig7_robustness")


def main() -> None:
    fig1_schematic()
    fig2_dynamics()
    fig3_static()
    fig4_crosslayer()
    fig5_bridge()
    fig6_compositionality()
    fig7_robustness()
    print("all figures ->", FIGDIR)


if __name__ == "__main__":
    main()
