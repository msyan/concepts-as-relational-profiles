"""Generate the paper appendix from versioned v2 JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.v2_common import RESULTS_V2, ROOT

OUT = ROOT / "paper" / "appendix.md"


def load(relative: str) -> dict:
    return json.loads((RESULTS_V2 / relative).read_text())


def f(value: float, n: int = 4) -> str:
    return f"{value:.{n}f}"


def interval(row: dict, digits: int = 4) -> str:
    return f"[{f(row['ci_lo'], digits)}, {f(row['ci_hi'], digits)}]"


def contrast(row: dict, digits: int = 4) -> str:
    return f"{row['mean_diff']:+.5f} {interval(row, digits)}; p={row['p_two_sided']:.4g}"


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def build() -> str:
    static = load("01_static_determinacy/module1_metrics.json")
    metrics = load("02_training_dynamics/module2_metrics.json")
    stats = load("02_training_dynamics/module2_stats.json")
    late = load("02_training_dynamics/module2_late_followup.json")
    robust = load("03_robustness_and_mechanism/module2_robustness.json")
    battery = load("03_robustness_and_mechanism/module2_battery.json")
    anisotropy = load("03_robustness_and_mechanism/module2_anisotropy.json")
    ablation = load("03_robustness_and_mechanism/induction_zero_ablation.json")
    legacy = load("03_robustness_and_mechanism/legacy_ablated_metrics.json")
    cross = load("04_crosslayer/module2_crosslayer_v2.json")
    composition = load("05_compositionality/module2_compositionality.json")
    manifest = load("manifest.json")
    bridges = {
        "160M": load("06_context_drift/module3_drift.json"),
        "410M": load("06_context_drift/module3_drift_410m.json"),
        "1B": load("06_context_drift/module3_drift_1b.json"),
    }
    out: list[str] = []
    add = out.append
    add("""# Appendix: Concepts as Relational Profiles

This appendix supplements `paper/main.md` and uses the split-A-only v2 protocol throughout. All numerical tables are generated directly from versioned JSON artifacts by `env/bin/python -m src.v2_appendix`; no values are copied from the v1 manuscript. Intervals are 95% bootstrap intervals over the resampling unit identified in the main text and do not include training-seed uncertainty.

## A. Protocol, vocabularies, and notation

The per-layer, per-checkpoint center is $\\mu_A=|A|^{-1}\\sum_{t\\in A}h_t$. It is subtracted from A, B, and probes before profiles and reconstruction targets are computed. B does not enter centering, ridge fitting, or greedy selection. The legacy `all_concepts` route remains available only for v1 reproduction and transductive sensitivity analysis.

The concept set contains 400 English single-token concepts in 17 categories. Splits are 315/85 for GPT-2 and 309/91 for Pythia. The static headline uses high-frequency-50; Pythia dynamics and bridge experiments use mixed-136. The battery contains four word-selection strategies—high-frequency, random, NSM, and greedy—plus a PCA reference. GPT-2 greedy selection uses final-layer A profiles. Pythia greedy selection uses step-143000 A profiles and is frozen for the remaining checkpoints, so it is final-A-referenced and post-hoc.

""")
    add(table(["Term", "Definition"], [
        ["Relational profile $\\phi(t)$", "Cosines between a centered concept representation and the frozen probe representations"],
        ["Zero-shot reconstruction cosine", "Mean cosine between the shared readout prediction and true centered representation on B"],
        ["In-sample reference", "The same readout evaluated on A; not a theoretical upper bound"],
        ["Generalization ratio", "Zero-shot B cosine divided by in-sample A reference"],
        ["Direct-ridge reference", "Ridge map from source representations to target representations; not an arbitrary-readout upper bound"],
        ["Residual R²", "Held-out pooled residual prediction score; zero residual prediction has R²=0"],
        ["Raw composition", "Mean $\\cos(d_1+d_2,d_{12})$ over evaluation chains"],
        ["Aggregate additive gain", "Mean composition minus the stronger single-level baseline mean"],
        ["Per-chain oracle gain", "Composition minus the best single-level baseline separately within each chain; sensitivity only"],
        ["Formal bridge verdict", "Five-control decision at steps 128 and 143000 only"],
        ["Participation ratio", "$(\\sum\\lambda)^2/\\sum\\lambda^2$ for the concept-cloud covariance spectrum"],
        ["Immediate ablation effect", "Ablated minus baseline determinacy at the same checkpoint; not a training-history effect"],
    ]))
    add("""
## B. Static and developmental results

### B.1 Static controls

""")
    c = static["controls"]["highfreq@50"]
    add(table(["Condition", "Final-layer value"], [
        ["Zero-shot B", f(c["zeroshot_B"][-1])],
        ["In-sample A reference", f(c["fit_A"][-1])],
        ["Shuffled", f(c["shuffled"][-1])],
        ["Random initialization", f(c["random_init"][-1])],
        ["Gaussian", f(static["controls"]["synthetic_iid@50"]["zeroshot_B"])],
        ["GloVe high-frequency-50", f(static["controls"]["glove_highfreq@50"]["zeroshot_B"])],
        ["GloVe random-50", f(static["controls"]["glove_random@50"]["zeroshot_B"])],
        ["GloVe NSM-50", f(static["controls"]["glove_nsm@50"]["zeroshot_B"])],
        ["Uncentered zero-shot B", f(static["controls_raw"]["highfreq@50"]["zeroshot_B"][-1])],
        ["Uncentered shuffled", f(static["controls_raw"]["highfreq@50"]["shuffled"][-1])],
        ["Uncentered random initialization", f(static["controls_raw"]["highfreq@50"]["random_init"][-1])],
    ]))
    add("\nSource: `results_v2/01_static_determinacy/module1_metrics.json`.\n")
    add("\n### B.2 Complete 18-checkpoint trajectories\n")
    for model in metrics["config"]["models"]:
        add(f"\n**{model}.**\n\n")
        rows = []
        for step in metrics["config"]["steps"]:
            y = metrics["models"][model]["yoneda"][str(step)]
            b = stats["models"][model]["bootstrap_final_layer"][str(step)]
            rows.append([step, f(y["final_layer"]), interval(b), f(y["fit_A_per_layer"][-1]),
                         f(stats["models"][model]["ratio_final_layer"][str(step)]), f(y["shuffled_per_layer"][-1])])
        add(table(["Step", "Zero-shot", "95% CI", "In-sample ref.", "Ratio", "Shuffled"], rows))
    add("\n### B.3 Pre-specified developmental contrasts\n")
    rows = []
    for model in stats["models"]:
        for name, row in stats["models"][model]["contrasts"].items():
            rows.append([model, name, contrast(row)])
    add(table(["Model", "Contrast", "Difference [95% CI]; two-sided p"], rows))
    add("\n### B.4 Final-interval contrasts\n")
    rows = []
    for model in late["models"]:
        for name, row in late["models"][model]["contrast_143000_minus_64000"].items():
            if isinstance(row, dict):
                rows.append([model, name, contrast(row)])
            else:
                rows.append([model, name, f"{row:+.5f}"])
    add(table(["Model", "Quantity", "143000−64000"], rows))
    add("\n### B.5 Low-probe-cost battery at step 143000\n")
    rows = []
    for model in ("pythia-70m", "pythia-160m"):
        layer = battery["models"][model]["143000"]["n_layers"] - 1
        for strategy in ("random", "highfreq", "nsm", "greedy", "pca"):
            value = battery["models"][model]["143000"]["cells"][f"{strategy}@5"]["zeroshot_B_per_layer"][layer]
            rows.append([model, strategy, f(value)])
    add(table(["Model", "Readout at n=5", "Final-layer zero-shot cosine"], rows))
    add("\n### B.6 Effective-rank sensitivity\n")
    rows = []
    for model in robust["q3_effective_rank_all400"]:
        all400 = robust["q3_effective_rank_all400"][model]["per_layer_pr"]
        split_a = robust["q3_effective_rank_split_A"][model]
        for step in ("0", "64000", "143000"):
            rows.append([model, step, f(all400[step][-1]), f(split_a[step][-1])])
    add(table(["Model", "Step", "All-400 descriptive", "Split-A sensitivity"], rows))
    add("\n### B.7 Category summaries\n")
    rows = []
    for model, series in robust["q2_categories"]["mean_per_category"].items():
        for step in ("128", "143000"):
            values = series[step]
            lo = min(values, key=values.get)
            hi = max(values, key=values.get)
            rows.append([model, step, f"{lo}={values[lo]:.4f}", f"{hi}={values[hi]:.4f}", f(values[hi] - values[lo])])
    add(table(["Model", "Step", "Minimum category", "Maximum category", "Spread"], rows))
    add("\nEach category has five or six B concepts. The 160M step-143000 category values are:\n\n")
    values = robust["q2_categories"]["mean_per_category"]["pythia-160m"]["143000"]
    add(table(["Category", "n B", "Mean zero-shot cosine"], [
        [name, robust["q2_categories"]["categories"][name]["n_B"], f(value)]
        for name, value in values.items()]))
    add("\n### B.8 Anisotropy and RBF sensitivity\n")
    rows = []
    for model, series in anisotropy["models"].items():
        rows.append([model, f(series["spearman"]["cloud"]["rho"]), f(series["spearman"]["cloud"]["p"]),
                     f(series["spearman"]["disp"]["rho"]), f(series["spearman"]["disp"]["p"]),
                     f(series["series"]["128"]["cloud_per_layer"][-1]), f(series["series"]["143000"]["cloud_per_layer"][-1])])
    add(table(["Model", "Cloud ρ", "p", "Dispersion ρ", "p", "Cloud @128", "Cloud @143000"], rows))
    rows = []
    for model, series in robust["q4_kernel_ridge"].items():
        for step, row in series.items():
            rows.append([model, step, f(row["linear"]), f(row["rbf_kernel"]), f(row["gamma"], 6), f(row["rbf_minus_linear"])])
    add("\n")
    add(table(["Model", "Step", "Linear", "RBF", "Median-heuristic γ", "RBF−linear"], rows))
    add("""
## C. Induction zero-ablation

The intervention is zero ablation at `blocks.l.attn.hook_z` for the checkpoint-specific top-10 induction heads and three layer-matched random sets. Four cached conditions were reused from v1 and 16 were newly extracted. The primary scope is immediate measured-head contribution at the measured checkpoints.

### C.1 All 20 pointwise conditions

""")
    rows = []
    for step in ablation["config"]["steps"]:
        for condition in ablation["config"]["conditions"]:
            row = ablation["checkpoints"][str(step)]["conditions"][condition]
            rows.append([step, condition, f(row["mean"]), contrast(row["vs_baseline"], 5)])
    add(table(["Step", "Condition", "Ablated mean", "Δ baseline [95% CI]; p"], rows))
    add("\n### C.2 Both pre-specified interactions and all random sets\n")
    rows = []
    for name in ("decline_8000_minus_128", "late_143000_minus_64000"):
        for condition in ablation["config"]["conditions"]:
            row = ablation["dynamic_interactions"][name][condition]
            rows.append([name, condition, contrast(row, 5)])
        variation = ablation["dynamic_interactions"][name]["random_between_set_variation"]
        rows.append([name, "Random-set range / SD", f"{variation['range']:.5f} / {variation['sample_sd']:.5f}"])
    add(table(["Interaction", "Condition", "Effect difference [95% CI]; p"], rows))
    add("\n### C.3 Induction-versus-random paired contrasts\n")
    rows = []
    for step in ablation["config"]["steps"]:
        for seed in (42, 43, 44):
            row = ablation["checkpoints"][str(step)]["conditions"][f"ind_vs_rnd{seed}"]
            rows.append([step, f"ind_zero−rnd{seed}_zero", contrast(row, 5)])
    add(table(["Step", "Contrast", "Difference [95% CI]; p"], rows))
    add("\n### C.4 Head identities and induction scores\n")
    rows = []
    for step in ablation["config"]["steps"]:
        for condition in ablation["config"]["conditions"]:
            head_data = ablation["checkpoints"][str(step)]["heads"][condition]
            entries = [f"L{layer}H{head} ({head_data['induction_scores'][f'L{layer}H{head}']:.4f})"
                       for layer, head in head_data["heads"]]
            rows.append([step, condition, "; ".join(entries)])
    add(table(["Step", "Condition", "Head (induction score)"], rows))
    add("\n### C.5 Legacy auxiliary conditions\n")
    add("\nThese cached mean- and zero-ablation conditions use A-only scoring but are not primary dynamic evidence. `k1`, `k5`, and `k30` are available only at step 2000.\n\n")
    rows = []
    for name, row in sorted(legacy["conditions"].items()):
        rows.append([name.removeprefix("abl_pythia-160m_step").removesuffix(".npz"), f(row["final_layer"]), f(row["shuffled_final"])])
    add(table(["Legacy condition (step_condition)", "Final-layer cosine", "Shuffled"], rows))
    add("""
## D. Cross-layer transfer and residual analysis

Direct predictions are cross-fitted within A with five shuffled folds (`random_state=42`). A full-A direct map generates B residuals. The primary score is held-out pooled residual R²; zero prediction has R²=0. Each matrix uses 20 profile permutations, 20 direct permutations, and 10 residual-profile permutations. Cellwise intervals do not include training-seed uncertainty. Complete cell records are in `results_v2/04_crosslayer/module2_crosslayer_v2.json` and the checkpoint-specific JSON files.

""")
    rows = []
    for key, summary in cross["summaries"].items():
        cells = cross["checkpoints"][key]["cells"]
        size = int(np.sqrt(len(cells)))
        matrix = np.array([cell["profile_cos"] for cell in cells]).reshape(size, size)
        direction = matrix[np.triu_indices(size, 1)].mean() - matrix[np.tril_indices(size, -1)].mean()
        rows.append([key, f(summary["profile_offdiag_mean"]), f(summary["profile_offdiag_mean"] / summary["profile_diag_mean"]),
                     f(summary["direct_offdiag_mean"]), f(summary["profile_over_direct_offdiag"]), f(direction),
                     f(summary["residual_r2_offdiag_mean"]), f(summary["residual_cos_offdiag_mean"]),
                     f(summary["incremental_r2_offdiag_mean"]), f(summary["residual_r2_ci_above_zero_fraction"], 3)])
    add(table(["Matrix", "Profile", "Off/diag", "Direct", "Profile/direct", "E→L−L→E", "Residual R²", "Residual cos", "R² vs shuffle", "CI>0"], rows))
    add("\nThere are 810 off-diagonal cells in total; none has residual-R² 95% CI above zero. Positive improvement over shuffle is a secondary diagnostic and does not imply positive R² relative to zero residual prediction.\n")
    add("\n## E. Compositionality\n\n### E.1 Complete trajectories\n")
    for model in composition["models"]:
        add(f"\n**{model}.**\n\n")
        rows = []
        for step in composition["config"]["steps"]:
            row = composition["models"][model]["trajectory"][str(step)]
            rows.append([step, f(row["composition"]), f(row["baseline_d1"]), f(row["baseline_d2"]),
                         f(row["aggregate_additive_gain"]), f(row["oracle_gain_mean"]),
                         f(row["oracle_gain_negative_fraction"], 3)])
        add(table(["Step", "Raw", "Baseline d1", "Baseline d2", "Aggregate", "Oracle mean", "Oracle neg."], rows))
    add("\n### E.2 Final-interval contrasts\n")
    rows = []
    for model in composition["models"]:
        for name, row in composition["models"][model]["contrast_143000_minus_64000"].items():
            rows.append([model, name, contrast(row)])
    add(table(["Model", "Quantity", "143000−64000 [95% CI]; p"], rows))
    add("\n### E.3 Raw and oracle quantiles at step 143000\n")
    rows = []
    for model in composition["models"]:
        row = composition["models"][model]["trajectory"]["143000"]
        for quantity in ("composition_quantiles", "oracle_gain_quantiles"):
            for q in ("5", "25", "50", "75", "95"):
                rows.append([model, quantity, q, f(row[quantity][q])])
        rows.append([model, "oracle negative fraction", "—", f(row["oracle_gain_negative_fraction"], 4)])
        rows.append([model, "raw fraction >0.3", "—", f(row["composition_positive_03_fraction"], 4)])
    add(table(["Model", "Distribution", "Percentile / statistic", "Value"], rows))
    add("""
## F. Contextual drift bridge

Formal pass/fail is defined only at steps 128 and 143000. All other rows below are descriptive, even when a machine-readable diagnostic pass field exists. Control-word comparison is unpaired; the other formal comparisons follow the paired bridge-word protocol.

### F.1 All bridge checkpoints and five controls

""")
    for model, bridge in bridges.items():
        add(f"\n**{model}.**\n\n")
        rows = []
        for step in bridge["config"]["steps"]:
            row = bridge["steps"][str(step)]
            c = row["comparisons"]
            rows.append([step, f(row["headline_final"]["mean"]), f(c["splithalf_floor"]["control_mean"]),
                         f(c["random_direction"]["control_mean"]), f(c["control_words"]["control_mean"]),
                         f(c["mismatched_dphi"]["control_mean"]), f(c["shuffled_coords"]["control_mean"]),
                         "formal" if str(step) in ("128", "143000") else "descriptive"])
        add(table(["Step", "Headline", "Split-half", "Random dir.", "Control words", "Mismatched", "Shuffled", "Status"], rows))
    add("\n### F.2 Behavioral readout and magnitude ratios\n")
    rows = []
    for model, bridge in bridges.items():
        for step in bridge["config"]["steps"]:
            row = bridge["steps"][str(step)]
            rows.append([model, step, f(row["behavioral_final"]["mean"]), f(row["magnitude_ratio_final_median"]),
                         f(row["drift_norm_obs_median"]), f(row["drift_norm_pred_median"])])
    add(table(["Model", "Step", "Unembedding cosine", "Norm ratio median", "Observed norm", "Predicted norm"], rows))
    add("\nThe unembedding readout is descriptive and has no confirmatory controls. Magnitude ratios are medians of observed divided by predicted drift norms.\n")
    add("\n### F.3 Per-word heterogeneity at step 143000\n")
    rows = []
    for model, bridge in bridges.items():
        values = np.array(list(bridge["steps"]["143000"]["headline_final"]["per_word"].values()))
        rows.append([model, len(values), f(values.min()), f(np.median(values)), f(values.max()),
                     f(np.quantile(values, 0.25)), f(np.quantile(values, 0.75))])
    add(table(["Model", "n words", "Min", "Median", "Max", "Q25", "Q75"], rows))
    add("\n### F.4 Unembedding validation\n")
    wu = load("wu_validation.json")
    rows = []
    for step, row in wu["steps"].items():
        rows.append([step, " × ".join(map(str, row["shape"])), f"{row['max_abs_diff']:.3g}", row["passed"]])
    add(table(["410M step", "W_U shape", "Maximum absolute difference", "Passed"], rows))
    add("""
## G. Evidence map and reproduction

The canonical data sources are:

- Static: `results_v2/01_static_determinacy/module1_metrics.json`.
- Dynamics: `results_v2/02_training_dynamics/module2_{metrics,stats,late_followup}.json`.
- Robustness and ablation: `results_v2/03_robustness_and_mechanism/`.
- Cross-layer: `results_v2/04_crosslayer/module2_crosslayer_v2.json` and `checkpoints/`.
- Composition: `results_v2/05_compositionality/module2_compositionality.json`.
- Bridge: `results_v2/06_context_drift/`.
- Figures: `src/v2_figures.py` and `results_v2/figures/`.
- Validation: `results_v2/validation.json`, `hash_verification.json`, and `manifest.json`.

The main-text figure numbering follows order of first citation. Source filenames are retained for pipeline compatibility: Figure 1=`fig1_schematic`, Figure 2=`fig3_static`, Figure 3=`fig2_dynamics`, Figure 4=`fig7_robustness`, Figure 5=`fig4_crosslayer`, Figure 6=`fig6_compositionality`, and Figure 7=`fig5_bridge`.

Run from the repository root:

```bash
env/bin/python -m src.tests
env/bin/python -m src.v2_figures
env/bin/python -m src.v2_appendix
env/bin/python -m src.v2_pipeline verify-hashes --allow-paper-promotion
env/bin/python -m src.v2_paper_audit
env/bin/python -m src.v2_report
env/bin/python -m src.v2_manifest
```

The strict `verify-hashes` behavior remains available for experiment-stage checks. The explicit `--allow-paper-promotion` option permits changes only under `paper/main.md` and `paper/figures/`, while continuing to reject changes to v1 raw inputs and `results/`.

Environment versions recorded in the manifest:

""")
    add(table(["Package", "Version"], [[k, v] for k, v in manifest["config"]["environment"].items()]))
    add("""
The public repository URL and archival DOI remain release actions rather than fabricated citation fields. The Chinese execution plan is `notes/draft_revision_plan_v2.md`; the completed experimental basis and validation history are in `results_v2/intermediate_revision_report.md`.
""")
    return "\n".join(out)


def main() -> None:
    OUT.write_text(build())
    print(f"saved appendix -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
