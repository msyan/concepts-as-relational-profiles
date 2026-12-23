"""End-to-end v2 acceptance checks and versioned artifact manifest."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from src.v2_common import (DATA, RESULTS_V2, ROOT, code_version, load_config,
                           paper_figures_synchronized, paper_main_changed_from_v1,
                           save_json, sha256_file)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def validate() -> dict:
    config = load_config()
    checks = {}
    v2_metrics = read(RESULTS_V2 / "02_training_dynamics" / "module2_metrics.json")
    checks["dynamics_3_models_18_steps"] = all(
        len(v2_metrics["models"][m]["yoneda"]) == 18 for m in config["models"]["dynamics"])
    ablation = read(RESULTS_V2 / "03_robustness_and_mechanism" / "induction_zero_ablation.json")
    checks["ablation_20_conditions"] = len(ablation["checkpoints"]) == 5 and all(
        len(row["conditions"]) == 7 for row in ablation["checkpoints"].values())
    extraction = read(RESULTS_V2 / "03_robustness_and_mechanism" / "induction_zero_extraction_log.json")
    checks["ablation_16_new_extractions"] = sum(
        row["status"] == "extracted_v2" for row in extraction["conditions"].values()) == 16
    checks["ablation_4_reused_v1"] = sum(
        row["source"] == "reused_v1" for row in extraction["conditions"].values()) == 4
    checks["random_scores_complete"] = all(
        len(row["heads"][condition]["induction_scores"]) == 10
        for row in ablation["checkpoints"].values()
        for condition in ("ind_zero", "rnd42_zero", "rnd43_zero", "rnd44_zero"))
    cross = read(RESULTS_V2 / "04_crosslayer" / "module2_crosslayer_v2.json")
    checks["crosslayer_10_matrices"] = len(cross["checkpoints"]) == 10
    checks["crosslayer_diagonal_gate"] = cross["validation"]["profile_diagonal_passed"]
    checks["crosslayer_permutation_counts"] = all(
        row["config"]["n_profile_permutations"] == 20
        and row["config"]["n_direct_permutations"] == 20
        and row["config"]["n_residual_profile_permutations"] == 10
        for row in cross["checkpoints"].values())
    checks["crossfit_A_only_5fold"] = all(
        len(row["config"]["fold_test_indices"]) == 5
        and sum(len(fold) for fold in row["config"]["fold_test_indices"]) == row["config"]["n_A"]
        for row in cross["checkpoints"].values())
    bridge1b = read(RESULTS_V2 / "06_context_drift" / "module3_drift_1b.json")
    checks["bridge_1b_18_steps_5_controls"] = len(bridge1b["steps"]) == 18 and all(
        len(row["comparisons"]) == 5 for row in bridge1b["steps"].values())
    wu_validation = read(RESULTS_V2 / "wu_validation.json")
    checks["wu_range_tensor_exactly_validated"] = wu_validation["passed"]
    checks["wu_410m_all_battery_steps"] = all(
        (DATA / "reps_m3" / f"module3_pythia-410m_step{step}_Wu.npy").exists()
        for step in (0, 128, 512, 2000, 143000))
    checks["bridge_formal_only_128_143000"] = all(
        set(read(path)["pre_registered_success"]) == {"128", "143000"}
        for path in (RESULTS_V2 / "06_context_drift").glob("module3_drift*.json")
        if "pilot" not in path.name)
    figures = list((RESULTS_V2 / "figures").glob("fig*.png"))
    checks["seven_png_figures"] = len(figures) == 7
    checks["seven_pdf_figures"] = len(list((RESULTS_V2 / "figures").glob("fig*.pdf"))) == 7
    protected = read(RESULTS_V2 / "hash_verification.json")
    checks["protected_v1_hashes_unchanged"] = protected.get("protected_v1_unchanged", protected["passed"])
    checks["paper_main_v2_modified"] = paper_main_changed_from_v1()
    checks["paper_figures_synchronized"] = paper_figures_synchronized()
    audit_path = RESULTS_V2 / "paper_audit.json"
    checks["paper_audit_passed"] = audit_path.exists() and read(audit_path)["passed"]
    metadata_missing = []
    for path in (RESULTS_V2).glob("**/*.json"):
        if path.name in ("config.json", "manifest.json", "validation.json"):
            continue
        data = read(path)
        metadata = data.get("metadata", {})
        required = ("protocol", "code", "input_sha256", "vocab_sha256")
        if not all(key in metadata for key in required):
            metadata_missing.append(str(path.relative_to(ROOT)))
    checks["json_provenance_complete"] = not metadata_missing
    battery_vocab = read(DATA / "module2_battery_vocab_v2.json")
    checks["v2_greedy_orders_present"] = set(battery_vocab.get("greedy_order", {})) == {
        "pythia-70m", "pythia-160m"}
    checks["config_still_frozen"] = config["status"] == "frozen_before_new_results"
    return {"config": {"center_scope": "split_A", "tolerance": 1e-6},
            "checks": checks, "passed": all(checks.values()),
            "metadata_missing": metadata_missing,
            "crosslayer_profile_diag_max_abs_diff": cross["validation"]["profile_diagonal_max_abs_diff"]}


def comparisons() -> dict:
    s1 = read(ROOT / "results" / "01_static_determinacy" / "module1_metrics.json")
    s2 = read(RESULTS_V2 / "01_static_determinacy" / "module1_metrics.json")
    d1 = read(ROOT / "results" / "02_training_dynamics" / "module2_metrics.json")
    d2 = read(RESULTS_V2 / "02_training_dynamics" / "module2_metrics.json")
    out = {"static_highfreq50_final": {
        key: {"v1": s1["controls"]["highfreq@50"][key][-1],
              "v2": s2["controls"]["highfreq@50"][key][-1],
              "difference": s2["controls"]["highfreq@50"][key][-1] - s1["controls"]["highfreq@50"][key][-1]}
        for key in ("zeroshot_B", "fit_A", "shuffled", "random_init")}, "dynamics": {},
        "bridge_formal": {}, "crosslayer": {}}
    for model in d2["config"]["models"]:
        rows = {}
        for step in (128, 256, 2000, 8000, 16000, 64000, 143000):
            old = d1["models"][model]["yoneda"][str(step)]["final_layer"]
            new = d2["models"][model]["yoneda"][str(step)]["final_layer"]
            rows[str(step)] = {"v1": old, "v2": new, "difference": new - old}
        out["dynamics"][model] = {"checkpoints": rows,
                                  "elbow_v1": d1["models"][model]["changepoint"]["elbow_step"],
                                  "elbow_v2": d2["models"][model]["changepoint"]["elbow_step"]}
    for model, filename in (("pythia-160m", "module3_drift.json"),
                            ("pythia-410m", "module3_drift_410m.json"),
                            ("pythia-1b", "module3_drift_1b.json")):
        old = read(ROOT / "results" / "06_context_drift" / filename)
        new = read(RESULTS_V2 / "06_context_drift" / filename)
        out["bridge_formal"][model] = {
            step: {"v1": old["pre_registered_success"][step],
                   "v2": new["pre_registered_success"][step],
                   "headline_v1": old["steps"][step]["headline_final"]["mean"],
                   "headline_v2": new["steps"][step]["headline_final"]["mean"]}
            for step in ("128", "143000")}
    old_cross = read(ROOT / "results" / "04_crosslayer" / "module2_crosslayer.json")
    new_cross = read(RESULTS_V2 / "04_crosslayer" / "module2_crosslayer_v2.json")
    for model in ("pythia-70m", "pythia-160m"):
        for step in (0, 128, 512, 2000, 143000):
            key = f"{model}/step{step}"
            out["crosslayer"][key] = {
                "profile_offdiag_v1": old_cross["summaries"][model][str(step)]["offdiag_mean"],
                "profile_offdiag_v2": new_cross["summaries"][key]["profile_offdiag_mean"],
                "residual_r2_offdiag_v2": new_cross["summaries"][key]["residual_r2_offdiag_mean"]}
    old_battery = read(ROOT / "results" / "03_robustness_and_mechanism" / "module2_battery.json")
    new_battery = read(RESULTS_V2 / "03_robustness_and_mechanism" / "module2_battery.json")
    out["battery_143000_n5"] = {}
    for model in ("pythia-70m", "pythia-160m"):
        layer = new_battery["models"][model]["143000"]["n_layers"] - 1
        out["battery_143000_n5"][model] = {}
        for strategy in ("random", "highfreq", "nsm", "greedy", "pca"):
            key = f"{strategy}@5"
            old = old_battery["models"][model]["143000"]["cells"][key]["zeroshot_B_per_layer"][layer]
            new = new_battery["models"][model]["143000"]["cells"][key]["zeroshot_B_per_layer"][layer]
            out["battery_143000_n5"][model][strategy] = {"v1": old, "v2": new, "difference": new - old}
    old_comp = read(ROOT / "results" / "02_training_dynamics" / "module2_late_followup.json")
    new_comp = read(RESULTS_V2 / "05_compositionality" / "module2_compositionality.json")
    out["composition_143000"] = {}
    for model in ("pythia-70m", "pythia-160m"):
        old = old_comp["compositionality"]["models"][model]["trajectory"]["143000"]
        new = new_comp["models"][model]["trajectory"]["143000"]
        out["composition_143000"][model] = {
            "raw_v1": old["composition"], "raw_v2": new["composition"],
            "aggregate_gain_v1": old["additive_gain"],
            "aggregate_gain_v2": new["aggregate_additive_gain"],
            "oracle_gain_mean_v2": new["oracle_gain_mean"],
            "oracle_negative_fraction_v2": new["oracle_gain_negative_fraction"]}
    old_abl = read(ROOT / "results" / "03_robustness_and_mechanism" / "induction_ablation.json")
    new_abl = read(RESULTS_V2 / "03_robustness_and_mechanism" / "induction_zero_ablation.json")
    out["ablation_shared_conditions"] = {}
    for step in (2000, 143000):
        out["ablation_shared_conditions"][str(step)] = {}
        for old_name, new_name in (("ind_zero", "ind_zero"), ("rnd_zero", "rnd42_zero")):
            old = old_abl[str(step)][old_name]["final_layer"]
            new = new_abl["checkpoints"][str(step)]["conditions"][new_name]["mean"]
            out["ablation_shared_conditions"][str(step)][new_name] = {
                "v1": old, "v2": new, "difference": new - old}
    old_rbf = read(ROOT / "results" / "03_robustness_and_mechanism" / "module2_robustness.json")
    new_rbf = read(RESULTS_V2 / "03_robustness_and_mechanism" / "module2_robustness.json")
    out["rbf"] = {}
    for model in ("pythia-70m", "pythia-160m", "pythia-410m"):
        out["rbf"][model] = {}
        for step in (128, 143000):
            old = old_rbf["q4_kernel_ridge"][model][str(step)]["rbf_kernel"]
            new = new_rbf["q4_kernel_ridge"][model][str(step)]["rbf_kernel"]
            out["rbf"][model][str(step)] = {"v1": old, "v2": new, "difference": new - old}
    return out


def main() -> None:
    validation = validate()
    save_json(RESULTS_V2 / "validation.json", validation,
              input_paths=[RESULTS_V2 / "input_hashes.json", RESULTS_V2 / "hash_verification.json"])
    if not validation["passed"]:
        failed = [k for k, v in validation["checks"].items() if not v]
        raise AssertionError(f"v2 acceptance checks failed: {failed}; {validation['metadata_missing']}")
    output_files = []
    for path in sorted(RESULTS_V2.glob("**/*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        output_files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                             "sha256": sha256_file(path)})
    new_raw = []
    for path in sorted((DATA / "reps_ablation_v2").glob("*.npz")):
        new_raw.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                        "sha256": sha256_file(path)})
    manifest = {
        "config": {"version": "v2", "protocol": load_config(),
                   "code": code_version(), "output_root": "results_v2",
                   "environment": {package: importlib.metadata.version(package)
                                   for package in ("numpy", "torch", "transformer-lens", "scikit-learn", "scipy", "matplotlib")},
                   "paper_modified": paper_main_changed_from_v1(), "new_raw_cache_count": len(new_raw)},
        "validation_summary": {"passed": validation["passed"], "checks": validation["checks"]},
        "v1_to_v2_changes": comparisons(),
        "new_raw_caches": new_raw,
        "outputs": output_files,
    }
    save_json(RESULTS_V2 / "manifest.json", manifest,
              input_paths=[RESULTS_V2 / "config.json", RESULTS_V2 / "input_hashes.json",
                           RESULTS_V2 / "validation.json"],
              vocab_paths=[DATA / "module1_vocab.json", DATA / "module2_vocab_pythia.json",
                           DATA / "module1_greedy_v2.json", DATA / "module2_battery_vocab_v2.json"])
    print(f"manifest saved with {len(output_files)} outputs and {len(new_raw)} new raw caches", flush=True)


if __name__ == "__main__":
    main()
