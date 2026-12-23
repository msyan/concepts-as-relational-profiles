"""Cached v2 robustness, anisotropy, and compositionality supplements."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.kernel_ridge import KernelRidge

from src.m1_recon import profiles, ridge_zero_shot, take
from src.m2_dynamics import STEPS
from src.m2_late_followup import recompute_t1_checkpoint
from src.m2c_anisotropy import cloud_anisotropy
from src.m2e_robustness import participation_ratio
from src.protocol import concept_mean
from src.v2_common import (DATA, RESULTS_V2, _sign_p, bootstrap_indices,
                           paired_contrast, save_json)

OUT = RESULTS_V2 / "03_robustness_and_mechanism"
COMP_OUT = RESULTS_V2 / "05_compositionality"
MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]
T1_MODELS = ["pythia-70m", "pythia-160m"]


def robustness() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    stats_path = RESULTS_V2 / "02_training_dynamics" / "module2_stats.json"
    stats = json.loads(stats_path.read_text())
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    cat_of = {w: c for c, words in concepts["categories"].items() for w in words}
    categories = sorted(set(cat_of[w] for w in B))
    cat_rows = {c: {"n_B": sum(cat_of[w] == c for w in B),
                    "words_B": [w for w in B if cat_of[w] == c]} for c in categories}
    category_means = {m: {} for m in MODELS}
    ranks_a = {m: {} for m in MODELS}
    inputs = [stats_path]
    for model in MODELS:
        for step in STEPS:
            b_values = np.asarray(stats["models"][model]["per_concept"][str(step)]["cos_per_layer"])[-1]
            category_means[model][str(step)] = {
                c: float(b_values[[i for i, w in enumerate(B) if cat_of[w] == c]].mean())
                for c in categories}
            path = DATA / "reps" / f"module2_{model}_step{step}.npz"
            z = np.load(path)
            reps, words = z["reps"], [str(w) for w in z["words"]]
            H_all = take(reps, words, all_concepts)
            mu = concept_mean(H_all, idx_A, "split_A")
            H_A_c = H_all[idx_A] - mu[None]
            ranks_a[model][str(step)] = [participation_ratio(H_A_c[:, l, :])
                                          for l in range(reps.shape[1])]
        print(f"robustness categories/rank: {model}", flush=True)
    rbf = {m: {} for m in MODELS}
    for model in MODELS:
        for step in (128, 143000):
            path = DATA / "reps" / f"module2_{model}_step{step}.npz"
            z = np.load(path)
            reps, words = z["reps"], [str(w) for w in z["words"]]
            H_all = take(reps, words, all_concepts)
            H_A, H_B = take(reps, words, A), take(reps, words, B)
            P = take(reps, words, vocab["probes"]["mixed"])
            mu = concept_mean(H_all, idx_A, "split_A")
            H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
            Phi = profiles(H_all - mu[None], P - mu[None])
            X_A, X_B = Phi[-1][idx_A], Phi[-1][[all_concepts.index(w) for w in B]]
            Y_A, Y_B = H_A_c[:, -1, :], H_B_c[:, -1, :]
            d2 = ((X_A[:, None] - X_A[None]) ** 2).sum(-1)
            gamma = 1.0 / (2.0 * np.median(d2[d2 > 0]))
            pred = KernelRidge(alpha=1.0, kernel="rbf", gamma=gamma).fit(X_A, Y_A).predict(X_B)
            cos = float(((pred * Y_B).sum(1) / (np.linalg.norm(pred, axis=1)
                         * np.linalg.norm(Y_B, axis=1))).mean())
            linear, _, _ = ridge_zero_shot(X_A, Y_A, X_B, Y_B)
            rbf[model][str(step)] = {"linear": float(linear.mean()), "rbf_kernel": cos,
                                      "gamma": float(gamma), "rbf_minus_linear": float(cos - linear.mean())}
    v1_robust_path = DATA.parent / "results" / "03_robustness_and_mechanism" / "module2_robustness.json"
    v1_robust = json.loads(v1_robust_path.read_text())
    inputs.append(v1_robust_path)
    out = {"config": {"models": MODELS, "steps": STEPS, "center_scope": "split_A",
                      "rbf": "fixed median heuristic only; no nested tuning",
                      "effective_rank_all400": "descriptive raw concept-cloud result copied from v1",
                      "effective_rank_split_A": "A-only sensitivity"},
           "q2_categories": {"categories": cat_rows, "mean_per_category": category_means},
           "q3_effective_rank_all400": v1_robust["q3_effective_rank"],
           "q3_effective_rank_split_A": ranks_a, "q4_kernel_ridge": rbf}
    save_json(OUT / "module2_robustness.json", out,
              input_paths=inputs + [DATA / "reps" / f"module2_{m}_step{s}.npz"
                                    for m in MODELS for s in (128, 143000)],
              vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"saved -> {OUT / 'module2_robustness.json'}", flush=True)


def anisotropy() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    metrics_path = RESULTS_V2 / "02_training_dynamics" / "module2_metrics.json"
    metrics = json.loads(metrics_path.read_text())
    concepts = vocab["concepts"]
    all_concepts, A = concepts["all"], concepts["split_A"]
    idx_A = [all_concepts.index(w) for w in A]
    out = {"config": {"models": T1_MODELS, "steps": STEPS, "center_scope": "split_A",
                      "cloud": "raw all-400 descriptive geometry",
                      "dispersion": "A-only centered profile entries",
                      "association": "18-point Spearman, descriptive/non-stationary"},
           "models": {}}
    inputs = [metrics_path]
    for model in T1_MODELS:
        rows = {}
        for step in STEPS:
            path = DATA / "reps" / f"module2_{model}_step{step}.npz"
            z = np.load(path)
            reps, words = z["reps"], [str(w) for w in z["words"]]
            H_all = take(reps, words, all_concepts)
            P = take(reps, words, vocab["probes"]["mixed"])
            mu = concept_mean(H_all, idx_A, "split_A")
            Phi = profiles(H_all - mu[None], P - mu[None])
            rows[str(step)] = {"cloud_per_layer": cloud_anisotropy(H_all),
                               "disp_per_layer": Phi.std(axis=(1, 2))}
        y = np.array([metrics["models"][model]["yoneda"][str(s)]["final_layer"] for s in STEPS])
        cloud = np.array([rows[str(s)]["cloud_per_layer"][-1] for s in STEPS])
        disp = np.array([rows[str(s)]["disp_per_layer"][-1] for s in STEPS])
        corr = {}
        for name, values in (("cloud", cloud), ("disp", disp)):
            r = spearmanr(y, values)
            corr[name] = {"rho": float(r.statistic), "p": float(r.pvalue)}
        out["models"][model] = {"series": rows, "spearman": corr}
    save_json(OUT / "module2_anisotropy.json", out, input_paths=inputs,
              vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"saved -> {OUT / 'module2_anisotropy.json'}", flush=True)


def _quantiles(values) -> dict:
    return {str(q): float(np.percentile(values, q)) for q in (0, 5, 25, 50, 75, 95, 100)}


def compositionality() -> None:
    chains_path = DATA / "t1_chains.json"
    chains = json.loads(chains_path.read_text())
    metrics_path = RESULTS_V2 / "02_training_dynamics" / "module2_metrics.json"
    metrics = json.loads(metrics_path.read_text())
    out = {"config": {"models": T1_MODELS, "steps": STEPS, "n_chains": len(chains["chains"]),
                      "centering": "offset invariant; no A-only change",
                      "aggregate_gain": "mean composition - max(mean d1, mean d2)",
                      "oracle": "per-chain max baseline; sensitivity diagnostic only"},
           "models": {}}
    inputs = [chains_path, metrics_path]
    for model in T1_MODELS:
        trajectory = {}
        for step in STEPS:
            rec = recompute_t1_checkpoint(model, step, chains)
            final = rec["per_layer"][-1]
            values = rec["per_chain"]
            comp = np.asarray(values["composition"])
            b1 = np.asarray(values["baseline_d1"])
            b2 = np.asarray(values["baseline_d2"])
            oracle = comp - np.maximum(b1, b2)
            aggregate = float(comp.mean() - max(b1.mean(), b2.mean()))
            trajectory[str(step)] = {
                "composition": float(comp.mean()), "baseline_d1": float(b1.mean()),
                "baseline_d2": float(b2.mean()), "aggregate_additive_gain": aggregate,
                "random": final["random"],
                "composition_negative_fraction": float((comp < 0).mean()),
                "composition_quantiles": _quantiles(comp),
                "oracle_gain_mean": float(oracle.mean()),
                "oracle_gain_negative_fraction": float((oracle < 0).mean()),
                "oracle_gain_quantiles": _quantiles(oracle),
                "composition_positive_03_fraction": float((comp > 0.3).mean()),
                "per_chain": {"composition": comp, "baseline_d1": b1, "baseline_d2": b2,
                              "oracle_gain": oracle},
            }
            for suffix in ("reps", "reps_t1"):
                prefix = "module2" if suffix == "reps" else "t1"
                inputs.append(DATA / suffix / f"{prefix}_{model}_step{step}.npz")
        comp_curve = [trajectory[str(s)]["composition"] for s in STEPS]
        y_curve = [metrics["models"][model]["yoneda"][str(s)]["final_layer"] for s in STEPS]
        r = spearmanr(comp_curve, y_curve)
        values64 = trajectory["64000"]["per_chain"]
        values143 = trajectory["143000"]["per_chain"]
        chain_idx = bootstrap_indices(len(chains["chains"]))
        contrasts = {key: paired_contrast(np.asarray(values143[key]), np.asarray(values64[key]), chain_idx)
                     for key in ("composition", "baseline_d1", "baseline_d2")}
        boot = {}
        for tag, values in (("64", values64), ("143", values143)):
            comp = np.asarray(values["composition"])[chain_idx].mean(1)
            b1 = np.asarray(values["baseline_d1"])[chain_idx].mean(1)
            b2 = np.asarray(values["baseline_d2"])[chain_idx].mean(1)
            boot[tag] = comp - np.maximum(b1, b2)
        aggregate_boot = boot["143"] - boot["64"]
        lo, hi = np.percentile(aggregate_boot, [2.5, 97.5])
        contrasts["aggregate_additive_gain"] = {
            "mean_diff": float(trajectory["143000"]["aggregate_additive_gain"]
                               - trajectory["64000"]["aggregate_additive_gain"]),
            "ci_lo": float(lo), "ci_hi": float(hi),
            "p_two_sided": _sign_p(aggregate_boot), "n_boot": len(aggregate_boot)}
        out["models"][model] = {"trajectory": trajectory,
                                "spearman_vs_yoneda": {"rho": float(r.statistic), "p": float(r.pvalue)},
                                "contrast_143000_minus_64000": contrasts}
        print(f"compositionality: {model}", flush=True)
    save_json(COMP_OUT / "module2_compositionality.json", out, input_paths=inputs,
              vocab_paths=[chains_path])
    print(f"saved -> {COMP_OUT / 'module2_compositionality.json'}", flush=True)


if __name__ == "__main__":
    robustness()
    anisotropy()
    compositionality()
