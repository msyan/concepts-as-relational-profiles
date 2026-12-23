"""A-only dynamics, uncertainty, and late-endpoint analysis from frozen caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.m2_dynamics import STEPS, changepoint_2seg
from src.m2_stats import CONTRASTS, recompute_checkpoint
from src.m2e_robustness import participation_ratio
from src.protocol import concept_mean
from src.v2_common import (BOOT_SEED, DATA, N_BOOT, RESULTS_V2, bootstrap_ci,
                           bootstrap_indices, paired_contrast, save_json)

OUT = RESULTS_V2 / "02_training_dynamics"
V1 = Path(__file__).resolve().parent.parent / "results"
MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]


def _ratio_contrast(det64, det143, fit64, fit143, idx_b, idx_a) -> dict:
    r64 = det64[idx_b].mean(1) / fit64[idx_a].mean(1)
    r143 = det143[idx_b].mean(1) / fit143[idx_a].mean(1)
    observed = det143.mean() / fit143.mean() - det64.mean() / fit64.mean()
    boot = r143 - r64
    lo, hi = np.percentile(boot, [2.5, 97.5])
    from src.v2_common import _sign_p
    return {"mean_diff": float(observed), "ci_lo": float(lo), "ci_hi": float(hi),
            "ci_half_width": float((hi - lo) / 2), "p_two_sided": _sign_p(boot),
            "n_boot": len(boot)}


def run() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    v1_metrics = json.loads((V1 / "02_training_dynamics" / "module2_metrics.json").read_text())
    v1_robust = json.loads((V1 / "03_robustness_and_mechanism" /
                            "module2_robustness.json").read_text())
    rec = {model: {} for model in MODELS}
    input_paths = []
    for model in MODELS:
        for step in STEPS:
            path = DATA / "reps" / f"module2_{model}_step{step}.npz"
            input_paths.append(path)
            rec[model][step] = recompute_checkpoint(model, step, vocab, center_scope="split_A")
        print(f"recomputed A-only {model}: {len(rec[model])} checkpoints", flush=True)

    metrics = {
        "config": {"steps": STEPS, "models": MODELS, "alpha": 1.0, "seed": 42,
                   "n_A": len(vocab["concepts"]["split_A"]),
                   "n_B": len(vocab["concepts"]["split_B"]),
                   "n_probe_mixed": len(vocab["probes"]["mixed"]),
                   "center_scope": "split_A", "headline": "final layer",
                   "fit_A": "in-sample fit/reference, not a strict ceiling",
                   "analogy": "raw analogy copied unchanged from v1; no recomputation needed"},
        "models": {},
    }
    for model in MODELS:
        yoneda = {}
        for step in STEPS:
            r = rec[model][step]
            yoneda[str(step)] = {
                "per_layer": r["per_layer"], "final_layer": r["per_layer"][-1],
                "shuffled_per_layer": r["shuffled_per_layer"],
                "fit_A_per_layer": r["fit_A_per_layer"],
                "highfreq50_per_layer": r["highfreq50_per_layer"],
            }
        cp = changepoint_2seg(STEPS, [yoneda[str(s)]["final_layer"] for s in STEPS])
        cp["steps"] = STEPS
        metrics["models"][model] = {
            "yoneda": yoneda,
            "analogy": v1_metrics["models"][model]["analogy"],
            "changepoint": cp,
        }
    save_json(OUT / "module2_metrics.json", metrics, input_paths=input_paths + [
        V1 / "02_training_dynamics" / "module2_metrics.json"],
        vocab_paths=[DATA / "module2_vocab_pythia.json", DATA / "analogy_filtered_pythia.json"])

    idx_b = bootstrap_indices(len(vocab["concepts"]["split_B"]))
    idx_a = bootstrap_indices(len(vocab["concepts"]["split_A"]))
    stats = {
        "config": {"steps": STEPS, "models": MODELS, "alpha": 1.0, "seed": BOOT_SEED,
                   "n_boot": N_BOOT, "center_scope": "split_A",
                   "n_A": len(vocab["concepts"]["split_A"]),
                   "n_B": len(vocab["concepts"]["split_B"]),
                   "contrasts": CONTRASTS,
                   "ratio_steps": [0, 128, 512, 2000, 8000, 143000],
                   "uncertainty_scope": "concept sampling only; one training run",
                   "p_value": "plus-one corrected two-sided bootstrap sign-tail"},
        "models": {},
    }
    for model in MODELS:
        m = {"B_words": rec[model][STEPS[0]]["B_words"], "per_concept": {},
             "bootstrap_final_layer": {}, "contrasts": {}, "ratio_final_layer": {}}
        for step in STEPS:
            r = rec[model][step]
            final = r["cos_per_layer"][-1]
            fit = r["fit_A_cos_per_layer"][-1]
            m["per_concept"][str(step)] = {
                "cos_per_layer": r["cos_per_layer"],
                "final_layer_mean": float(final.mean()),
                "fit_A_final": float(fit.mean()),
                "fit_A_per_concept": fit,
            }
            m["bootstrap_final_layer"][str(step)] = bootstrap_ci(final, idx_b)
            m["ratio_final_layer"][str(step)] = float(final.mean() / fit.mean())
        for ca, cb in CONTRASTS:
            m["contrasts"][f"{ca}_vs_{cb}"] = paired_contrast(
                rec[model][ca]["cos_per_layer"][-1], rec[model][cb]["cos_per_layer"][-1], idx_b)
        stats["models"][model] = m
    save_json(OUT / "module2_stats.json", stats, input_paths=input_paths,
              vocab_paths=[DATA / "module2_vocab_pythia.json"])

    late = {
        "config": {"steps": STEPS, "late_steps": [64000, 143000], "models": MODELS,
                   "center_scope": "split_A", "analysis_status": "A-only primary reanalysis",
                   "n_boot": N_BOOT, "seed": BOOT_SEED,
                   "fit_A": "in-sample fit/reference", "effective_rank_all400": "descriptive, copied unchanged from v1",
                   "effective_rank_split_A": "sensitivity analysis on A-only centered A concepts"},
        "models": {},
    }
    all_concepts = vocab["concepts"]["all"]
    a_words = vocab["concepts"]["split_A"]
    idx_A = [all_concepts.index(w) for w in a_words]
    for model in MODELS:
        trajectory = {}
        for step in STEPS:
            path = DATA / "reps" / f"module2_{model}_step{step}.npz"
            z = np.load(path)
            reps, words = z["reps"], [str(w) for w in z["words"]]
            H_all = reps[[words.index(w) for w in all_concepts]]
            mu = concept_mean(H_all, idx_A, "split_A")
            rank_a = participation_ratio((H_all[idx_A] - mu[None])[:, -1, :])
            r = rec[model][step]
            det = r["cos_per_layer"][-1]
            fit = r["fit_A_cos_per_layer"][-1]
            trajectory[str(step)] = {
                "determinacy": float(det.mean()), "fit_A": float(fit.mean()),
                "universality_ratio": float(det.mean() / fit.mean()),
                "effective_rank_all400": v1_robust["q3_effective_rank"][model][
                    "per_layer_pr"][str(step)][-1],
                "effective_rank_split_A": float(rank_a),
            }
        c = {
            "determinacy": paired_contrast(rec[model][143000]["cos_per_layer"][-1],
                                            rec[model][64000]["cos_per_layer"][-1], idx_b),
            "fit_A": paired_contrast(rec[model][143000]["fit_A_cos_per_layer"][-1],
                                      rec[model][64000]["fit_A_cos_per_layer"][-1], idx_a),
            "universality_ratio": _ratio_contrast(
                rec[model][64000]["cos_per_layer"][-1], rec[model][143000]["cos_per_layer"][-1],
                rec[model][64000]["fit_A_cos_per_layer"][-1],
                rec[model][143000]["fit_A_cos_per_layer"][-1], idx_b, idx_a),
            "effective_rank_all400": trajectory["143000"]["effective_rank_all400"] - trajectory["64000"]["effective_rank_all400"],
            "effective_rank_split_A": trajectory["143000"]["effective_rank_split_A"] - trajectory["64000"]["effective_rank_split_A"],
        }
        late["models"][model] = {"trajectory": trajectory,
                                 "endpoints": {s: trajectory[s] for s in ("64000", "143000")},
                                 "contrast_143000_minus_64000": c}
        print(f"late A-only {model}: {c['determinacy']['mean_diff']:+.4f}", flush=True)
    save_json(OUT / "module2_late_followup.json", late,
              input_paths=input_paths + [V1 / "03_robustness_and_mechanism" /
                                         "module2_robustness.json"],
              vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"saved A-only dynamics -> {OUT}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.parse_args()
    run()
