"""A-only cross-layer profile/direct matrices and cross-fitted residual control."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.m1_recon import profiles, ridge_zero_shot, take
from src.protocol import concept_mean
from src.v2_common import (DATA, RESULTS_V2, bootstrap_indices, load_config,
                           paired_contrast, row_cosines, save_json, _sign_p)

OUT = RESULTS_V2 / "04_crosslayer"
CHECKPOINTS = OUT / "checkpoints"
MODELS = ["pythia-70m", "pythia-160m"]
STEPS = [0, 128, 512, 2000, 143000]


def permutation_summary(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "p025": float(np.percentile(a, 2.5)),
            "p975": float(np.percentile(a, 97.5)), "min": float(a.min()),
            "max": float(a.max()), "absmax": float(np.abs(a).max()),
            "values": a}


def residual_metrics(X_A, X_B, residual_A, residual_B, rng, indices,
                     n_permutations: int) -> dict:
    reg = Ridge(alpha=1.0).fit(X_A, residual_A)
    pred = reg.predict(X_B)
    target_ss = (residual_B ** 2).sum(1)
    error = ((residual_B - pred) ** 2).sum(1)
    denominator = float(target_ss.sum())
    r2 = 1.0 - float(error.sum()) / max(denominator, 1e-20)
    cos = row_cosines(pred, residual_B)
    boot_r2 = 1.0 - error[indices].sum(1) / np.maximum(target_ss[indices].sum(1), 1e-20)
    lo, hi = np.percentile(boot_r2, [2.5, 97.5])

    shuffled_errors, shuffled_cos, shuffled_r2 = [], [], []
    for _ in range(n_permutations):
        perm = rng.permutation(len(X_A))
        reg_s = Ridge(alpha=1.0).fit(X_A[perm], residual_A)
        pred_s = reg_s.predict(X_B)
        error_s = ((residual_B - pred_s) ** 2).sum(1)
        shuffled_errors.append(error_s)
        shuffled_cos.append(row_cosines(pred_s, residual_B))
        shuffled_r2.append(1.0 - float(error_s.sum()) / max(denominator, 1e-20))
    mean_shuffle_error = np.mean(shuffled_errors, axis=0)
    mean_shuffle_cos = np.mean(shuffled_cos, axis=0)
    boot_shuffle_r2 = 1.0 - mean_shuffle_error[indices].sum(1) / np.maximum(
        target_ss[indices].sum(1), 1e-20)
    boot_increment = boot_r2 - boot_shuffle_r2
    inc_lo, inc_hi = np.percentile(boot_increment, [2.5, 97.5])
    slo, shi = np.percentile(boot_shuffle_r2, [2.5, 97.5])
    return {
        "residual_r2": float(r2), "residual_r2_ci_lo": float(lo), "residual_r2_ci_hi": float(hi),
        "zero_predictor_r2": 0.0, "zero_predictor_cosine": 0.0,
        "residual_cos": float(cos.mean()),
        "residual_cos_per_concept": cos,
        "residual_target_ss": denominator,
        "residual_target_ss_per_concept": target_ss,
        "shuffled_r2": permutation_summary(shuffled_r2),
        "shuffled_mean_r2_ci_lo": float(slo), "shuffled_mean_r2_ci_hi": float(shi),
        "incremental_r2_vs_shuffle": float(r2 - np.mean(shuffled_r2)),
        "incremental_r2_ci_lo": float(inc_lo), "incremental_r2_ci_hi": float(inc_hi),
        "incremental_r2_p_two_sided": _sign_p(boot_increment),
        "shuffled_residual_cos": float(mean_shuffle_cos.mean()),
        "residual_cos_vs_shuffle": paired_contrast(cos, mean_shuffle_cos, indices),
    }


def compute_checkpoint(model_name: str, step: int, vocab: dict) -> dict:
    config = load_config()["crosslayer"]
    n_profile_perm = config["profile_permutations"]
    n_direct_perm = config["direct_permutations"]
    n_residual_perm = config["residual_profile_permutations"]
    path_npz = DATA / "reps" / f"module2_{model_name}_step{step}.npz"
    z = np.load(path_npz)
    reps, words = z["reps"], [str(w) for w in z["words"]]
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    H_all = take(reps, words, all_concepts)
    H_A, H_B = take(reps, words, A), take(reps, words, B)
    P = take(reps, words, vocab["probes"]["mixed"])
    mu = concept_mean(H_all, idx_A, "split_A")
    H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
    Phi = profiles(H_all - mu[None], P - mu[None])
    L = reps.shape[1]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(A))
    rng = np.random.default_rng(42)
    indices = bootstrap_indices(len(B))
    cells = []
    start = time.perf_counter()
    for source in range(L):
        for target in range(L):
            X_A, X_B = Phi[source][idx_A], Phi[source][idx_B]
            Y_A, Y_B = H_A_c[:, target, :], H_B_c[:, target, :]
            cos_p, _, reg_p = ridge_zero_shot(X_A, Y_A, X_B, Y_B)
            pred_A_p = reg_p.predict(X_A)
            fit_p = float(row_cosines(pred_A_p, Y_A).mean())
            shuf_p = []
            for _ in range(n_profile_perm):
                perm = rng.permutation(len(A))
                cos_s, _, _ = ridge_zero_shot(X_A[perm], Y_A, X_B, Y_B)
                shuf_p.append(float(cos_s.mean()))

            D_A, D_B = H_A_c[:, source, :], H_B_c[:, source, :]
            cos_d, _, direct_reg = ridge_zero_shot(D_A, Y_A, D_B, Y_B)
            pred_A_d = direct_reg.predict(D_A)
            fit_d = float(row_cosines(pred_A_d, Y_A).mean())
            shuf_d = []
            for _ in range(n_direct_perm):
                perm = rng.permutation(len(A))
                cos_s, _, _ = ridge_zero_shot(D_A[perm], Y_A, D_B, Y_B)
                shuf_d.append(float(cos_s.mean()))

            residual_A = np.zeros_like(Y_A)
            for train, test in folds:
                fold_reg = Ridge(alpha=1.0).fit(D_A[train], Y_A[train])
                residual_A[test] = Y_A[test] - fold_reg.predict(D_A[test])
            residual_B = Y_B - direct_reg.predict(D_B)
            residual = residual_metrics(X_A, X_B, residual_A, residual_B, rng, indices,
                                        n_residual_perm)
            cells.append({"source": source, "target": target,
                          "profile_cos": float(cos_p.mean()), "profile_fit_A": fit_p,
                          "profile_shuffled": permutation_summary(shuf_p),
                          "direct_cos": float(cos_d.mean()), "direct_fit_A": fit_d,
                          "direct_shuffled": permutation_summary(shuf_d),
                          **residual})
        print(f"{model_name} step {step}: source layer {source + 1}/{L} done; "
              f"elapsed {time.perf_counter() - start:.1f}s", flush=True)
    out = {"config": {"model": model_name, "step": step, "center_scope": "split_A",
                      "alpha": 1.0, "seed": 42, "n_A": len(A), "n_B": len(B),
                      "n_profile_permutations": n_profile_perm,
                      "n_direct_permutations": n_direct_perm,
                      "n_residual_profile_permutations": n_residual_perm,
                      "fold_test_indices": [test.tolist() for _, test in folds],
                      "residual_r2": "pooled held-out 1-SSE/SST; zero predictor=0"},
           "seconds": time.perf_counter() - start, "cells": cells}
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    save_json(CHECKPOINTS / f"{model_name}_step{step}.json", out,
              input_paths=[path_npz], vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"checkpoint saved in {out['seconds']:.1f}s", flush=True)
    return out


def matrix(cells: list[dict], key: str) -> list[list[float]]:
    L = max(c["source"] for c in cells) + 1
    M = np.full((L, L), np.nan)
    for cell in cells:
        M[cell["source"], cell["target"]] = cell[key]
    return M.tolist()


def summary(cells: list[dict]) -> dict:
    off = [c for c in cells if c["source"] != c["target"]]
    diag = [c for c in cells if c["source"] == c["target"]]
    r2 = np.array([c["residual_r2"] for c in off])
    inc = np.array([c["incremental_r2_vs_shuffle"] for c in off])
    best = off[int(np.argmax(r2))]
    worst = off[int(np.argmin(r2))]
    return {
        "profile_diag_mean": float(np.mean([c["profile_cos"] for c in diag])),
        "profile_offdiag_mean": float(np.mean([c["profile_cos"] for c in off])),
        "direct_diag_mean": float(np.mean([c["direct_cos"] for c in diag])),
        "direct_offdiag_mean": float(np.mean([c["direct_cos"] for c in off])),
        "profile_over_direct_offdiag": float(np.mean([c["profile_cos"] for c in off])
                                              / np.mean([c["direct_cos"] for c in off])),
        "residual_r2_offdiag_mean": float(r2.mean()),
        "residual_r2_offdiag_median": float(np.median(r2)),
        "residual_r2_offdiag_quantiles": {str(q): float(np.percentile(r2, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
        "residual_r2_positive_fraction": float((r2 > 0).mean()),
        "residual_r2_ci_above_zero_fraction": float(np.mean([c["residual_r2_ci_lo"] > 0 for c in off])),
        "incremental_r2_offdiag_mean": float(inc.mean()),
        "incremental_r2_ci_above_zero_fraction": float(np.mean([c["incremental_r2_ci_lo"] > 0 for c in off])),
        "residual_cos_offdiag_mean": float(np.mean([c["residual_cos"] for c in off])),
        "shuffled_residual_r2_offdiag_mean": float(np.mean([c["shuffled_r2"]["mean"] for c in off])),
        "best_residual_cell": {"source": best["source"], "target": best["target"], "r2": best["residual_r2"]},
        "worst_residual_cell": {"source": worst["source"], "target": worst["target"], "r2": worst["residual_r2"]},
        "diag_residual_target_ss_min": float(min(c["residual_target_ss"] for c in diag)),
        "offdiag_residual_target_ss_min": float(min(c["residual_target_ss"] for c in off)),
    }


def aggregate() -> None:
    out = {"config": {"models": MODELS, "steps": STEPS, "center_scope": "split_A",
                      "direct_reference": "direct-ridge reference, not a ceiling",
                      "primary_summary": "off-diagonal cross-fitted held-out residual R2"},
           "checkpoints": {}, "summaries": {}}
    metrics_path = RESULTS_V2 / "02_training_dynamics" / "module2_metrics.json"
    dynamics = json.loads(metrics_path.read_text())
    inputs = [metrics_path]
    max_diag_diff = 0.0
    for model in MODELS:
        for step in STEPS:
            path = CHECKPOINTS / f"{model}_step{step}.json"
            data = json.loads(path.read_text())
            key = f"{model}/step{step}"
            out["checkpoints"][key] = data
            out["summaries"][key] = summary(data["cells"])
            cells = data["cells"]
            n_layers = max(c["source"] for c in cells) + 1
            diag = [next(c for c in cells if c["source"] == layer and c["target"] == layer)["profile_cos"]
                    for layer in range(n_layers)]
            ref = dynamics["models"][model]["yoneda"][str(step)]["per_layer"]
            max_diag_diff = max(max_diag_diff, float(np.abs(np.asarray(diag) - ref).max()))
            inputs.append(path)
            s = out["summaries"][key]
            print(f"{key}: residual offdiag mean {s['residual_r2_offdiag_mean']:.4f}; "
                  f"positive {s['residual_r2_positive_fraction']:.2%}; "
                  f"CI>0 {s['residual_r2_ci_above_zero_fraction']:.2%}", flush=True)
    out["validation"] = {"profile_diagonal_max_abs_diff": max_diag_diff,
                         "profile_diagonal_passed": bool(max_diag_diff < 1e-6),
                         "n_matrices": len(out["checkpoints"]),
                         "n_expected_matrices": len(MODELS) * len(STEPS)}
    assert out["validation"]["profile_diagonal_passed"]
    save_json(OUT / "module2_crosslayer_v2.json", out, input_paths=inputs,
              vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"saved aggregate -> {OUT / 'module2_crosslayer_v2.json'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["benchmark", "run", "aggregate"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    if args.mode == "aggregate":
        aggregate()
    else:
        cases = [("pythia-160m", 0)] if args.mode == "benchmark" else [
            (m, s) for m in MODELS for s in STEPS]
        for model, step in cases:
            path = CHECKPOINTS / f"{model}_step{step}.json"
            if path.exists() and not args.force:
                print(f"skip {model} step {step} (checkpoint JSON cached)", flush=True)
                continue
            compute_checkpoint(model, step, vocab)
