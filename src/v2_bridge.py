"""A-only contextual-drift bridge with all five frozen controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from src.extract import load_model
from src.m1_recon import profiles, take
from src.protocol import concept_mean
from src.v2_common import (DATA, RESULTS_V2, bootstrap_ci, bootstrap_indices,
                           save_json)

OUT = RESULTS_V2 / "06_context_drift"
N_SPLIT_HALF = 20
N_RANDOM_DIR = 200
N_SHUFFLE = 20


def cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def _paired(a, b, indices) -> dict:
    d = a - b
    boot = d[indices].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"control_mean": float(b.mean()), "diff_mean": float(d.mean()),
            "diff_ci_lo": float(lo), "diff_ci_hi": float(hi),
            "p_one_sided": float((1 + (boot <= 0).sum()) / (len(boot) + 1))}


def _two_sample(a, b, rng) -> dict:
    ia = rng.integers(0, len(a), size=(10_000, len(a)))
    ib = rng.integers(0, len(b), size=(10_000, len(b)))
    boot = a[ia].mean(1) - b[ib].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"control_mean": float(b.mean()), "diff_mean": float(a.mean() - b.mean()),
            "diff_ci_lo": float(lo), "diff_ci_hi": float(hi),
            "p_one_sided": float((1 + (boot <= 0).sum()) / (len(boot) + 1))}


def analyze_step(model_name: str, step: int, vocab: dict, mv: dict) -> tuple[dict, list[Path]]:
    concepts = mv["concepts"]
    all_concepts, A = concepts["all"], concepts["split_A"]
    idx_A = [all_concepts.index(w) for w in A]
    probes = vocab["probes"]["mixed"] if "probes" in vocab else mv["probes"]["mixed"]
    rng = np.random.default_rng(42)
    neutral_path = DATA / "reps" / f"module2_{model_name}_step{step}.npz"
    m3_path = DATA / "reps_m3" / f"module3_{model_name}_step{step}.npz"
    z = np.load(neutral_path)
    reps, words = z["reps"], [str(w) for w in z["words"]]
    H_all = take(reps, words, all_concepts)
    P_mix = take(reps, words, probes)
    mu = concept_mean(H_all, idx_A, "split_A")
    H_c, P_c = H_all - mu[None], P_mix - mu[None]
    Phi = profiles(H_c, P_c)
    maps = [Ridge(alpha=1.0).fit(Phi[l][idx_A], H_c[idx_A][:, l, :])
            for l in range(Phi.shape[0])]
    L = reps.shape[1]
    final = L - 1

    m3 = np.load(m3_path)
    amb = m3["amb_reps"] - mu[None, None, None]
    ctrl = m3["ctrl_reps"] - mu[None, None, None]
    amb_words = [str(w) for w in m3["amb_words"]]
    ctrl_words = [str(w) for w in m3["ctrl_words"]]
    W = len(amb_words)
    wu_path = DATA / "reps_m3" / f"module3_{model_name}_step{step}_Wu.npy"
    inputs = [neutral_path, m3_path]
    if wu_path.exists():
        W_U = np.load(wu_path)
        inputs.append(wu_path)
        wu_source = str(wu_path)
    else:
        if model_name == "pythia-410m":
            raise FileNotFoundError(
                f"missing {wu_path}; run `env/bin/python scripts/download_wu.py {step}` "
                "to fetch only the required unembedding tensor")
        model = load_model(model_name, checkpoint_value=step)
        W_U = model.W_U.detach().cpu().numpy().astype(np.float32)
        del model
        wu_source = f"loaded {model_name} checkpoint {step}"

    def drift(hA, hB):
        pA = profiles(hA[None], P_c)[:, 0, :]
        pB = profiles(hB[None], P_c)[:, 0, :]
        pred = np.stack([maps[l].predict(pB[l][None])[0] - maps[l].predict(pA[l][None])[0]
                         for l in range(L)])
        return hB - hA, pred, pB - pA

    head = {k: np.zeros((W, L)) for k in ("cos", "behavioral", "norm_obs", "norm_pred")}
    d_obs = np.zeros((W, amb.shape[-1]))
    d_phi = np.zeros((W, Phi.shape[-1]))
    for i in range(W):
        hA, hB = amb[i, 0].mean(0), amb[i, 1].mean(0)
        observed, predicted, dp = drift(hA, hB)
        d_obs[i], d_phi[i] = observed[final], dp[final]
        for l in range(L):
            head["cos"][i, l] = cos(observed[l], predicted[l])
            head["behavioral"][i, l] = cos(observed[l] @ W_U, predicted[l] @ W_U)
            head["norm_obs"][i, l] = np.linalg.norm(observed[l])
            head["norm_pred"][i, l] = np.linalg.norm(predicted[l])

    floor = np.zeros(W)
    for i in range(W):
        vals = []
        for fam in range(2):
            arr = amb[i, fam]
            for _ in range(N_SPLIT_HALF):
                perm = rng.permutation(len(arr))
                o, p, _ = drift(arr[perm[:8]].mean(0), arr[perm[8:]].mean(0))
                vals.append(cos(o[final], p[final]))
        floor[i] = np.mean(vals)
    random_dir = np.zeros(W)
    for i in range(W):
        u = rng.normal(size=(N_RANDOM_DIR, d_obs.shape[1]))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        random_dir[i] = np.abs(u @ d_obs[i] / np.linalg.norm(d_obs[i])).mean()
    perm_w = derangement(W, rng)
    mismatched = np.array([
        cos(d_obs[i], maps[final].predict(d_phi[perm_w[i]][None])[0]
            - maps[final].predict(np.zeros((1, Phi.shape[-1])))[0]) for i in range(W)])
    shuffled = np.zeros(W)
    for i in range(W):
        vals = []
        for _ in range(N_SHUFFLE):
            dp = d_phi[i][rng.permutation(Phi.shape[-1])]
            vals.append(cos(d_obs[i], maps[final].predict(dp[None])[0]
                            - maps[final].predict(np.zeros((1, Phi.shape[-1])))[0]))
        shuffled[i] = np.mean(vals)
    ctrl_cos = np.zeros(len(ctrl_words))
    ctrl_norm = np.zeros(len(ctrl_words))
    for j in range(len(ctrl_words)):
        o, p, _ = drift(ctrl[j, 0].mean(0), ctrl[j, 1].mean(0))
        ctrl_cos[j] = cos(o[final], p[final])
        ctrl_norm[j] = np.linalg.norm(o[final])

    h = head["cos"][:, final]
    idx_w = bootstrap_indices(W)
    comparisons = {
        "splithalf_floor": _paired(h, floor, idx_w),
        "random_direction": _paired(h, random_dir, idx_w),
        "control_words": _two_sample(h, ctrl_cos, rng),
        "mismatched_dphi": _paired(h, mismatched, idx_w),
        "shuffled_coords": _paired(h, shuffled, idx_w),
    }
    mag = head["norm_obs"][:, final] / np.maximum(head["norm_pred"][:, final], 1e-12)
    result = {
        "headline_final": {**bootstrap_ci(h, idx_w), "ci": [bootstrap_ci(h, idx_w)["ci_lo"], bootstrap_ci(h, idx_w)["ci_hi"]],
                           "per_word": dict(zip(amb_words, h.tolist()))},
        "headline_per_layer_mean": head["cos"].mean(0).tolist(),
        "behavioral_final": bootstrap_ci(head["behavioral"][:, final], idx_w),
        "behavioral_per_layer_mean": head["behavioral"].mean(0).tolist(),
        "magnitude_ratio_final_median": float(np.median(mag)),
        "magnitude_ratio_final_iqr": [float(np.percentile(mag, 25)), float(np.percentile(mag, 75))],
        "drift_norm_obs_median": float(np.median(head["norm_obs"][:, final])),
        "drift_norm_pred_median": float(np.median(head["norm_pred"][:, final])),
        "control_words_detail": dict(zip(ctrl_words, ctrl_cos.tolist())),
        "control_words_drift_norm_median": float(np.median(ctrl_norm)),
        "comparisons": comparisons,
        "formal_pass": bool(all(c["diff_ci_lo"] > 0 for c in comparisons.values())),
        "wu_source": wu_source,
    }
    print(f"{model_name} step {step}: headline {h.mean():.4f}; formal pass {result['formal_pass']}", flush=True)
    return result, inputs


def run(model_name: str, steps: list[int], output: Path | None = None) -> None:
    vocab = json.loads((DATA / "module3_vocab.json").read_text())
    mv = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    out = {"config": {"model": model_name, "steps": steps, "center_scope": "split_A",
                      "criterion_steps": [128, 143000], "seed": 42, "n_boot": 10_000,
                      "n_ambiguous": vocab["config"]["n_ambiguous"],
                      "n_control": vocab["config"]["n_control"],
                      "n_probe": len(mv["probes"]["mixed"]),
                      "formal_rule": "at steps 128 and 143000 only, every headline-control 95% CI lower bound > 0"},
           "steps": {}, "pre_registered_success": {}}
    inputs = []
    for step in steps:
        result, step_inputs = analyze_step(model_name, step, vocab, mv)
        out["steps"][str(step)] = result
        inputs.extend(step_inputs)
        if step in (128, 143000):
            out["pre_registered_success"][str(step)] = result["formal_pass"]
    tag = "" if model_name == "pythia-160m" else "_" + model_name.replace("pythia-", "")
    path = output or OUT / f"module3_drift{tag}.json"
    save_json(path, out, input_paths=inputs,
              vocab_paths=[DATA / "module2_vocab_pythia.json", DATA / "module3_vocab.json"])
    print(f"saved -> {path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["pythia-160m", "pythia-410m", "pythia-1b"])
    ap.add_argument("steps", nargs="*", type=int)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    default_steps = [0, 128, 512, 2000, 143000] if args.model != "pythia-1b" else [
        0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000, 16000, 32000, 64000, 143000]
    run(args.model, args.steps or default_steps, args.output)
