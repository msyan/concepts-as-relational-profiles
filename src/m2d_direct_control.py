"""Legacy v1 direct-ridge L×L reference.

For each ordered layer pair, fit ridge R: h^(l) -> h^(l') on split A and
zero-shot reconstruct split B using the full representation rather than the
136-dim profile. The direct map is a descriptive reference, not a theoretical
upper bound for every readout. Profile/direct ratios describe relative
reconstruction quality but do not establish incremental information, coordinate
freedom, or exclusion of residual-stream redundancy.

The current paper uses `src/v2_crosslayer.py`, which adds cross-fitted residual
analysis. This legacy entry writes only to results/04_crosslayer and must not be
used to regenerate claims for the v2 manuscript.

Controls per checkpoint: shuffled inputs (one fresh permutation of the A rows
per (l, l') pair, rng seed 42); fit-on-A recorded alongside. Diagonal self-maps
are sanity references.

Outputs: results/04_crosslayer/module2_crosslayer_direct.{json,md}. Cached reps only.

Run: python -m src.m2d_direct_control
"""

import json
from pathlib import Path

import numpy as np

from src.m1_recon import take, ridge_zero_shot, ALPHA
from src.m2_dynamics import MODELS
from src.m2b_battery import STEPS as BATTERY_STEPS
from src.protocol import concept_mean

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "04_crosslayer"


def direct_matrices(model_name: str, step: int, vocab: dict,
                    center_scope: str = "all_concepts") -> dict:
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]

    z = np.load(REPS / f"module2_{model_name}_step{step}.npz")
    reps, words = z["reps"], [str(w) for w in z["words"]]
    n_layers = reps.shape[1]

    H_all = take(reps, words, all_concepts)
    H_A, H_B = take(reps, words, A), take(reps, words, B)
    mu = concept_mean(H_all, idx_A, center_scope)
    H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]

    zs = np.zeros((n_layers, n_layers))
    fit_a = np.zeros((n_layers, n_layers))
    shuf = np.zeros((n_layers, n_layers))
    rng = np.random.default_rng(42)
    for l_src in range(n_layers):
        for l_tgt in range(n_layers):
            cos, _, reg = ridge_zero_shot(H_A_c[:, l_src, :], H_A_c[:, l_tgt, :],
                                          H_B_c[:, l_src, :], H_B_c[:, l_tgt, :])
            zs[l_src, l_tgt] = cos.mean()
            pred_a = reg.predict(H_A_c[:, l_src, :])
            fit_a[l_src, l_tgt] = ((pred_a * H_A_c[:, l_tgt, :]).sum(1)
                                   / (np.linalg.norm(pred_a, axis=1)
                                      * np.linalg.norm(H_A_c[:, l_tgt, :], axis=1))).mean()
            perm = rng.permutation(len(idx_A))
            cos_s, _, _ = ridge_zero_shot(H_A_c[:, l_src, :][perm], H_A_c[:, l_tgt, :],
                                          H_B_c[:, l_src, :], H_B_c[:, l_tgt, :])
            shuf[l_src, l_tgt] = cos_s.mean()

    diag = float(np.diag(zs).mean())
    mask = ~np.eye(n_layers, dtype=bool)
    off = float(zs[mask].mean())
    print(f"  {model_name} step {step}: diag mean {diag:.3f} (sanity ~1), "
          f"off-diag mean {off:.3f}, shuffled mean {shuf.mean():.3f}", flush=True)
    return {"zeroshot": zs.tolist(), "fit_A": fit_a.tolist(), "shuffled": shuf.tolist()}


def summarize(mats: dict, n_layers: int, profile_summary: dict | None) -> dict:
    zs = np.asarray(mats["zeroshot"])
    mask = ~np.eye(n_layers, dtype=bool)
    lo_tri = zs[np.tril_indices(n_layers, -1)]
    up_tri = zs[np.triu_indices(n_layers, 1)]
    S = np.asarray(mats["shuffled"])
    summ = {"diag_mean": float(np.diag(zs).mean()),
            "diag_min": float(np.diag(zs).min()),
            "offdiag_mean": float(zs[mask].mean()),
            "early_to_late_mean": float(up_tri.mean()) if len(up_tri) else None,
            "late_to_early_mean": float(lo_tri.mean()) if len(lo_tri) else None,
            "shuffled_mean": float(S.mean()),
            "shuffled_absmax": float(np.abs(S).max())}
    if profile_summary is not None:
        p_off = profile_summary["offdiag_mean"]
        summ["profile_offdiag_mean"] = p_off
        summ["profile_over_direct_offdiag"] = p_off / summ["offdiag_mean"]
        summ["profile_diag_mean"] = profile_summary["diag_mean"]
    return summ


def report(out: dict) -> str:
    def f(x, n=3):
        return f"{x:.{n}f}"

    steps = out["config"]["steps"]
    models = [m for m in out["config"]["models"] if m in out["models"]]
    lines = ["""# Legacy module 2d — direct-ridge L×L reference

This report belongs to the v1 analysis path. Direct-ridge maps use full centered
source representations as input, the same A/B split, alpha=1.0, and seed 42.
They are descriptive references rather than theoretical upper bounds. The v2 paper
uses cross-fitted residual R² to test incremental information and does not infer
such increments from the profile/direct ratios below.

| model | step | direct diag | direct off-diag | direct early→late | direct late→early | profile off-diag | profile/direct | shuffled mean |
|---|---|---|---|---|---|---|---|---|"""]
    for model_name in models:
        for s in steps:
            t = out["summaries"][model_name][str(s)]
            lines.append(f"| {model_name} | {s} | {f(t['diag_mean'])} | "
                         f"{f(t['offdiag_mean'])} | {f(t['early_to_late_mean'])} | "
                         f"{f(t['late_to_early_mean'])} | "
                         f"{f(t['profile_offdiag_mean'])} | "
                         f"{f(t['profile_over_direct_offdiag'], 2)} | "
                         f"{f(t['shuffled_mean'])} |")
    lines.append("")
    ratios = [out["summaries"][m][str(s)]["profile_over_direct_offdiag"]
              for m in models for s in steps]
    d_off = [out["summaries"][m][str(s)]["offdiag_mean"] for m in models for s in steps]
    lines.append("## Findings\n")
    lines.append(
        f"- **Direct-ridge off-diagonal transfer ranges "
        f"{f(min(d_off))}–{f(max(d_off))}**. This is a descriptive cross-layer "
        f"reference, not evidence that every form of residual redundancy has been excluded.")
    lines.append(
        f"- **Profile/direct off-diagonal ratios range {f(min(ratios), 2)}–{f(max(ratios), 2)}**. "
        f"These ratios compare two reconstruction readouts but do not measure "
        f"held-out residual increments; v2 addresses that question separately.")
    lines.append(
        f"- Shuffled control mean ≈ 0 everywhere (range "
        f"{f(min(out['summaries'][m][str(s)]['shuffled_mean'] for m in models for s in steps))}…"
        f"{f(max(out['summaries'][m][str(s)]['shuffled_mean'] for m in models for s in steps))}); "
        f"direct diagonal (self-map) ≈ 1 as required by sanity.")
    lines.append("""

## Reading guide

- Each matrix cell (l, l') = mean centered zero-shot cos of split-B concepts at
  layer l' reconstructed from the FULL representation at layer l (no profile
  bottleneck). Compare against the m2d profile matrix in
  `module2_crosslayer.{json,md}`.
- `profile/direct` = off-diagonal mean of the m2d profile matrix divided by the
  off-diagonal direct-ridge mean. It is a descriptive ratio only. Incremental
  information requires the cross-fitted residual analysis in `v2_crosslayer.py`.
""")
    return "\n".join(lines)


def main() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    profile = json.loads((RESULTS / "module2_crosslayer.json").read_text())
    out: dict = {"config": {"steps": BATTERY_STEPS, "models": MODELS, "alpha": ALPHA,
                            "seed": 42,
                            "n_A": len(vocab["concepts"]["split_A"]),
                            "n_B": len(vocab["concepts"]["split_B"]),
                            "input": "full d-dim centered representation (no profile bottleneck)",
                            "centering": "per-checkpoint concept mean (400 concepts)",
                            "baseline_for": "module2_crosslayer.json (profile transfer)"},
                 "models": {}, "summaries": {}}
    for model_name in MODELS:
        out["models"][model_name] = {}
        out["summaries"][model_name] = {}
        for step in BATTERY_STEPS:
            mats = direct_matrices(model_name, step, vocab)
            out["models"][model_name][str(step)] = mats
            out["summaries"][model_name][str(step)] = summarize(
                mats, len(mats["zeroshot"]),
                profile["summaries"][model_name][str(step)])
    (RESULTS / "module2_crosslayer_direct.json").write_text(json.dumps(out, indent=1))
    print("saved -> results/04_crosslayer/module2_crosslayer_direct.json", flush=True)
    (RESULTS / "module2_crosslayer_direct.md").write_text(report(out))
    print("saved -> results/04_crosslayer/module2_crosslayer_direct.md", flush=True)


if __name__ == "__main__":
    main()
