"""Post-hoc late-training reanalysis from cached representations.

Recomputes the frozen module-2 and T1 metrics at all 18 checkpoints, validates
against the frozen JSON artifacts to <1e-6, and only then reports the
64000 -> 143000 contrasts. No model loading or representation extraction.

Run: env/bin/python -m src.m2_late_followup
Outputs: results/02_training_dynamics/module2_late_followup.{json,md}
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

from src.m1_recon import ALPHA, profiles, ridge_zero_shot, take
from src.m2_dynamics import STEPS
from src.m2_stats import (
    BOOT_SEED,
    CI_HI,
    CI_LO,
    N_BOOT,
    TOL,
    paired_contrast,
    recompute_checkpoint,
    validate,
)
from src.m2e_robustness import participation_ratio
from src.t1_compositionality import cos, fold_score, load_union_reps, unit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "02_training_dynamics"
ROBUSTNESS_RESULTS = ROOT / "results" / "03_robustness_and_mechanism"
COMPOSITION_RESULTS = ROOT / "results" / "05_compositionality"

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]
T1_MODELS = ["pythia-70m", "pythia-160m"]
LATE_STEPS = (64000, 143000)
FROZEN_SOURCES = {
    "module2_metrics.json": RESULTS / "module2_metrics.json",
    "module2_stats.json": RESULTS / "module2_stats.json",
    "module2_compositionality.json": COMPOSITION_RESULTS / "module2_compositionality.json",
    "module2_robustness.json": ROBUSTNESS_RESULTS / "module2_robustness.json",
    "module2_410m.json": RESULTS / "module2_410m.json",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: sha256(path) for name, path in FROZEN_SOURCES.items()}


def row_cosines(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return (pred * true).sum(1) / (
        np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1)
    )


def recompute_final_aux(model: str, step: int, vocab: dict) -> dict:
    concepts = vocab["concepts"]
    all_concepts = concepts["all"]
    a_words, b_words = concepts["split_A"], concepts["split_B"]
    idx_a = [all_concepts.index(w) for w in a_words]
    idx_b = [all_concepts.index(w) for w in b_words]
    probes = vocab["probes"]["mixed"]

    z = np.load(REPS / f"module2_{model}_step{step}.npz")
    reps, words = z["reps"], [str(w) for w in z["words"]]
    h_all = take(reps, words, all_concepts)
    h_a = take(reps, words, a_words)
    h_b = take(reps, words, b_words)
    p_mix = take(reps, words, probes)
    mu = h_all.mean(axis=0)
    h_c = h_all - mu[None]
    h_a_c, h_b_c = h_a - mu[None], h_b - mu[None]
    phi = profiles(h_c, p_mix - mu[None])

    _, _, reg = ridge_zero_shot(
        phi[-1][idx_a], h_a_c[:, -1, :], phi[-1][idx_b], h_b_c[:, -1, :]
    )
    pred_a = reg.predict(phi[-1][idx_a])
    fit_a = row_cosines(pred_a, h_a_c[:, -1, :])
    pr = [participation_ratio(h_c[:, layer, :]) for layer in range(reps.shape[1])]
    return {"fit_A_per_concept": fit_a, "effective_rank_per_layer": pr}


def validate_aux(rec: dict, aux: dict, robustness: dict) -> dict:
    report = {"tolerance": TOL, "models": {}}
    worst_fit, worst_rank = 0.0, 0.0
    for model in MODELS:
        model_report = {}
        for step in STEPS:
            fit_diff = abs(
                float(aux[model][step]["fit_A_per_concept"].mean())
                - rec[model][step]["fit_A_per_layer"][-1]
            )
            rank_ref = np.asarray(
                robustness["q3_effective_rank"][model]["per_layer_pr"][str(step)],
                dtype=float,
            )
            rank_got = np.asarray(aux[model][step]["effective_rank_per_layer"])
            rank_diff = float(np.abs(rank_got - rank_ref).max())
            worst_fit = max(worst_fit, fit_diff)
            worst_rank = max(worst_rank, rank_diff)
            model_report[str(step)] = {
                "fit_A_per_concept_mean": fit_diff,
                "effective_rank_per_layer": rank_diff,
            }
        report["models"][model] = model_report
    report["fit_A_max_abs_diff"] = worst_fit
    report["effective_rank_max_abs_diff"] = worst_rank
    report["max_abs_diff"] = max(worst_fit, worst_rank)
    report["passed"] = bool(report["max_abs_diff"] < TOL)
    if not report["passed"]:
        raise AssertionError(
            f"Auxiliary validation failed: max abs diff {report['max_abs_diff']:.3e}"
        )
    print(
        f"fit_A/rank validation PASSED: max abs diff {report['max_abs_diff']:.3e}",
        flush=True,
    )
    return report


def fold_per_chain(
    H: np.ndarray, ch: np.ndarray, est_idx: list[int], eval_idx: list[int]
) -> dict[str, np.ndarray]:
    lo, mid, top = ch[..., 0], ch[..., 1], ch[..., 2]
    d1 = unit(H[mid[est_idx]] - H[lo[est_idx]]).mean(axis=0)
    d2 = unit(H[top[est_idx]] - H[mid[est_idx]]).mean(axis=0)
    u12 = unit(H[top[eval_idx]] - H[lo[eval_idx]])
    return {
        "composition": cos(d1 + d2, u12),
        "baseline_d1": cos(d1, u12),
        "baseline_d2": cos(d2, u12),
    }


def recompute_t1_checkpoint(model: str, step: int, chains_d: dict) -> dict:
    chains, folds = chains_d["chains"], chains_d["folds"]
    reps, words = load_union_reps(model, step)
    ch = np.array(
        [[words.index(c["low"]), words.index(c["mid"]), words.index(c["top"])]
         for c in chains]
    )
    rng = np.random.default_rng(42)
    per_layer = []
    final_per_chain = None
    for layer in range(reps.shape[1]):
        H = reps[:, layer, :]
        s01 = fold_score(H, ch, folds["fold0"], folds["fold1"], rng)
        s10 = fold_score(H, ch, folds["fold1"], folds["fold0"], rng)
        per_layer.append({
            "comp": (s01["comp"] + s10["comp"]) / 2,
            "base_d1": (s01["base_d1"] + s10["base_d1"]) / 2,
            "base_d2": (s01["base_d2"] + s10["base_d2"]) / 2,
            "random": (s01["random"] + s10["random"]) / 2,
            "comp_per_chain": s01["comp_per_chain"] + s10["comp_per_chain"],
        })
        if layer == reps.shape[1] - 1:
            p01 = fold_per_chain(H, ch, folds["fold0"], folds["fold1"])
            p10 = fold_per_chain(H, ch, folds["fold1"], folds["fold0"])
            final_per_chain = {
                key: np.concatenate([p01[key], p10[key]])
                for key in ("composition", "baseline_d1", "baseline_d2")
            }
            replay_diff = float(np.abs(
                final_per_chain["composition"]
                - np.asarray(per_layer[-1]["comp_per_chain"])
            ).max())
            if replay_diff >= TOL:
                raise AssertionError(f"T1 per-chain replay failed: {replay_diff:.3e}")
    return {
        "per_layer": per_layer,
        "per_chain": final_per_chain,
        "chain_ids": folds["fold1"] + folds["fold0"],
    }


def validate_t1(t1_rec: dict, frozen: dict) -> dict:
    report = {"tolerance": TOL, "models": {}}
    worst = 0.0
    for model in T1_MODELS:
        model_report = {}
        for step in STEPS:
            got = t1_rec[model][step]["per_layer"]
            ref = frozen["models"][model][str(step)]["per_layer"]
            arrays = ("comp", "base_d1", "base_d2", "random")
            diffs = {
                key: float(np.abs(
                    np.asarray([row[key] for row in got])
                    - np.asarray([row[key] for row in ref])
                ).max())
                for key in arrays
            }
            diffs["comp_per_chain_final"] = float(np.abs(
                t1_rec[model][step]["per_chain"]["composition"]
                - np.asarray(ref[-1]["comp_per_chain"])
            ).max())
            worst = max(worst, *diffs.values())
            model_report[str(step)] = diffs
        report["models"][model] = model_report
    report["max_abs_diff"] = worst
    report["passed"] = bool(worst < TOL)
    if not report["passed"]:
        raise AssertionError(f"T1 validation failed: max abs diff {worst:.3e}")
    print(f"T1 validation PASSED: max abs diff {worst:.3e}", flush=True)
    return report


def distribution_summary(observed: float, boot: np.ndarray) -> dict:
    lo, hi = np.percentile(boot, [CI_LO, CI_HI])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {
        "mean_diff": float(observed),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": min(p, 1.0),
    }


def ratio_contrast(
    det64: np.ndarray,
    det143: np.ndarray,
    fit64: np.ndarray,
    fit143: np.ndarray,
) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    idx_b = rng.integers(0, len(det64), size=(N_BOOT, len(det64)))
    idx_a = rng.integers(0, len(fit64), size=(N_BOOT, len(fit64)))
    ratio64 = det64[idx_b].mean(1) / fit64[idx_a].mean(1)
    ratio143 = det143[idx_b].mean(1) / fit143[idx_a].mean(1)
    observed = det143.mean() / fit143.mean() - det64.mean() / fit64.mean()
    return distribution_summary(observed, ratio143 - ratio64)


def additive_gain_contrast(values64: dict, values143: dict) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    n = len(values64["composition"])
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = {}
    for tag, values in (("64", values64), ("143", values143)):
        comp = values["composition"][idx].mean(1)
        b1 = values["baseline_d1"][idx].mean(1)
        b2 = values["baseline_d2"][idx].mean(1)
        boot[tag] = comp - np.maximum(b1, b2)
    observed = gain(values143) - gain(values64)
    return distribution_summary(observed, boot["143"] - boot["64"])


def gain(values: dict) -> float:
    return float(
        values["composition"].mean()
        - max(values["baseline_d1"].mean(), values["baseline_d2"].mean())
    )


def trajectory_row(per_chain: dict, final_layer: dict) -> dict:
    strongest = max(final_layer["base_d1"], final_layer["base_d2"])
    return {
        "composition": float(final_layer["comp"]),
        "baseline_d1": float(final_layer["base_d1"]),
        "baseline_d2": float(final_layer["base_d2"]),
        "strongest_baseline": "d1" if final_layer["base_d1"] >= final_layer["base_d2"] else "d2",
        "strongest_baseline_value": float(strongest),
        "additive_gain": float(final_layer["comp"] - strongest),
        "random": float(final_layer["random"]),
        "per_chain": {key: value.tolist() for key, value in per_chain.items()},
    }


def fmt_p(p: float) -> str:
    return "<2e-4" if p == 0 else f"={p:.4f}"


def fmt_contrast(c: dict) -> str:
    return (
        f"{c['mean_diff']:+.4f} [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]"
        f"; p{fmt_p(c['p_two_sided'])}"
    )


def make_report(out: dict) -> str:
    lines = [
        "# Module 2 late-training follow-up (post-hoc exploratory)",
        "",
        "Independent cached-data reanalysis of steps 64000 -> 143000. No new model "
        "forward passes or representation extraction were performed. All 18 old "
        "checkpoints were replayed before any late contrast was computed.",
        "",
        "## Validation gates",
        "",
        "| metric family | max abs diff vs frozen artifacts | gate |",
        "|---|---:|---|",
        f"| determinacy / shuffle / fit_A / highfreq50, all layers | {out['validation']['metrics']['max_abs_diff']:.3e} | {'PASS' if out['validation']['metrics']['passed'] else 'FAIL'} |",
        f"| per-concept fit_A means + effective rank | {out['validation']['fit_A_and_rank']['max_abs_diff']:.3e} | {'PASS' if out['validation']['fit_A_and_rank']['passed'] else 'FAIL'} |",
        f"| T1 raw / both baselines / random / per-chain values | {out['validation']['compositionality']['max_abs_diff']:.3e} | {'PASS' if out['validation']['compositionality']['passed'] else 'FAIL'} |",
        f"| **overall** | **{out['validation']['max_abs_diff']:.3e}** | **{'PASS' if out['validation']['passed'] else 'FAIL'}** |",
        "",
        f"Tolerance: <{TOL:.0e}. Frozen source SHA-256 values are stored in the JSON; "
        f"before/after comparison unchanged: **{out['validation']['frozen_sources_unchanged']}**.",
        "",
        "## Determinacy, fit_A, universality ratio, and effective rank",
        "",
        "| model | step | determinacy | fit_A | determinacy/fit_A | effective rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        late = out["models"][model]["late_followup"]
        for step in LATE_STEPS:
            row = late["endpoints"][str(step)]
            lines.append(
                f"| {model} | {step} | {row['determinacy']:.6f} | {row['fit_A']:.6f} "
                f"| {row['universality_ratio']:.6f} | {row['effective_rank']:.6f} |"
            )
    lines += [
        "",
        "Contrasts are 143000 minus 64000. Determinacy and fit_A use paired "
        "concept bootstrap; the ratio bootstrap pairs each split across checkpoints.",
        "",
        "| model | determinacy diff [95% CI]; p | fit_A diff [95% CI]; p | ratio diff [95% CI]; p | rank absolute / relative change |",
        "|---|---|---|---|---|",
    ]
    for model in MODELS:
        c = out["models"][model]["late_followup"]["contrast_143000_minus_64000"]
        rank = c["effective_rank"]
        lines.append(
            f"| {model} | {fmt_contrast(c['determinacy'])} | {fmt_contrast(c['fit_A'])} "
            f"| {fmt_contrast(c['universality_ratio'])} | {rank['absolute_change']:+.6f} / {rank['relative_change']:+.2%} |"
        )
    lines += [
        "",
        "## T1 compositionality: complete 18-checkpoint trajectories",
        "",
        "Additive gain = composition - max(single-level baseline means), not the "
        "mean of a per-chain maximum.",
        "",
        "| model | step | raw composition | baseline d1 | baseline d2 | additive gain | random |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in T1_MODELS:
        trajectory = out["compositionality"]["models"][model]["trajectory"]
        for step in STEPS:
            row = trajectory[str(step)]
            lines.append(
                f"| {model} | {step} | {row['composition']:.6f} | {row['baseline_d1']:.6f} "
                f"| {row['baseline_d2']:.6f} | {row['additive_gain']:.6f} | {row['random']:.6f} |"
            )
    lines += [
        "",
        "### T1 late contrasts (143000 minus 64000)",
        "",
        "| model | raw composition | baseline d1 | baseline d2 | additive gain |",
        "|---|---|---|---|---|",
    ]
    for model in T1_MODELS:
        c = out["compositionality"]["models"][model]["late_followup"][
            "contrast_143000_minus_64000"
        ]
        lines.append(
            f"| {model} | {fmt_contrast(c['composition'])} | {fmt_contrast(c['baseline_d1'])} "
            f"| {fmt_contrast(c['baseline_d2'])} | {fmt_contrast(c['additive_gain'])} |"
        )
    cfg = out["config"]
    lines += [
        "",
        "## Scope and reproducibility",
        "",
        f"- Analysis status: **{cfg['analysis_status']}**; seed {cfg['seed']}; "
        f"{cfg['n_boot']} bootstrap resamples; 95% percentile intervals.",
        "- Determinacy resamples the 91 held-out B concepts; fit_A resamples the "
        "309 A concepts; T1 resamples the 262 evaluation chains. Resampling is "
        "paired across the two checkpoints.",
        "- Intervals cover concept/chain sampling only. They do not cover training-seed "
        "variation, checkpoint-selection uncertainty, or post-143000 extrapolation.",
        "- The 64000–143000 interval has no intermediate checkpoints. These results "
        "establish endpoint differences within the observed trajectory, not an "
        "asymptotic plateau or a stable final state.",
        "- Full per-concept and per-chain values, all 18-point T1 trajectories, "
        "configuration, validation details, and frozen-source hashes are in "
        "`results/02_training_dynamics/module2_late_followup.json`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    hashes_before = source_hashes()
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    metrics_json = json.loads((RESULTS / "module2_metrics.json").read_text())
    robustness = json.loads((ROBUSTNESS_RESULTS / "module2_robustness.json").read_text())
    t1_frozen = json.loads((COMPOSITION_RESULTS / "module2_compositionality.json").read_text())
    chains_d = json.loads((DATA / "t1_chains.json").read_text())

    rec, aux = {}, {}
    for model in MODELS:
        rec[model], aux[model] = {}, {}
        for step in STEPS:
            rec[model][step] = recompute_checkpoint(model, step, vocab)
            aux[model][step] = recompute_final_aux(model, step, vocab)
        print(f"recomputed main metrics + rank: {model}", flush=True)
    validation_metrics = validate(rec, metrics_json)
    validation_aux = validate_aux(rec, aux, robustness)

    t1_rec = {}
    for model in T1_MODELS:
        t1_rec[model] = {}
        for step in STEPS:
            t1_rec[model][step] = recompute_t1_checkpoint(model, step, chains_d)
        print(f"recomputed T1: {model}", flush=True)
    validation_t1 = validate_t1(t1_rec, t1_frozen)

    models_out = {}
    for model in MODELS:
        b_words = rec[model][STEPS[0]]["B_words"]
        per_concept = {}
        for step in STEPS:
            det = rec[model][step]["cos_per_layer"][-1]
            fit = aux[model][step]["fit_A_per_concept"]
            per_concept[str(step)] = {
                "determinacy_B": det.tolist(),
                "determinacy_mean": float(det.mean()),
                "fit_A_per_concept": fit.tolist(),
                "fit_A_mean": float(fit.mean()),
                "universality_ratio": float(det.mean() / fit.mean()),
                "effective_rank_per_layer": aux[model][step]["effective_rank_per_layer"],
            }
        endpoints = {
            str(step): {
                key: per_concept[str(step)][key]
                for key in ("determinacy_mean", "fit_A_mean", "universality_ratio")
            }
            for step in LATE_STEPS
        }
        for step in LATE_STEPS:
            endpoints[str(step)]["determinacy"] = endpoints[str(step)].pop("determinacy_mean")
            endpoints[str(step)]["fit_A"] = endpoints[str(step)].pop("fit_A_mean")
            endpoints[str(step)]["effective_rank"] = per_concept[str(step)][
                "effective_rank_per_layer"
            ][-1]
        det64 = rec[model][64000]["cos_per_layer"][-1]
        det143 = rec[model][143000]["cos_per_layer"][-1]
        fit64 = aux[model][64000]["fit_A_per_concept"]
        fit143 = aux[model][143000]["fit_A_per_concept"]
        rank64 = endpoints["64000"]["effective_rank"]
        rank143 = endpoints["143000"]["effective_rank"]
        contrast = {
            "determinacy": paired_contrast(det143, det64, np.random.default_rng(BOOT_SEED)),
            "fit_A": paired_contrast(fit143, fit64, np.random.default_rng(BOOT_SEED)),
            "universality_ratio": ratio_contrast(det64, det143, fit64, fit143),
            "effective_rank": {
                "absolute_change": float(rank143 - rank64),
                "relative_change": float((rank143 - rank64) / rank64),
            },
        }
        models_out[model] = {
            "A_words": vocab["concepts"]["split_A"],
            "B_words": b_words,
            "per_concept": per_concept,
            "late_followup": {
                "endpoints": endpoints,
                "contrast_143000_minus_64000": contrast,
            },
        }

    comp_models = {}
    chain_ids = t1_rec[T1_MODELS[0]][STEPS[0]]["chain_ids"]
    for model in T1_MODELS:
        trajectory = {
            str(step): trajectory_row(
                t1_rec[model][step]["per_chain"],
                t1_rec[model][step]["per_layer"][-1],
            )
            for step in STEPS
        }
        values64 = t1_rec[model][64000]["per_chain"]
        values143 = t1_rec[model][143000]["per_chain"]
        contrast = {
            key: paired_contrast(
                values143[key], values64[key], np.random.default_rng(BOOT_SEED)
            )
            for key in ("composition", "baseline_d1", "baseline_d2")
        }
        contrast["additive_gain"] = additive_gain_contrast(values64, values143)
        comp_models[model] = {
            "trajectory": trajectory,
            "late_followup": {
                "endpoints": {str(step): {
                    key: value for key, value in trajectory[str(step)].items()
                    if key != "per_chain"
                } for step in LATE_STEPS},
                "contrast_143000_minus_64000": contrast,
            },
        }

    overall_max = max(
        validation_metrics["max_abs_diff"],
        validation_aux["max_abs_diff"],
        validation_t1["max_abs_diff"],
    )
    validation = {
        "tolerance": TOL,
        "metrics": validation_metrics,
        "fit_A_and_rank": validation_aux,
        "compositionality": validation_t1,
        "max_abs_diff": overall_max,
        "passed": bool(overall_max < TOL),
        "frozen_sources_unchanged": hashes_before == source_hashes(),
        "sha256_before": hashes_before,
        "sha256_after": source_hashes(),
    }
    if not validation["passed"] or not validation["frozen_sources_unchanged"]:
        raise AssertionError("Validation or frozen-artifact protection failed")

    out = {
        "config": {
            "created": str(date.today()),
            "analysis_status": "post_hoc exploratory",
            "steps": STEPS,
            "late_steps": list(LATE_STEPS),
            "models": MODELS,
            "t1_models": T1_MODELS,
            "alpha": ALPHA,
            "seed": BOOT_SEED,
            "n_boot": N_BOOT,
            "ci_percentiles": [CI_LO, CI_HI],
            "n_A": len(vocab["concepts"]["split_A"]),
            "n_B": len(vocab["concepts"]["split_B"]),
            "n_chains": len(chains_d["chains"]),
            "new_representation_extraction": False,
            "uncertainty_scope": "concept/chain sampling only; no training-seed variation",
            "additive_gain_definition": "composition mean - max(baseline_d1 mean, baseline_d2 mean)",
        },
        "validation": validation,
        "models": models_out,
        "compositionality": {"chain_ids": chain_ids, "models": comp_models},
    }
    json_path = RESULTS / "module2_late_followup.json"
    md_path = RESULTS / "module2_late_followup.md"
    json_path.write_text(json.dumps(out, indent=1, default=lambda o: float(o)))
    md_path.write_text(make_report(out))
    print(f"saved -> {json_path}", flush=True)
    print(f"saved -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
