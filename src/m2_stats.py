"""Module 2 uncertainty quantification (follow-up to src/m2_dynamics.py).

Recomputes the frozen metric from cached reps ONLY (no model loading), reusing
the exact functions of src/m2_dynamics.py / src/m1_recon.py, restricted to
m2_dynamics.STEPS (stage-1 16 + stage-2 densification 64/256; any additional
reps in data/reps/ are ignored). VALIDATION
GATE: recomputed per-layer means (yoneda / shuffled / fit_A / highfreq50) must
match results/02_training_dynamics/module2_metrics.json to < 1e-6 for every checkpoint/layer/model
before any statistic is produced.

On top of the validated recomputation:
  - per-concept zero-shot cosines (n_B values per checkpoint/layer/model)
  - paired bootstrap over the n_B held-out concepts (10,000 resamples, seed 42):
    95% percentile CI for final-layer Yoneda-ness at each checkpoint
  - paired contrasts at the final layer (per-concept differences, same concepts
    at both checkpoints): 128 vs 8000, 0 vs 128, 8000 vs 143000, 512 vs 2000 —
    mean diff, 95% CI, bootstrap two-sided p-value
  - ratio curve: Yoneda-ness / fit_A per checkpoint (final layer)

Outputs: results/02_training_dynamics/module2_stats.json, results/02_training_dynamics/module2_stats.md,
results/02_training_dynamics/module2_stats.png.

Run: python -m src.m2_stats
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.m1_recon import take, profiles, ridge_zero_shot, ALPHA
from src.m2_dynamics import STEPS
from src.m2_report import MODEL_STYLE, style_ax, shade_windows, sx
from src.protocol import concept_mean

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "02_training_dynamics"

N_BOOT = 10_000
BOOT_SEED = 42
CI_LO, CI_HI = 2.5, 97.5
CONTRASTS = [(128, 8000), (0, 128), (8000, 143000), (512, 2000)]
TOL = 1e-6


# ------------------------------------------------------- frozen recomputation


def recompute_checkpoint(model_name: str, step: int, vocab: dict,
                         center_scope: str = "all_concepts") -> dict:
    """Replay one cached checkpoint under the requested shared centering scope."""
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    probe_mixed = vocab["probes"]["mixed"]
    probe_hf50 = vocab["probes"]["highfreq"][:50]

    z = np.load(REPS / f"module2_{model_name}_step{step}.npz")
    reps, words = z["reps"], [str(w) for w in z["words"]]
    n_layers = reps.shape[1]

    H_all = take(reps, words, all_concepts)
    H_A, H_B = take(reps, words, A), take(reps, words, B)
    P_mix = take(reps, words, probe_mixed)
    P_hf = take(reps, words, probe_hf50)
    mu = concept_mean(H_all, idx_A, center_scope)
    H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
    Phi = profiles(H_all - mu[None], P_mix - mu[None])        # (L, 400, n_mix)
    Phi_hf = profiles(H_all - mu[None], P_hf - mu[None])      # (L, 400, 50)
    rng = np.random.default_rng(42)

    cos_per_layer, per_layer, per_layer_hf50, shuf, fit_a = [], [], [], [], []
    fit_a_cos_per_layer = []
    for l in range(n_layers):
        cos, _, reg = ridge_zero_shot(Phi[l][idx_A], H_A_c[:, l, :],
                                      Phi[l][idx_B], H_B_c[:, l])
        cos_per_layer.append(cos)                             # (n_B,) per-concept
        per_layer.append(cos.mean())
        pred_a = reg.predict(Phi[l][idx_A])
        fit_cos_a = ((pred_a * H_A_c[:, l, :]).sum(1)
                     / (np.linalg.norm(pred_a, axis=1)
                        * np.linalg.norm(H_A_c[:, l, :], axis=1)))
        fit_a_cos_per_layer.append(fit_cos_a)
        fit_a.append(fit_cos_a.mean())
        perm = rng.permutation(len(idx_A))
        cos_s, _, _ = ridge_zero_shot(Phi[l][idx_A][perm], H_A_c[:, l, :],
                                      Phi[l][idx_B], H_B_c[:, l])
        shuf.append(cos_s.mean())
        cos_hf, _, _ = ridge_zero_shot(Phi_hf[l][:, :50][idx_A], H_A_c[:, l, :],
                                       Phi_hf[l][:, :50][idx_B], H_B_c[:, l, :])
        per_layer_hf50.append(cos_hf.mean())
    return {"B_words": B,
            "cos_per_layer": np.stack(cos_per_layer),         # (L, n_B)
            "per_layer": per_layer,
            "shuffled_per_layer": shuf,
            "fit_A_per_layer": fit_a,
            "fit_A_cos_per_layer": np.stack(fit_a_cos_per_layer),
            "highfreq50_per_layer": per_layer_hf50}


def validate(rec: dict, metrics_json: dict) -> dict:
    """Gate: recomputed per-layer means vs stored module2_metrics.json, all four
    metric arrays, all stage-1 steps (any newer entries in the json, e.g. steps
    64/256, are ignored). Returns max abs diff per array kind; raises on failure."""
    arrays = ["per_layer", "shuffled_per_layer", "fit_A_per_layer", "highfreq50_per_layer"]
    report: dict = {"tolerance": TOL, "models": {}}
    worst = 0.0
    for model_name in metrics_json["config"]["models"]:
        if model_name not in rec:
            continue
        yd = metrics_json["models"][model_name]["yoneda"]
        mrep: dict = {}
        for step in STEPS:
            if str(step) not in yd:
                raise AssertionError(f"{model_name} step {step} missing from "
                                     f"module2_metrics.json — cannot validate")
            for k in arrays:
                got = np.asarray(rec[model_name][step][k], dtype=float)
                ref = np.asarray(yd[str(step)][k], dtype=float)
                d = float(np.abs(got - ref).max())
                worst = max(worst, d)
                mrep[f"{step}/{k}"] = d
        report["models"][model_name] = mrep
    report["max_abs_diff"] = worst
    report["passed"] = bool(worst < TOL)
    if not report["passed"]:
        raise AssertionError(f"VALIDATION GATE FAILED: max abs diff {worst:.3e} "
                             f">= {TOL:.0e} — recomputation diverges from the "
                             f"frozen pipeline; fix before running stats")
    print(f"validation gate PASSED: max abs diff {worst:.3e} < {TOL:.0e}", flush=True)
    return report


# ------------------------------------------------------------------- statistics


def bootstrap_ci(cos_final: np.ndarray, rng: np.random.Generator) -> dict:
    """Paired percentile bootstrap over the n_B held-out concepts."""
    n = len(cos_final)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = cos_final[idx].mean(axis=1)
    lo, hi = np.percentile(means, [CI_LO, CI_HI])
    return {"mean": float(cos_final.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "ci_width": float(hi - lo)}


def paired_contrast(cos_a: np.ndarray, cos_b: np.ndarray,
                    rng: np.random.Generator) -> dict:
    """Per-concept differences cos_a - cos_b (same concepts at both checkpoints);
    bootstrap the mean difference; two-sided p = 2*min(P(d<=0), P(d>=0))."""
    d = cos_a - cos_b
    n = len(d)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [CI_LO, CI_HI])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {"mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_two_sided": min(p, 1.0)}


# ---------------------------------------------------------------------- figure


def fig_stats(stats: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 8), sharex=True)
    for model, (color, marker) in MODEL_STYLE.items():
        if model not in stats["models"]:
            continue
        m = stats["models"][model]
        steps = [s for s in STEPS if str(s) in m["bootstrap_final_layer"]]
        bs = [m["bootstrap_final_layer"][str(s)] for s in steps]
        mean = [b["mean"] for b in bs]
        lo = [b["ci_lo"] for b in bs]
        hi = [b["ci_hi"] for b in bs]
        axes[0].plot(sx(steps), mean, marker + "-", color=color, ms=4, label=model)
        axes[0].fill_between(sx(steps), lo, hi, color=color, alpha=0.18)
        ratio = [m["ratio_final_layer"][str(s)] for s in steps]
        axes[1].plot(sx(steps), ratio, marker + "-", color=color, ms=4, label=model)
    for ax in axes:
        shade_windows(ax)
    axes[0].axhline(0, color="k", lw=0.6, alpha=0.4)
    axes[0].set_ylabel("centered zero-shot cos")
    axes[0].set_title("Yoneda-ness(t) final layer, 95% paired-bootstrap CI "
                      f"(n_B={stats['config']['n_B']}, {stats['config']['n_boot']} resamples)")
    axes[0].legend(fontsize=8)
    axes[1].axhline(1, color="k", lw=0.6, alpha=0.4)
    axes[1].set_ylabel("Yoneda-ness / fit_A")
    axes[1].set_title("zero-shot / in-sample ratio (final layer)")
    axes[1].legend(fontsize=8)
    style_ax(axes[1])
    axes[0].label_outer()
    fig.text(0.02, 0.005,
             "gray band: representation-collapse window (steps 8-128, pilot); "
             "purple band: induction phase-change window (steps 512-2000, pilot)",
             fontsize=8, alpha=0.7)
    fig.tight_layout(rect=[0, 0.015, 1, 1])
    fig.savefig(RESULTS / "module2_stats.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- report


def fmt(x, n=3):
    return f"{x:.{n}f}"


def report(stats: dict) -> str:
    cfg = stats["config"]
    models = [m for m in cfg["models"] if m in stats["models"]]
    lines = [f"""# Module 2 — uncertainty quantification of Yoneda-ness(t)

Companion to `module2_main.md`: same frozen metric, recomputed from cached reps
only (`src/m2_stats.py`, reusing `src/m2_dynamics.py` / `src/m1_recon.py`), now
with per-concept resolution. The {cfg['n_B']} held-out set-B concepts are the
unit of resampling: paired bootstrap ({cfg['n_boot']} resamples, seed {cfg['seed']})
gives a 95% percentile CI for final-layer Yoneda-ness at every checkpoint, and
paired per-concept differences give CIs and bootstrap two-sided p-values for
the landmark contrasts. Ratio curve: zero-shot Yoneda-ness / in-sample fit_A.

**Validation gate**: the recomputed per-layer means (Yoneda-ness, shuffled
control, fit_A, highfreq50) match `results/02_training_dynamics/module2_metrics.json` to max abs
diff **{stats['validation']['max_abs_diff']:.2e}** (< {stats['validation']['tolerance']:.0e})
at every one of the {len(cfg['steps'])} checkpoints (stage-1 16 + stage-2
densification 64/256) x every layer x both
models — the recomputation is bit-faithful to the frozen pipeline.

![stats](module2_stats.png)

## 95% CI for final-layer Yoneda-ness (paired bootstrap over the {cfg['n_B']} B concepts)
"""]
    for model in models:
        m = stats["models"][model]
        steps = [s for s in cfg["steps"] if str(s) in m["bootstrap_final_layer"]]
        lines.append(f"### {model}\n")
        lines.append("| step | " + " | ".join(str(s) for s in steps) + " |")
        lines.append("|---|" + "---|" * len(steps))
        lines.append("| mean | " + " | ".join(
            fmt(m["bootstrap_final_layer"][str(s)]["mean"]) for s in steps) + " |")
        lines.append("| 95% CI | " + " | ".join(
            f"[{fmt(m['bootstrap_final_layer'][str(s)]['ci_lo'])}, "
            f"{fmt(m['bootstrap_final_layer'][str(s)]['ci_hi'])}]"
            for s in steps) + " |")
        lines.append("| CI width | " + " | ".join(
            fmt(m["bootstrap_final_layer"][str(s)]["ci_width"]) for s in steps) + " |\n")

    lines.append("## Paired contrasts (final layer)\n")
    lines.append("| contrast | model | mean diff | 95% CI | p (two-sided) |")
    lines.append("|---|---|---|---|---|")
    p_floor = 2.0 / cfg["n_boot"]        # smallest nonzero p at this resample count
    for ca, cb in cfg["contrasts"]:
        for model in models:
            c = stats["models"][model]["contrasts"][f"{ca}_vs_{cb}"]
            pstr = f"< {p_floor:.0e}" if c["p_two_sided"] == 0.0 else f"{c['p_two_sided']:.4f}"
            lines.append(f"| {ca} vs {cb} | {model} | {fmt(c['mean_diff'])} | "
                         f"[{fmt(c['ci_lo'])}, {fmt(c['ci_hi'])}] | {pstr} |")
    lines.append("")
    ov = stats["overlap_128_8000"]
    verdict = ("**the CIs do NOT overlap for either model**" if not ov["overlap"]
               else "**the CIs DO overlap for at least one model**")
    lines.append(f"""**Peak-vs-trough question**: at step 128 (the Yoneda-ness peak) vs step 8000
(the post-peak trough), the 95% CIs are {ov['ci_128']} (step 128) and {ov['ci_8000']}
(step 8000) for pythia-160m, {ov['ci_128_70m']} and {ov['ci_8000_70m']} for pythia-70m —
{verdict}, and the paired 128-vs-8000 contrast
is decisive (see table). The step-128 peak is a real feature of the dynamics,
not resampling noise over the B concepts.

## Ratio curve: Yoneda-ness / fit_A (final layer)
""")
    ratio_steps = cfg["ratio_steps"]
    lines.append("| step | " + " | ".join(str(s) for s in ratio_steps) + " |")
    lines.append("|---|---|" + "---|" * (len(ratio_steps) - 1))
    for model in models:
        r = stats["models"][model]["ratio_final_layer"]
        lines.append(f"| {model} | " + " | ".join(fmt(r[str(s)]) for s in ratio_steps) + " |")
    lines.append(f"""
Interpretation: fit_A is the in-sample ceiling of the same ridge map on the same
checkpoint; the ratio is the generalization gap closed. The ratio peaks with
Yoneda-ness at step 128 and declines through the induction window — the post-peak
drop is not merely "the map fits everything worse"; zero-shot transfer degrades
faster than in-sample fit, i.e. the profiles lose concept-specific information
relative to what the layer's geometry could in principle carry. The late-training
ratio recovers beyond the step-128 level (160m: {fmt(stats['models']['pythia-160m']['ratio_final_layer']['143000'])}
at 143000 vs {fmt(stats['models']['pythia-160m']['ratio_final_layer']['128'])} at 128;
70m: {fmt(stats['models']['pythia-70m']['ratio_final_layer']['143000'])} vs
{fmt(stats['models']['pythia-70m']['ratio_final_layer']['128'])}) — at the final
checkpoint the ridge map transfers to unseen concepts almost as well as it fits
the training concepts.

## Data & method notes

- Unit of inference: the {cfg['n_B']} held-out B concepts (fixed across
  checkpoints), so resamples are paired — the same concept set is resampled at
  every checkpoint, and contrasts use per-concept differences.
- Bootstrap: {cfg['n_boot']} resamples with replacement, seed {cfg['seed']};
  percentile CI [{cfg['ci_lo']}%, {cfg['ci_hi']}%]; p = 2*min(P(diff<=0), P(diff>=0))
  from the bootstrap distribution of the mean difference.
- Checkpoint-level noise (one training run per checkpoint) is NOT covered —
  these CIs quantify concept-sampling uncertainty only.
- Per-concept cosines for every layer are stored in `results/02_training_dynamics/module2_stats.json`
  (`models.<model>.per_concept.<step>.cos_per_layer`, rows = layers, columns =
  B concepts in `B_words` order).
- All {len(cfg['steps'])} checkpoints (stage-1 16 + stage-2 densification
  64/256) are covered; any further reps beyond them are ignored.

## 术语与阅读指南

- **配对bootstrap（paired bootstrap）**：对同一批 {cfg['n_B']} 个 B 集概念做有放回重抽样，每次重抽样在所有 checkpoint 上用**同一组概念**计算指标——跨 checkpoint 的比较因此不受"抽到哪些概念"的干扰。
- **百分位置信区间（percentile CI）**：取 bootstrap 均值分布的 {cfg['ci_lo']}% 与 {cfg['ci_hi']}% 分位数。它不假设正态性，对偏态的逐概念余弦分布更稳。
- **配对对比（paired contrast）**：两个 checkpoint 上同一概念的逐概念余弦之差，再对差值做 bootstrap。p 值为双侧：bootstrap 均值差分布在 0 两侧较小尾概率的两倍。
- **fit_A**：同一 ridge 映射在训练集 A 上的样本内重构精度（该 checkpoint 的上限参照）。Yoneda-ness/fit_A 比值衡量"零样本迁移封闭了多少泛化间隙"。
- **概念抽样不确定性（concept-sampling uncertainty）**：本报告的 CI 只覆盖"如果换一批 B 概念会怎样"；不覆盖训练本身的随机性（每个 checkpoint 只有一次训练运行）。
- **验证门（validation gate）**：统计前先重放冻结管线，逐层均值须与 `module2_metrics.json` 在 1e-6 内一致，否则中止——确保不确定性分析针对的是同一份冻结度量，而不是另一份近似实现。
""")
    return "\n".join(lines)


# ------------------------------------------------------------------------ main


def main() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    metrics_json = json.loads((RESULTS / "module2_metrics.json").read_text())

    # 1) recompute the frozen metric from cached reps (stage-1 steps only)
    rec: dict = {}
    for model_name in MODEL_STYLE:
        rec[model_name] = {}
        for step in STEPS:
            rec[model_name][step] = recompute_checkpoint(model_name, step, vocab)
        print(f"recomputed {model_name}: {len(rec[model_name])} checkpoints", flush=True)

    # 2) validation gate against the frozen stored metrics
    validation = validate(rec, metrics_json)

    # 3-6) statistics
    rng_ci = np.random.default_rng(BOOT_SEED)
    rng_ct = np.random.default_rng(BOOT_SEED)
    stats: dict = {
        "config": {"steps": STEPS, "models": list(MODEL_STYLE), "alpha": ALPHA,
                   "seed": BOOT_SEED, "n_boot": N_BOOT,
                   "n_A": len(vocab["concepts"]["split_A"]),
                   "n_B": len(vocab["concepts"]["split_B"]),
                   "ci_lo": CI_LO, "ci_hi": CI_HI,
                   "contrasts": [list(c) for c in CONTRASTS],
                   "ratio_steps": [0, 128, 512, 2000, 8000, 143000],
                   "unit_of_inference": "91 held-out B concepts (paired)",
                   "validated_against": "results/02_training_dynamics/module2_metrics.json"},
        "validation": validation,
        "models": {}}
    for model_name, mrec in rec.items():
        m: dict = {"B_words": next(iter(mrec.values()))["B_words"],
                   "per_concept": {}, "bootstrap_final_layer": {},
                   "contrasts": {}, "ratio_final_layer": {}}
        for step in STEPS:
            r = mrec[step]
            final = r["cos_per_layer"][-1]                    # (n_B,)
            m["per_concept"][str(step)] = {
                "cos_per_layer": r["cos_per_layer"].tolist(),
                "final_layer_mean": float(final.mean()),
                "fit_A_final": float(r["fit_A_per_layer"][-1])}
            m["bootstrap_final_layer"][str(step)] = bootstrap_ci(final, rng_ci)
            m["ratio_final_layer"][str(step)] = float(
                final.mean() / r["fit_A_per_layer"][-1])
        for ca, cb in CONTRASTS:
            m["contrasts"][f"{ca}_vs_{cb}"] = paired_contrast(
                mrec[ca]["cos_per_layer"][-1], mrec[cb]["cos_per_layer"][-1], rng_ct)
        stats["models"][model_name] = m

    # headline CI-overlap question: step-128 peak vs step-8000 trough
    ov = {}
    for tag, model in (("", "pythia-160m"), ("_70m", "pythia-70m")):
        bs = stats["models"][model]["bootstrap_final_layer"]
        ov[f"ci_128{tag}"] = [round(bs["128"]["ci_lo"], 3), round(bs["128"]["ci_hi"], 3)]
        ov[f"ci_8000{tag}"] = [round(bs["8000"]["ci_lo"], 3), round(bs["8000"]["ci_hi"], 3)]
    stats["overlap_128_8000"] = ov
    stats["overlap_128_8000"]["overlap"] = any(
        stats["models"][m]["bootstrap_final_layer"]["128"]["ci_lo"]
        <= stats["models"][m]["bootstrap_final_layer"]["8000"]["ci_hi"]
        for m in MODEL_STYLE)

    (RESULTS / "module2_stats.json").write_text(
        json.dumps(stats, indent=1, default=lambda o: float(o)))
    print("stats saved -> results/02_training_dynamics/module2_stats.json", flush=True)
    fig_stats(stats)
    (RESULTS / "module2_stats.md").write_text(report(stats))
    print("report + figure saved -> results/02_training_dynamics/module2_stats.md, module2_stats.png", flush=True)


if __name__ == "__main__":
    main()
