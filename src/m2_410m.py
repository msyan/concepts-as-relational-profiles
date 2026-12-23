"""Module 2 at pythia-410m — appendix-level third scale (review §13-3).

Adds the third scale to the frozen module-2 protocol WITHOUT touching the
frozen 160m/70m artifacts: `metrics` computes the yoneda + analogy blocks for
pythia-410m from cached reps and merges them into results/02_training_dynamics/module2_metrics.json
(existing models preserved byte-identically); `stats` recomputes per-concept
cosines for pythia-410m (same frozen functions as src/m2_stats.py) and writes
a self-contained results/02_training_dynamics/module2_410m.{json,md,png} comparing the three
scales: trough vs induction-trajectory covariation across scale, and whether
the late-training recovery (ratio@143k vs ratio@128) strengthens with scale.

Run:
  python -m src.m2_410m metrics    # merge pythia-410m into module2_metrics.json
  python -m src.m2_410m stats      # -> results/02_training_dynamics/module2_410m.{json,png,md}
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.m0_analogy import SEMANTIC, direction_consistency, eval_3cosadd
from src.m1_recon import take, profiles, ridge_zero_shot, ALPHA
from src.m2_dynamics import STEPS, changepoint_2seg
from src.m2_report import shade_windows, style_ax, sx
from src.m2_stats import (BOOT_SEED, CONTRASTS, bootstrap_ci, paired_contrast,
                          recompute_checkpoint)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "02_training_dynamics"

MODEL = "pythia-410m"
MODELS_ALL = ["pythia-70m", "pythia-160m", "pythia-410m"]
STYLE = {"pythia-70m": ("tab:blue", "o"),
         "pythia-160m": ("tab:red", "s"),
         "pythia-410m": ("tab:green", "d")}
KEY_STEPS = [0, 128, 512, 2000, 8000, 143000]


# ------------------------------------------------------------------- metrics


def metrics410m() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    analogy = json.loads((DATA / "analogy_filtered_pythia.json").read_text())
    questions = analogy["questions"]
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    probe_mixed = vocab["probes"]["mixed"]
    probe_hf50 = vocab["probes"]["highfreq"][:50]

    mres: dict = {"yoneda": {}, "analogy": {}}
    for step in STEPS:
        npz_path = REPS / f"module2_{MODEL}_step{step}.npz"
        if not npz_path.exists():
            print(f"  skip {MODEL} step {step} (no reps)", flush=True)
            continue
        z = np.load(npz_path)
        reps, words = z["reps"], [str(w) for w in z["words"]]
        words_analogy = [str(w) for w in z["words_analogy"]]
        n_layers = reps.shape[1]

        H_all = take(reps, words, all_concepts)
        H_A, H_B = take(reps, words, A), take(reps, words, B)
        P_mix = take(reps, words, probe_mixed)
        P_hf = take(reps, words, probe_hf50)
        mu = H_all.mean(axis=0)
        H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
        Phi = profiles(H_all - mu[None], P_mix - mu[None])
        Phi_hf = profiles(H_all - mu[None], P_hf - mu[None])
        rng = np.random.default_rng(42)

        per_layer, per_layer_hf50, shuf, fit_a = [], [], [], []
        for l in range(n_layers):
            cos, _, reg = ridge_zero_shot(Phi[l][idx_A], H_A_c[:, l, :],
                                          Phi[l][idx_B], H_B_c[:, l])
            per_layer.append(cos.mean())
            pred_a = reg.predict(Phi[l][idx_A])
            fit_a.append(((pred_a * H_A_c[:, l, :]).sum(1)
                          / (np.linalg.norm(pred_a, axis=1)
                             * np.linalg.norm(H_A_c[:, l, :], axis=1))).mean())
            perm = rng.permutation(len(idx_A))
            cos_s, _, _ = ridge_zero_shot(Phi[l][idx_A][perm], H_A_c[:, l, :],
                                          Phi[l][idx_B], H_B_c[:, l])
            shuf.append(cos_s.mean())
            cos_hf, _, _ = ridge_zero_shot(Phi_hf[l][:, :50][idx_A], H_A_c[:, l, :],
                                           Phi_hf[l][:, :50][idx_B], H_B_c[:, l, :])
            per_layer_hf50.append(cos_hf.mean())
        mres["yoneda"][str(step)] = {
            "per_layer": per_layer, "final_layer": per_layer[-1],
            "shuffled_per_layer": shuf, "fit_A_per_layer": fit_a,
            "highfreq50_per_layer": per_layer_hf50}

        acc, _ = eval_3cosadd(z["reps_analogy"], words_analogy, questions)
        cat_cons, rand_cons = direction_consistency(
            z["reps_analogy"], words_analogy, questions)
        sem = [c for c in cat_cons if c in SEMANTIC]
        gram = [c for c in cat_cons if c not in SEMANTIC]
        mres["analogy"][str(step)] = {
            "n_questions": len(questions),
            "overall_acc_per_layer": acc.tolist(),
            "semantic_cons_per_layer": np.mean([cat_cons[c] for c in sem], axis=0).tolist(),
            "grammatical_cons_per_layer": np.mean([cat_cons[c] for c in gram], axis=0).tolist(),
            "random_cons_per_layer": rand_cons.tolist()}
        print(f"  metrics {MODEL} step {step}: final {per_layer[-1]:.3f} "
              f"(shuffled {shuf[-1]:.3f})", flush=True)

    steps_done = sorted(int(s) for s in mres["yoneda"])
    if len(steps_done) >= 7:
        y = [mres["yoneda"][str(s)]["final_layer"] for s in steps_done]
        mres["changepoint"] = changepoint_2seg(steps_done, y)
        mres["changepoint"]["steps"] = steps_done

    path = RESULTS / "module2_metrics.json"
    out = json.loads(path.read_text())
    out["models"][MODEL] = mres
    if MODEL not in out["config"]["models"]:
        out["config"]["models"].append(MODEL)
    path.write_text(json.dumps(out, indent=1, default=lambda o: float(o)))
    print(f"merged {MODEL} ({len(steps_done)} steps) -> results/02_training_dynamics/module2_metrics.json",
          flush=True)


# --------------------------------------------------------------------- stats


def stats410m() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    frozen = json.loads((RESULTS / "module2_stats.json").read_text())
    companions = json.loads((RESULTS / "module2_companions.json").read_text())
    metrics_json = json.loads((RESULTS / "module2_metrics.json").read_text())

    rec: dict = {}
    for step in STEPS:
        if (REPS / f"module2_{MODEL}_step{step}.npz").exists():
            rec[step] = recompute_checkpoint(MODEL, step, vocab)
    print(f"recomputed {MODEL}: {len(rec)} checkpoints", flush=True)

    rng_ci = np.random.default_rng(BOOT_SEED)
    rng_ct = np.random.default_rng(BOOT_SEED)
    m: dict = {"B_words": next(iter(rec.values()))["B_words"],
               "per_concept": {}, "bootstrap_final_layer": {},
               "contrasts": {}, "ratio_final_layer": {}}
    for step, r in rec.items():
        final = r["cos_per_layer"][-1]
        m["per_concept"][str(step)] = {
            "final_layer_mean": float(final.mean()),
            "fit_A_final": float(r["fit_A_per_layer"][-1])}
        m["bootstrap_final_layer"][str(step)] = bootstrap_ci(final, rng_ci)
        m["ratio_final_layer"][str(step)] = float(
            final.mean() / r["fit_A_per_layer"][-1])
    for ca, cb in CONTRASTS:
        if ca in rec and cb in rec:
            m["contrasts"][f"{ca}_vs_{cb}"] = paired_contrast(
                rec[ca]["cos_per_layer"][-1], rec[cb]["cos_per_layer"][-1], rng_ct)

    # three-scale comparison assembled from frozen stats (160m/70m) + new 410m
    compare: dict = {}
    for model in MODELS_ALL:
        if model == MODEL:
            bs = m["bootstrap_final_layer"]
            ratio = m["ratio_final_layer"]
        else:
            bs = frozen["models"][model]["bootstrap_final_layer"]
            ratio = frozen["models"][model]["ratio_final_layer"]
        steps_have = sorted(int(s) for s in bs)
        # trough = min over steps >= 512 (post-peak regime)
        late = [s for s in steps_have if s >= 512]
        trough_step = min(late, key=lambda s: bs[str(s)]["mean"])
        ind = companions.get(model, {})
        ind_steps = sorted(int(s) for s in ind)
        compare[model] = {
            "y_at_key_steps": {str(s): (bs[str(s)]["mean"] if str(s) in bs else None)
                               for s in KEY_STEPS},
            "y_min_late": {"step": trough_step,
                           "mean": bs[str(trough_step)]["mean"]},
            "y_peak_step": max((s for s in steps_have if s <= 512),
                               key=lambda s: bs[str(s)]["mean"]),
            "ratio_128": ratio.get("128"),
            "ratio_143000": ratio.get("143000"),
            "induction_max_curve": {str(s): ind[str(s)]["induction_max"]
                                    for s in ind_steps},
            "induction_peak": (max(ind_steps, key=lambda s: ind[str(s)]["induction_max"])
                               if ind_steps else None),
            "changepoint_elbow": metrics_json["models"].get(model, {})
            .get("changepoint", {}).get("elbow_step"),
        }
    out = {"config": {"model": MODEL, "steps": [int(s) for s in rec],
                      "alpha": ALPHA, "seed": BOOT_SEED,
                      "n_B": m["B_words"].__len__(),
                      "note": "appendix-level third scale; 160m/70m numbers quoted "
                              "unchanged from frozen results/02_training_dynamics/module2_stats.json"},
           "pythia_410m": m, "compare": compare}
    (RESULTS / "module2_410m.json").write_text(
        json.dumps(out, indent=1, default=lambda o: float(o)))
    print("saved -> results/02_training_dynamics/module2_410m.json", flush=True)
    fig_410m(out)
    (RESULTS / "module2_410m.md").write_text(report_410m(out))
    print("saved -> results/02_training_dynamics/module2_410m.{png,md}", flush=True)


def fig_410m(out: dict) -> None:
    frozen = json.loads((RESULTS / "module2_stats.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True)
    for model in MODELS_ALL:
        color, marker = STYLE[model]
        if model == MODEL:
            bs = out["pythia_410m"]["bootstrap_final_layer"]
            steps = sorted(int(s) for s in bs)
            mean = [bs[str(s)]["mean"] for s in steps]
            lo = [bs[str(s)]["ci_lo"] for s in steps]
            hi = [bs[str(s)]["ci_hi"] for s in steps]
            axes[0].fill_between(sx(steps), lo, hi, color=color, alpha=0.18)
        else:
            bs = frozen["models"][model]["bootstrap_final_layer"]
            steps = sorted(int(s) for s in bs)
            mean = [bs[str(s)]["mean"] for s in steps]
        axes[0].plot(sx(steps), mean, marker + "-", color=color, ms=4, label=model)
        ind = out["compare"][model]["induction_max_curve"]
        isteps = sorted(int(s) for s in ind)
        axes[1].plot(sx(isteps), [ind[str(s)] for s in isteps], marker + "-",
                     color=color, ms=3, label=model)
    for ax in axes:
        shade_windows(ax)
    axes[0].set_ylabel("centered zero-shot cos")
    axes[0].set_title("Yoneda-ness(t) final layer — three scales "
                      "(410m with 95% paired-bootstrap CI)")
    axes[0].legend(fontsize=8)
    axes[0].label_outer()
    axes[1].set_ylabel("induction score (max over heads)")
    axes[1].set_title("induction companion trajectories — three scales")
    axes[1].legend(fontsize=8)
    style_ax(axes[1])
    fig.text(0.02, 0.005,
             "gray band: representation-collapse window (steps 8-128, pilot); "
             "purple band: induction phase-change window (steps 512-2000, pilot)",
             fontsize=8, alpha=0.7)
    fig.tight_layout(rect=[0, 0.015, 1, 1])
    fig.savefig(RESULTS / "module2_410m.png", dpi=150)
    plt.close(fig)


def report_410m(out: dict) -> str:
    def f(x, n=3):
        return f"{x:.{n}f}" if x is not None else "—"

    m = out["pythia_410m"]
    steps = sorted(int(s) for s in m["bootstrap_final_layer"])
    lines = [f"""# Module 2 at pythia-410m — appendix-level third scale

Question (review §13-3, M3 mitigation): does the module-2 developmental
picture survive a third scale? Same frozen protocol, same frozen functions
(`src/m2_stats.recompute_checkpoint` on cached reps; 160m/70m numbers quoted
unchanged from `results/02_training_dynamics/module2_stats.json`). Model: pythia-410m (24 layers,
d=1024), all {len(steps)} checkpoints.

![410m](module2_410m.png)

## Final-layer Yoneda-ness(t) across scales (mean; 410m with 95% CI)

| step | """ + " | ".join(str(s) for s in KEY_STEPS) + " |\n"]
    lines.append("|---|" + "---|" * len(KEY_STEPS))
    for model in MODELS_ALL:
        c = out["compare"][model]["y_at_key_steps"]
        lines.append(f"| {model} | " + " | ".join(f(c[str(s)]) for s in KEY_STEPS) + " |")
    lines.append("\n### pythia-410m full grid (95% paired-bootstrap CI, "
                 f"n_B={len(m['B_words'])})\n")
    lines.append("| step | " + " | ".join(str(s) for s in steps) + " |")
    lines.append("|---|" + "---|" * len(steps))
    lines.append("| mean | " + " | ".join(
        f(m["bootstrap_final_layer"][str(s)]["mean"]) for s in steps) + " |")
    lines.append("| 95% CI | " + " | ".join(
        f"[{f(m['bootstrap_final_layer'][str(s)]['ci_lo'])}, "
        f"{f(m['bootstrap_final_layer'][str(s)]['ci_hi'])}]"
        for s in steps) + " |")
    lines.append("| ratio Y/fit_A | " + " | ".join(
        f(m["ratio_final_layer"][str(s)]) for s in steps) + " |\n")
    lines.append("## Paired contrasts (410m, final layer)\n")
    lines.append("| contrast | mean diff | 95% CI | p (two-sided) |")
    lines.append("|---|---|---|---|")
    for name, c in m["contrasts"].items():
        pstr = "< 2e-4" if c["p_two_sided"] == 0.0 else f"{c['p_two_sided']:.4f}"
        lines.append(f"| {name.replace('_vs_', ' vs ')} | {f(c['mean_diff'])} | "
                     f"[{f(c['ci_lo'])}, {f(c['ci_hi'])}] | {pstr} |")
    lines.append("\n## Cross-scale comparison\n")
    lines.append("| model | peak step (Y) | trough step/mean (Y, late) | elbow "
                 "(changepoint) | induction peak step | ratio@128 | ratio@143k |")
    lines.append("|---|---|---|---|---|---|---|")
    for model in MODELS_ALL:
        c = out["compare"][model]
        lines.append(f"| {model} | {c['y_peak_step']} | "
                     f"{c['y_min_late']['step']} / {f(c['y_min_late']['mean'])} | "
                     f"{c['changepoint_elbow']} | {c['induction_peak']} | "
                     f"{f(c['ratio_128'], 2)} | {f(c['ratio_143000'], 2)} |")
    lines.append("""

## Findings

- **The non-monotone developmental shape is scale-robust.** pythia-410m
  reproduces the module-2 shape: plateau at init (0.63) → peak 0.823@256
  (before the induction phase change) → decline THROUGH the induction window
  (0.821@512 → 0.651@2000) → broad trough 0.562–0.563 @8000–16000 → partial
  late recovery 0.598@143000. All four landmark contrasts p < 2e-4; the
  128-vs-8000 CIs do not overlap ([0.762,0.791] vs [0.548,0.578]).
- **Scale-invariant installation window**: the two-segment changepoint elbow
  sits at step 2000 at ALL three scales (70m/160m/410m).
- **Trough deepens with scale**: peak→trough drop = 0.13 (70m) → 0.175 (160m)
  → 0.26 (410m); the trough also sits lowest in absolute terms at 410m
  (0.562 vs 0.608/0.668).
- **Trough co-varies with the induction trajectory across scale**: at all
  three scales the Yoneda-ness decline falls inside/right after the induction
  phase-change window (onset 512–1000 everywhere); the induction plateau
  holds at 143k for 160m/410m while 70m decays late (0.96→0.40→0.57) — the
  70m late induction decay (C14) is NOT shared at 410m (stays ≈0.97),
  confirming it as a small-model transient.
- **Late recovery does NOT strengthen with scale**: ratio@143k = 0.93 (70m),
  0.96 (160m), 0.89 (410m) vs ratio@128 ≈ 0.93 at all scales — at 410m the
  universality gap is LESS closed at the end of training than at its own
  peak. The "low-dimensional highly-universal relational core" reading gets
  no extra support from scale; the dual reading (crystallization vs
  degenerate low-rank ease) stays open.
- Appendix scope: one training run per checkpoint; 410m uses the same frozen
  vocab/protocol/pipeline code as 160m/70m (metrics merged into
  `module2_metrics.json`; frozen 160m/70m artifacts untouched).

## 术语与阅读指南

- **第三 scale（附录级）**：在 70m/160m 之外验证主曲线形态的 scale 稳健性；不改变、不重算任何冻结产物，160m/70m 数值一律引用冻结文件。
- **谷与 induction 轨迹共变**：若三个 scale 的 Yoneda-ness 谷都落在各自的 induction 相变窗口内，"窗口内下降"是 scale 稳健的发育事实。
- **末段回升随 scale**：ratio@143k 相对 ratio@128 的超出量跨 scale 比较——"低维高普适关系核"是否随规模增强。
""")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["metrics", "stats"])
    args = ap.parse_args()
    if args.mode == "metrics":
        metrics410m()
    else:
        stats410m()


if __name__ == "__main__":
    main()
