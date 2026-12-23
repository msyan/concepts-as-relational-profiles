"""Module 2c — anisotropy robustness analysis, formalized (interim report §7,
next-step item §11-1).

Question: is the Yoneda-ness(t) main curve a reflection of representation
collapse / anisotropy? (The main figure suggests superficial couplings: the
collapse peak at step 32 precedes the Yoneda rise; the second collapse rise
coincides with the Yoneda decline.)

Causal-chain principle (notes §9.4-C, user-mandated): a confound test must
measure the geometry the metric actually consumes. Yoneda-ness is computed from
concept/probe representations (400 concepts + 136 probes), so "is the curve an
anisotropy reflection" must be tested on THAT cloud; the fixed-text collapse
companion (100 sentences, all-position residual stream) is a different
population and can at most indicate the training regime.

Objects computed from cached reps (data/reps/, no model loading):
  (a) concept-cloud anisotropy: mean off-diagonal pairwise cosine of the 400
      concepts' RAW representations, per layer per checkpoint;
  (b) profile dispersion: std of all entries of the centered profile matrix
      (400 x 136 mixed probes), per layer per checkpoint;
  (c) fixed-text collapse: read from results/02_training_dynamics/module2_companions.json.
Yoneda-ness(t) is read from results/02_training_dynamics/module2_metrics.json (the frozen metric,
already validation-gated bit-identically by src/m2_stats.py).

Association: Spearman over the 18 checkpoints (descriptive; non-stationary
series), final layer for (a)/(b), layer-mean for (c).

Reproduction check: notes §9.4-C recorded the ad-hoc values (script was never
committed). This formalization prints side-by-side comparisons and warns if
|rho diff| > 0.05 or |cloud diff| > 0.01.

Outputs: results/03_robustness_and_mechanism/module2_anisotropy.{json,png,md}.

Run: python -m src.m2c_anisotropy
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from src.m1_recon import take, profiles
from src.m2_dynamics import STEPS, MODELS
from src.m2_report import MODEL_STYLE, style_ax, shade_windows, sx

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "03_robustness_and_mechanism"
DYNAMICS_RESULTS = ROOT / "results" / "02_training_dynamics"

# values recorded in notes §9.4-C from the ad-hoc run (2026-09-24)
RECORDED = {
    "pythia-160m": {"rho_cloud": 0.02, "rho_disp": 0.03, "rho_fixedtext": -0.59,
                    "cloud@0": 0.542, "cloud@128": 0.922, "cloud@143000": 0.986},
    "pythia-70m":  {"rho_cloud": -0.30, "rho_disp": 0.03, "rho_fixedtext": -0.72,
                    "cloud@0": 0.464, "cloud@128": None, "cloud@143000": 0.989},
}


def cloud_anisotropy(H: np.ndarray) -> np.ndarray:
    """H (N, L, d) raw -> per-layer mean off-diagonal pairwise cosine (L,)."""
    Hn = H / np.linalg.norm(H, axis=-1, keepdims=True)
    n = H.shape[0]
    out = []
    for l in range(H.shape[1]):
        M = Hn[:, l, :] @ Hn[:, l, :].T
        out.append((M.sum() - n) / (n * (n - 1)))
    return np.asarray(out)


def compute_series() -> dict:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    all_concepts = vocab["concepts"]["all"]
    probe_mixed = vocab["probes"]["mixed"]
    metrics = json.loads((DYNAMICS_RESULTS / "module2_metrics.json").read_text())
    comp = json.loads((DYNAMICS_RESULTS / "module2_companions.json").read_text())

    series: dict = {}
    for model_name in MODELS:
        m: dict = {}
        for step in STEPS:
            if str(step) not in metrics["models"][model_name]["yoneda"]:
                raise AssertionError(f"{model_name} step {step} missing from "
                                     f"module2_metrics.json")
            z = np.load(REPS / f"module2_{model_name}_step{step}.npz")
            reps, words = z["reps"], [str(w) for w in z["words"]]
            H_all = take(reps, words, all_concepts)               # (400, L, d)
            P_mix = take(reps, words, probe_mixed)
            mu = H_all.mean(axis=0)                               # per-checkpoint centering
            Phi = profiles(H_all - mu[None], P_mix - mu[None])    # (L, 400, 136)
            m[str(step)] = {
                "cloud_per_layer": cloud_anisotropy(H_all).tolist(),
                "disp_per_layer": Phi.std(axis=(1, 2)).tolist(),
                "yoneda_per_layer": metrics["models"][model_name]["yoneda"][str(step)]["per_layer"],
                "collapse_per_layer": comp[model_name][str(step)]["collapse_per_layer"],
                "collapse_mean": comp[model_name][str(step)]["collapse_mean"],
            }
        series[model_name] = m
        print(f"  series {model_name}: {len(m)} checkpoints", flush=True)
    return series


def correlations(series: dict) -> dict:
    table: dict = {}
    for model_name, m in series.items():
        steps = [s for s in STEPS if str(s) in m]
        Y = np.array([m[str(s)]["yoneda_per_layer"][-1] for s in steps])
        cloud = np.array([m[str(s)]["cloud_per_layer"][-1] for s in steps])
        disp = np.array([m[str(s)]["disp_per_layer"][-1] for s in steps])
        col = np.array([m[str(s)]["collapse_mean"] for s in steps])
        row = {}
        for name, x in (("cloud", cloud), ("disp", disp), ("fixedtext", col)):
            r = spearmanr(Y, x)
            row[f"rho_{name}"] = float(r.statistic)
            row[f"p_{name}"] = float(r.pvalue)
        for s, tag in ((0, "cloud@0"), (128, "cloud@128"), (143000, "cloud@143000")):
            row[tag] = float(m[str(s)]["cloud_per_layer"][-1])
        row["n_points"] = len(steps)
        table[model_name] = row
    return table


def reproduction_check(table: dict) -> dict:
    print("\nreproduction check vs notes §9.4-C recorded ad-hoc values:")
    report: dict = {}
    for model_name, row in table.items():
        rec = RECORDED[model_name]
        cmp_model: dict = {}
        for k in ("rho_cloud", "rho_disp", "rho_fixedtext",
                  "cloud@0", "cloud@128", "cloud@143000"):
            if rec.get(k) is None:
                continue
            diff = abs(row[k] - rec[k])
            tol = 0.05 if k.startswith("rho") else 0.01
            cmp_model[k] = {"formalized": round(row[k], 4), "recorded": rec[k],
                            "diff": round(diff, 4), "ok": bool(diff <= tol)}
            flag = "OK " if cmp_model[k]["ok"] else "WARN"
            print(f"  [{flag}] {model_name} {k}: {row[k]:.4f} vs recorded "
                  f"{rec[k]:.4f} (diff {diff:.4f})", flush=True)
        report[model_name] = cmp_model
    return report


def figure(series: dict) -> None:
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.24)
    cmap = plt.cm.viridis(np.linspace(0, 0.92, 12))

    for col, model_name in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, col])
        m = series[model_name]
        steps = [s for s in STEPS if str(s) in m]
        n_layers = len(m[str(steps[0])]["cloud_per_layer"])
        for l in range(n_layers):
            ax.plot(sx(steps), [m[str(s)]["cloud_per_layer"][l] for s in steps],
                    "-", color=cmap[l], lw=1.0, label=f"L{l}")
        shade_windows(ax)
        style_ax(ax)
        ax.set_ylabel("mean pairwise cos (raw)")
        ax.set_title(f"{model_name} — concept-cloud anisotropy per layer")
        ax.legend(fontsize=6, ncol=3, loc="lower right")

    ax = fig.add_subplot(gs[1, 0])
    for model_name, ls in (("pythia-160m", "-"), ("pythia-70m", "--")):
        m = series[model_name]
        steps = [s for s in STEPS if str(s) in m]

        def norm(v):
            v = np.asarray(v, dtype=float)
            return (v - v.min()) / (v.max() - v.min())

        tag = model_name.replace("pythia-", "")
        ax.plot(sx(steps), norm([m[str(s)]["yoneda_per_layer"][-1] for s in steps]),
                ls, color="tab:blue", label=f"Yoneda-ness final ({tag})")
        ax.plot(sx(steps), norm([m[str(s)]["cloud_per_layer"][-1] for s in steps]),
                ls, color="tab:red", label=f"cloud anisotropy final ({tag})")
        ax.plot(sx(steps), norm([m[str(s)]["collapse_mean"] for s in steps]),
                ls, color="gray", label=f"fixed-text collapse, layer-mean ({tag})")
    shade_windows(ax)
    style_ax(ax)
    ax.set_ylabel("min-max normalized")
    ax.set_title("shape overlay (normalized per series — read shapes, not levels)")
    ax.legend(fontsize=6.5, ncol=2)

    ax = fig.add_subplot(gs[1, 1])
    for model_name, (color, marker) in MODEL_STYLE.items():
        m = series[model_name]
        steps = [s for s in STEPS if str(s) in m]
        ax.plot(sx(steps), [m[str(s)]["disp_per_layer"][-1] for s in steps],
                marker + "-", color=color, ms=4, label=model_name)
    shade_windows(ax)
    style_ax(ax)
    ax.set_ylabel("std of centered profile entries")
    ax.set_title("profile dispersion (final layer, 400x136)")
    ax.legend(fontsize=8)

    fig.text(0.02, 0.005,
             "gray band: representation-collapse window (steps 8-128, pilot); "
             "purple band: induction phase-change window (steps 512-2000, pilot)",
             fontsize=8, alpha=0.7)
    fig.savefig(RESULTS / "module2_anisotropy.png", dpi=150)
    plt.close(fig)


def report(series: dict, table: dict, repro: dict) -> str:
    def f(x, n=3):
        return f"{x:.{n}f}"

    lines = ["""# Module 2c — anisotropy robustness of Yoneda-ness(t)

Companion to `module2_main.md` / `module2_stats.md` (`src/m2c_anisotropy.py`,
cached reps only — no model loading). Formalizes the ad-hoc analysis of
2026-09-24 (notes §9.4-C) into a reproducible pipeline product.

**Question.** Is the Yoneda-ness(t) main curve a reflection of representation
collapse / anisotropy?

**Causal-chain principle.** A confound test must measure the geometry the
metric actually consumes. Yoneda-ness is computed from concept/probe
representations (400 concepts + 136 mixed probes), so the reflection question
is tested on that cloud; the fixed-text collapse companion (100 sentences) is
a different population and can at most indicate the training regime. The
concept cloud's high baseline is partly an artifact of protocol B itself
(12 shared templates inflate the cone) — which is exactly what per-checkpoint
centering is designed to remove inside the metric.

![anisotropy](module2_anisotropy.png)

## Spearman correlations with final-layer Yoneda-ness (18 checkpoints, descriptive)

| series pair | pythia-160m | pythia-70m |
|---|---|---|"""]
    for key, label in (("cloud", "Y × concept-cloud anisotropy (final layer)"),
                       ("disp", "Y × profile dispersion (final layer)"),
                       ("fixedtext", "Y × fixed-text collapse (layer-mean)")):
        cells = []
        for model_name in MODELS:
            row = table[model_name]
            cells.append(f"**{f(row[f'rho_{key}'], 2)}** (p={row[f'p_{key}']:.3f})")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines.append("")
    lines.append("""## Key facts

- At the Yoneda-ness peak (step 128) the concept cloud is still ~92% collapsed
  (final-layer mean pairwise cos:""")
    lines.append("  " + " / ".join(
        f"**{f(table[m]['cloud@128'])}** ({m.replace('pythia-', '')})" if table[m].get("cloud@128")
        else f"n/a ({m.replace('pythia-', '')})"
        for m in MODELS) + ").")
    lines.append("- The late-training Yoneda-ness recovery (8000→143000) happens while the "
                 "concept cloud RE-collapses to "
                 + " / ".join(f"**{f(table[m]['cloud@143000'])}** ({m.replace('pythia-', '')})"
                              for m in MODELS) + ".")
    lines.append("- At the collapse peak (step 32) Yoneda-ness shows only a 0.008 dip "
                 "(CI overlaps step 0 — not significant; see module2_stats.md).")
    lines.append(f"""- Step-0 cloud anisotropy: """
                 + " / ".join(f"**{f(table[m]['cloud@0'])}** ({m.replace('pythia-', '')})"
                              for m in MODELS)
                 + " — the protocol-B cone inflation is visible from the start.")
    lines.append("""
## Conclusion

The main curve is NOT a reflection of anisotropy. The two objects also
diverge dynamically (concept cone: still 0.92 at step 128, 0.99 at 143000;
fixed texts: already loosened to 0.26 at 128, only 0.65 at 143000), so the
choice of test population materially changes the answer — testing the wrong
population would have been misleading. The moderate-to-strong negative
correlation on fixed-text sequences is an *ecological correlation* (both
processes respond to the same training regime), not a causal mediator of the
metric: if the metric were a mechanical reflection, the concept-cloud version
would have to correlate — it does not.

Limitation: 18-point non-stationary series; Spearman is descriptive evidence
only.

## Reproduction check (vs notes §9.4-C ad-hoc values, 2026-09-24)

| quantity | pythia-160m formalized / recorded | pythia-70m formalized / recorded |
|---|---|---|""")
    for k in ("rho_cloud", "rho_disp", "rho_fixedtext", "cloud@0", "cloud@128", "cloud@143000"):
        cells = []
        for model_name in MODELS:
            c = repro[model_name].get(k)
            cells.append(f"{c['formalized']:.4f} / {c['recorded']:.4f} "
                         f"({'OK' if c['ok'] else 'WARN'})" if c else "n/a")
        lines.append(f"| {k} | {cells[0]} | {cells[1]} |")
    lines.append("""
Tolerances: |Δrho| ≤ 0.05, |Δcloud| ≤ 0.01. The ad-hoc script was never
committed; this module is now the canonical implementation.

## 术语与阅读指南

- **概念云各向异性（concept-cloud anisotropy）**：400 个概念的**原始**（未中心化）表示在某一层的两两余弦均值（去对角线）。度量实际消费的几何对象。
- **profile 离散度（profile dispersion）**：逐 checkpoint 中心化后的 profile 矩阵（400×136）全元素标准差——关系 profile 的数值伸展程度。
- **固定文本坍缩（fixed-text collapse）**：100 句固定文本的逐层两两余弦均值（伴随曲线，来自 `module2_companions.json`）——另一个总体，只指示训练 regime。
- **生态相关（ecological correlation）**：两条曲线因响应同一训练 regime 而表观联动，但无因果中介关系。
- **Spearman 相关**：秩相关，对单调但非线性的共变稳健；18 个 checkpoint、非平稳序列，仅作描述性证据。
- **复现核对（reproduction check）**：本固化实现与 2026-09-24 临时计算（未入库）的记录值并排对照，容差内视为复现。
""")
    return "\n".join(lines)


def main() -> None:
    print("module 2c — anisotropy robustness (cached reps only)", flush=True)
    series = compute_series()
    table = correlations(series)
    repro = reproduction_check(table)
    out = {"config": {"steps": STEPS, "models": MODELS, "n_points": len(STEPS),
                      "cloud": "mean off-diagonal pairwise cos of 400 raw concept reps, per layer",
                      "disp": "std of centered profile entries (400x136 mixed), per layer",
                      "yoneda": "from results/02_training_dynamics/module2_metrics.json (frozen; gated by m2_stats)",
                      "collapse": "from results/02_training_dynamics/module2_companions.json",
                      "association": "spearmanr over 18 checkpoints (descriptive)"},
           "spearman": table, "reproduction": repro, "series": series}
    (RESULTS / "module2_anisotropy.json").write_text(json.dumps(out, indent=1))
    print("saved -> results/03_robustness_and_mechanism/module2_anisotropy.json", flush=True)
    figure(series)
    (RESULTS / "module2_anisotropy.md").write_text(report(series, table, repro))
    print("saved -> results/03_robustness_and_mechanism/module2_anisotropy.{png,md}", flush=True)


if __name__ == "__main__":
    main()
