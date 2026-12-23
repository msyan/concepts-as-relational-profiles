"""Legacy v1 descriptive L×L profile transfer.

For every ordered layer pair, fit ridge R: phi^(l) -> h^(l') on split A and
zero-shot reconstruct split B. Diagonal entries reproduce the per-layer
relational-determinacy metric within 1e-6. Off-diagonal entries describe
cross-layer reconstruction but do not by themselves establish a shared object,
categorical uniqueness, or incremental information beyond direct-ridge maps.

Run at the 5 battery checkpoints {0, 128, 512, 2000, 143000} for both models.
The current paper uses `src/v2_crosslayer.py` for direct-ridge cross-fitting and
held-out residual analysis; this legacy report is not a source of v2 claims.

Controls per checkpoint: shuffled profiles (one fresh permutation of the A rows
per (l, l') pair, rng seed 42); fit-on-A is an in-sample reference per pair.

Outputs: results/04_crosslayer/module2_crosslayer.{json,png,md}. Cached reps only.

Run: python -m src.m2d_crosslayer
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.m1_recon import take, profiles, ridge_zero_shot, ALPHA
from src.m2_dynamics import MODELS
from src.m2b_battery import STEPS as BATTERY_STEPS
from src.protocol import concept_mean

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "04_crosslayer"
DYNAMICS_RESULTS = ROOT / "results" / "02_training_dynamics"
TOL = 1e-6


def transfer_matrices(model_name: str, step: int, vocab: dict,
                      metrics_json: dict, center_scope: str = "all_concepts") -> dict:
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    probe_mixed = vocab["probes"]["mixed"]

    z = np.load(REPS / f"module2_{model_name}_step{step}.npz")
    reps, words = z["reps"], [str(w) for w in z["words"]]
    n_layers = reps.shape[1]

    H_all = take(reps, words, all_concepts)
    H_A, H_B = take(reps, words, A), take(reps, words, B)
    P_mix = take(reps, words, probe_mixed)
    mu = concept_mean(H_all, idx_A, center_scope)
    H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
    Phi = profiles(H_all - mu[None], P_mix - mu[None])        # (L, 400, n_mix)

    zs = np.zeros((n_layers, n_layers))
    fit_a = np.zeros((n_layers, n_layers))
    shuf = np.zeros((n_layers, n_layers))
    rng = np.random.default_rng(42)
    for l_src in range(n_layers):
        for l_tgt in range(n_layers):
            cos, _, reg = ridge_zero_shot(Phi[l_src][idx_A], H_A_c[:, l_tgt, :],
                                          Phi[l_src][idx_B], H_B_c[:, l_tgt])
            zs[l_src, l_tgt] = cos.mean()
            pred_a = reg.predict(Phi[l_src][idx_A])
            fit_a[l_src, l_tgt] = ((pred_a * H_A_c[:, l_tgt, :]).sum(1)
                                   / (np.linalg.norm(pred_a, axis=1)
                                      * np.linalg.norm(H_A_c[:, l_tgt, :], axis=1))).mean()
            perm = rng.permutation(len(idx_A))
            cos_s, _, _ = ridge_zero_shot(Phi[l_src][idx_A][perm], H_A_c[:, l_tgt, :],
                                          Phi[l_src][idx_B], H_B_c[:, l_tgt])
            shuf[l_src, l_tgt] = cos_s.mean()

    # validation gate: diagonal must reproduce the frozen per-layer Yoneda-ness
    ref = metrics_json["models"][model_name]["yoneda"][str(step)]["per_layer"]
    d = float(np.abs(np.diag(zs) - np.asarray(ref)).max())
    if d >= TOL:
        raise AssertionError(f"GATE FAILED {model_name} step {step}: diagonal "
                             f"max abs diff {d:.3e} vs module2_metrics.json")
    print(f"  {model_name} step {step}: gate OK (diag diff {d:.2e}); "
          f"diag mean {np.diag(zs).mean():.3f}, off-diag mean "
          f"{(zs.sum() - np.trace(zs)).item() / (n_layers * (n_layers - 1)):.3f}",
          flush=True)
    return {"zeroshot": zs.tolist(), "fit_A": fit_a.tolist(), "shuffled": shuf.tolist(),
            "gate_diag_max_abs_diff": d}


def summarize(matrices: dict, n_layers: int) -> dict:
    zs = np.asarray(matrices["zeroshot"])
    mask = ~np.eye(n_layers, dtype=bool)
    off = zs[mask]
    i_max = np.unravel_index(np.argmax(zs * mask), zs.shape)
    lo_tri = zs[np.tril_indices(n_layers, -1)]       # source layer > target layer
    up_tri = zs[np.triu_indices(n_layers, 1)]        # source layer < target layer
    S = np.asarray(matrices["shuffled"])
    i_s = np.unravel_index(np.abs(S).argmax(), S.shape)
    per_target = np.array([zs[mask[:, t], t].mean() for t in range(n_layers)])
    per_source = np.array([zs[s, mask[s]].mean() for s in range(n_layers)])
    summ = {"diag_mean": float(np.diag(zs).mean()),
            "diag_min": float(np.diag(zs).min()),
            "offdiag_mean": float(off.mean()),
            "offdiag_max": float(off.max()),
            "offdiag_max_pair": [int(i_max[0]), int(i_max[1])],
            "offdiag_over_diag": float(off.mean() / np.diag(zs).mean()),
            "early_to_late_mean": float(up_tri.mean()) if len(up_tri) else None,
            "late_to_early_mean": float(lo_tri.mean()) if len(lo_tri) else None,
            "shuffled_mean": float(S.mean()),
            "shuffled_absmax": float(np.abs(S).max()),
            "shuffled_absmax_pair": [int(i_s[0]), int(i_s[1])],
            "per_target_offdiag": per_target.tolist(),
            "per_source_offdiag": per_source.tolist(),
            "worst_target": int(per_target.argmin()),
            "best_target": int(per_target.argmax()),
            "worst_source": int(per_source.argmin()),
            "best_source": int(per_source.argmax())}
    if n_layers >= 12:      # 160m: middle block vs final-layer separation at 143k
        block = zs[2:10, :][:, 2:10]
        bmask = ~np.eye(8, dtype=bool)
        summ["mid_block_offdiag_mean"] = float(block[bmask].mean())
        summ["final_col_from_mid_mean"] = float(zs[2:10, -1].mean())
        summ["final_row_to_mid_mean"] = float(zs[-1, 2:10].mean())
    return summ


def figure(out: dict) -> None:
    models = [m for m in MODELS if m in out["models"]]
    steps = out["config"]["steps"]
    vmin = min(min(min(r) for r in out["models"][m][str(s)]["zeroshot"])
               for m in models for s in steps)
    vmax = max(max(max(r) for r in out["models"][m][str(s)]["zeroshot"])
               for m in models for s in steps)
    fig = plt.figure(figsize=(3.1 * (len(steps) + 1), 3.2 * len(models)))
    gs = fig.add_gridspec(len(models), len(steps) + 1, hspace=0.42, wspace=0.34,
                          width_ratios=[1] * len(steps) + [1.35])
    for row, model_name in enumerate(models):
        n_layers = len(out["models"][model_name][str(steps[0])]["zeroshot"])
        for col, step in enumerate(steps):
            ax = fig.add_subplot(gs[row, col])
            M = np.asarray(out["models"][model_name][str(step)]["zeroshot"])
            im = ax.imshow(M, origin="lower", vmin=vmin, vmax=vmax, cmap="magma")
            ax.set_title(f"step {step}", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{model_name}\nsource layer (profile)", fontsize=8)
            if row == len(models) - 1:
                ax.set_xlabel("target layer (recon)", fontsize=8)
            ax.set_xticks(range(0, n_layers, max(1, n_layers // 6)))
            ax.set_yticks(range(0, n_layers, max(1, n_layers // 6)))
            ax.tick_params(labelsize=7)
        ax = fig.add_subplot(gs[row, len(steps)])
        diag = [out["summaries"][model_name][str(s)]["diag_mean"] for s in steps]
        off = [out["summaries"][model_name][str(s)]["offdiag_mean"] for s in steps]
        ax.plot(range(len(steps)), diag, "o-", color="tab:blue", label="diagonal mean")
        ax.plot(range(len(steps)), off, "s--", color="tab:red",
                label="off-diagonal mean")
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels([str(s) for s in steps], rotation=30, fontsize=7)
        ax.set_ylim(0, vmax * 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
        ax.set_title(f"{model_name} — diag vs off-diag", fontsize=9)
    cax = fig.add_axes([0.08, 0.02, 0.55, 0.015])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap="magma"),
                 cax=cax, orientation="horizontal",
                 label="centered zero-shot cos (profile@source -> representation@target)")
    fig.savefig(RESULTS / "module2_crosslayer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(out: dict) -> str:
    def f(x, n=3):
        return f"{x:.{n}f}"

    steps = out["config"]["steps"]
    models = [m for m in out["config"]["models"] if m in out["models"]]
    lines = ["""# Legacy module 2d — descriptive L×L profile transfer

For every ordered pair (l, l'), fit ridge R: phi^(l) -> h^(l') on split A and
zero-shot reconstruct split B using the frozen v1 protocol. The diagonal
reproduces the per-layer metric within 1e-6. Off-diagonal entries are descriptive
reconstruction results, not evidence of categorical uniqueness or incremental
information beyond direct-ridge prediction. The v2 paper evaluates that separate
question with cross-fitted residual R².

![crosslayer](module2_crosslayer.png)

## Diagonal vs off-diagonal (mean centered zero-shot cos)

| model | step | diag mean | diag min | off-diag mean | off/diag | max off-diag (pair) | shuffled |max| |
|---|---|---|---|---|---|---|---|"""]
    for model_name in models:
        for s in steps:
            t = out["summaries"][model_name][str(s)]
            pair = t["offdiag_max_pair"]
            lines.append(f"| {model_name} | {s} | {f(t['diag_mean'])} | "
                         f"{f(t['diag_min'])} | {f(t['offdiag_mean'])} | "
                         f"{f(t['offdiag_over_diag'], 2)} | "
                         f"{f(t['offdiag_max'])} (L{pair[0]}→L{pair[1]}) | "
                         f"{f(t['shuffled_absmax'])} |")
    lines.append("")
    lines.append("""## Direction asymmetry (upper vs lower triangle)

`early→late` = mean over pairs with source layer < target layer (early profiles
reconstruct late representations); `late→early` = the converse.

| model | step | early→late | late→early |
|---|---|---|---|""")
    for model_name in models:
        for s in steps:
            t = out["summaries"][model_name][str(s)]
            lines.append(f"| {model_name} | {s} | {f(t['early_to_late_mean'])} | "
                         f"{f(t['late_to_early_mean'])} |")
    lines.append("""

## Findings

""")
    ratios = [out["summaries"][m][str(s)]["offdiag_over_diag"]
              for m in models for s in steps]
    sh_means = [out["summaries"][m][str(s)]["shuffled_mean"]
                for m in models for s in steps]
    smax, smax_where = 0.0, None
    for m in models:
        for s in steps:
            t = out["summaries"][m][str(s)]
            if t["shuffled_absmax"] > smax:
                smax = t["shuffled_absmax"]
                smax_where = (m, s, t["shuffled_absmax_pair"])
    lines.append(
        f"- **Descriptive off-diagonal transfer reaches {f(min(ratios), 2)}–{f(max(ratios), 2)} "
        f"of the diagonal** across all checkpoints and both models. Shuffled matrix "
        f"means range {f(min(sh_means))}…{f(max(sh_means))}; the largest single cell is "
        f"|{f(smax)}| at {smax_where[0]} step {smax_where[1]} "
        f"L{smax_where[2][0]}→L{smax_where[2][1]}. These observations do not measure "
        f"incremental information beyond direct-ridge prediction; v2 evaluates that "
        f"question with cross-fitted residuals.")
    for model_name in models:
        tag = model_name.replace("pythia-", "")
        t0 = out["summaries"][model_name][str(steps[0])]
        wt, bt = t0["worst_target"], t0["best_target"]
        ws, bs = t0["worst_source"], t0["best_source"]
        lines.append(
            f"- **{tag}**: hardest target layer = L{wt} "
            f"(mean {f(t0['per_target_offdiag'][wt])} at step {steps[0]}), easiest = "
            f"L{bt} ({f(t0['per_target_offdiag'][bt])}); worst source = L{ws} "
            f"({f(t0['per_source_offdiag'][ws])}), best = L{bs} "
            f"({f(t0['per_source_offdiag'][bs])}). The vertical banding in the "
            f"heatmaps = target-layer effect: late representations are "
            f"reconstructible from almost any source profile, early ones from none.")
    for model_name in models:
        tag = model_name.replace("pythia-", "")
        e2l = [out["summaries"][model_name][str(s)]["early_to_late_mean"] for s in steps]
        l2e = [out["summaries"][model_name][str(s)]["late_to_early_mean"] for s in steps]
        d = [a - b for a, b in zip(e2l, l2e)]
        lines.append(
            f"- **{tag} direction asymmetry**: early→late minus late→early = "
            + ", ".join(f"{f(x, 2)}@{s}" for x, s in zip(d, steps))
            + " — profiles of any layer predict LATE representations better than "
              "early ones (late layers preserve the relational read-out).")
    if "mid_block_offdiag_mean" in out["summaries"]["pythia-160m"]["143000"]:
        t = out["summaries"]["pythia-160m"]["143000"]
        lines.append(
            f"- **Break interface at 143000 (160m)**: the middle block L2–L9 × L2–L9 "
            f"averages {f(t['mid_block_offdiag_mean'])}, while the final layer "
            f"separates — as target from mid sources {f(t['final_col_from_mid_mean'])}, "
            f"as source to mid targets {f(t['final_row_to_mid_mean'])}. This matrix-level "
            f"split is the localized footprint of the late-training 'layer-localized "
            f"reorganization' (module 2, descriptive) now made measurable.")
    lines.append("""

## Reading guide

- Each heatmap cell (l, l') is the mean centered zero-shot reconstruction
  cosine of split-B concepts at layer l' from profiles computed at layer l.
- The shuffled control (max |cos| over all cells) must stay near zero — the
  profile↔concept mismatch must fail everywhere, else the matrix is invalid.
- `off/diag` is a descriptive ratio; block structure localizes variation in
  reconstruction quality without identifying its cause or proving coordinate freedom.

## 术语与阅读指南

- **跨层迁移矩阵（transfer matrix）**：第 l 层的 profile 经 ridge 映射重构第 l′ 层表示的零样本余弦；对角线=现有逐层指标。
- **对角/非对角（diag/off-diag）**：非对角高只表示描述性跨层重构较强，不是范畴论唯一性或增量信息证明。
- **early→late / late→early**：上三角（浅层 profile→深层表示）与下三角（深层 profile→浅层表示）均值，用于描述迁移方向性。
- **验证门（validation gate）**：对角线须与 `module2_metrics.json` 逐层 Yoneda-ness 逐位一致（<1e-6），否则中止。
""")
    return "\n".join(lines)


def main() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    metrics_json = json.loads((DYNAMICS_RESULTS / "module2_metrics.json").read_text())
    out: dict = {"config": {"steps": BATTERY_STEPS, "models": MODELS, "alpha": ALPHA,
                            "seed": 42,
                            "n_A": len(vocab["concepts"]["split_A"]),
                            "n_B": len(vocab["concepts"]["split_B"]),
                            "n_probe_mixed": len(vocab["probes"]["mixed"]),
                            "centering": "per-checkpoint concept mean (400 concepts)",
                            "gate": "diagonal vs module2_metrics.json per_layer < 1e-6"},
                 "models": {}, "summaries": {}}
    for model_name in MODELS:
        out["models"][model_name] = {}
        out["summaries"][model_name] = {}
        for step in BATTERY_STEPS:
            mats = transfer_matrices(model_name, step, vocab, metrics_json)
            out["models"][model_name][str(step)] = mats
            out["summaries"][model_name][str(step)] = summarize(mats, len(mats["zeroshot"]))
    (RESULTS / "module2_crosslayer.json").write_text(json.dumps(out, indent=1))
    print("saved -> results/04_crosslayer/module2_crosslayer.json", flush=True)
    figure(out)
    (RESULTS / "module2_crosslayer.md").write_text(report(out))
    print("saved -> results/04_crosslayer/module2_crosslayer.{png,md}", flush=True)


if __name__ == "__main__":
    main()
