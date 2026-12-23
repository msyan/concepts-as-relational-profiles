"""Top-k scan of induction-head ablation @2000 (review §13-4, Q5).

The frozen top-10 result (`induction_ablation.*`) is left untouched. This
scans k in {1, 5, 30} at step 2000 (the mid-decline point where the frozen
top-10 ablation showed the small specific effect) with the same protocol:
zero/mean ablation via hook_z, layer-matched random non-induction controls,
baseline from cached module-2 reps gated to module2_metrics.json (< 1e-6),
paired bootstrap over the 91 B concepts (10k, seed 42). The frozen k=10 @2000
numbers are quoted into the scan table for reference.

Outputs: results/03_robustness_and_mechanism/induction_ablation_topk.{json,png,md}.
Run: python -m src.induction_ablation_topk
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.extract import load_model
from src.m2_dynamics import extract_protocol_b
from src.m2_stats import bootstrap_ci, paired_contrast, N_BOOT, BOOT_SEED
from src.induction_ablation import (calibrate_means, fwd_hooks_for,
                                    yoneda_from_reps)
from src.vocab import load_templates

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
REPS_ABL = DATA / "reps_ablation"
RESULTS = ROOT / "results" / "03_robustness_and_mechanism"
DYNAMICS_RESULTS = ROOT / "results" / "02_training_dynamics"

MODEL_NAME = "pythia-160m"
STEP = 2000
KS = [1, 5, 30]
TOL = 1e-6


def select_heads_k(step: int, k: int) -> dict:
    """Top-k induction heads + layer-matched random controls (same construction
    as the frozen top-10 selection in src/induction_ablation.py)."""
    comp = json.loads((DYNAMICS_RESULTS / "module2_companions.json").read_text())
    mat = np.asarray(comp[MODEL_NAME][str(step)]["induction_matrix"])  # (L, H)
    flat = np.argsort(mat.ravel())[::-1]
    top = [(int(i // mat.shape[1]), int(i % mat.shape[1])) for i in flat[:k]]
    top_set = set(top)
    rng = np.random.default_rng(42)
    rnd = []
    for l in range(mat.shape[0]):
        n_l = sum(1 for h in top if h[0] == l)
        if n_l == 0:
            continue
        cands = [h for h in range(mat.shape[1]) if (l, h) not in top_set]
        pick = rng.choice(cands, size=min(n_l, len(cands)), replace=False)
        rnd += [(l, int(h)) for h in pick]
    return {"top": top, "random": rnd,
            "top_scores": {f"L{l}H{h}": float(mat[l, h]) for l, h in top}}


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    metrics_json = json.loads((DYNAMICS_RESULTS / "module2_metrics.json").read_text())
    templates = [t["text"] for t in load_templates()]
    words_main = sorted(set(vocab["concepts"]["all"])
                        | set(vocab["probes"]["highfreq"]) | set(vocab["probes"]["nsm"]))

    # sanity: k=10 selection must reproduce the frozen top-10 @2000
    frozen_top = json.loads((RESULTS / "induction_ablation.json").read_text())
    frozen_set = {tuple(x) for x in frozen_top[str(STEP)]["heads"]["top"]}
    mine10 = set(select_heads_k(STEP, 10)["top"])
    assert mine10 == frozen_set, "k=10 selection diverges from the frozen top-10"
    print("sanity: k=10 selection == frozen top-10 @2000", flush=True)

    # baseline from cache + gate
    z = np.load(REPS / f"module2_{MODEL_NAME}_step{STEP}.npz")
    base = yoneda_from_reps(z["reps"], [str(w) for w in z["words"]], vocab)
    ref = metrics_json["models"][MODEL_NAME]["yoneda"][str(STEP)]["per_layer"]
    d = float(np.abs(np.asarray(base["per_layer"]) - np.asarray(ref)).max())
    assert d < TOL, f"baseline gate FAILED: {d:.2e}"
    print(f"baseline {base['final_layer']:.4f} (gate {d:.1e})", flush=True)

    out_path = RESULTS / "induction_ablation_topk.json"
    out: dict = json.loads(out_path.read_text()) if out_path.exists() else {}
    out["config"] = {"model": MODEL_NAME, "step": STEP, "ks": KS, "alpha": 1.0,
                     "seed": 42, "n_boot": N_BOOT,
                     "frozen_k10_source": "results/03_robustness_and_mechanism/induction_ablation.json"}

    model = load_model(MODEL_NAME, checkpoint_value=STEP)
    means = None
    rng_ci = np.random.default_rng(BOOT_SEED)
    rng_ct = np.random.default_rng(BOOT_SEED)
    for k in KS:
        kkey = str(k)
        out.setdefault(kkey, {"heads": select_heads_k(STEP, k)})
        heads = out[kkey]["heads"]
        conds = [("ind_zero", heads["top"], "zero"),
                 ("ind_mean", heads["top"], "mean"),
                 ("rnd_zero", heads["random"], "zero"),
                 ("rnd_mean", heads["random"], "mean")]
        for name, hds, mode in conds:
            npz = REPS_ABL / f"abl_{MODEL_NAME}_step{STEP}_k{k}_{name}.npz"
            if not npz.exists():
                if mode == "mean" and means is None:
                    print("  calibrating per-head means...", flush=True)
                    means = calibrate_means(model, words_main, templates)
                hooks = fwd_hooks_for(hds, mode, means)
                t0 = time.perf_counter()
                with model.hooks(fwd_hooks=hooks):
                    reps = extract_protocol_b(model, words_main, templates)
                np.savez(npz, reps=reps, words=np.array(words_main))
                print(f"  k={k} {name}: extracted ({time.perf_counter()-t0:.0f}s)",
                      flush=True)
            reps_z = np.load(npz)
            m = yoneda_from_reps(reps_z["reps"], [str(w) for w in reps_z["words"]],
                                 vocab)
            out[kkey][name] = {"final_layer": m["final_layer"],
                               "shuffled_final": m["shuffled_per_layer"][-1],
                               "cos_final": m["cos_final"]}
            print(f"  k={k} {name}: final {m['final_layer']:.4f} "
                  f"(shuffled {m['shuffled_per_layer'][-1]:.4f})", flush=True)

        base_cos = np.asarray(base["cos_final"])
        stats = {}
        for name, _, _ in conds:
            cos = np.asarray(out[kkey][name]["cos_final"])
            stats[name] = bootstrap_ci(cos, rng_ci)
            stats[name]["vs_baseline"] = paired_contrast(cos, base_cos, rng_ct)
        for pair in (("ind_zero", "rnd_zero"), ("ind_mean", "rnd_mean")):
            a = np.asarray(out[kkey][pair[0]]["cos_final"])
            b = np.asarray(out[kkey][pair[1]]["cos_final"])
            stats[f"{pair[0]}_vs_{pair[1]}"] = paired_contrast(a, b, rng_ct)
        out[kkey]["stats"] = stats
        out_path.write_text(json.dumps(out, indent=1))
    del model

    # frozen k=10 quoted for the scan view
    fz = frozen_top[str(STEP)]
    out["frozen_k10"] = {
        "baseline_mean": fz["stats"]["baseline"]["mean"],
        "ind_zero": {"mean": fz["stats"]["ind_zero"]["mean"],
                     "vs_baseline": fz["stats"]["ind_zero"]["vs_baseline"]},
        "ind_mean": {"mean": fz["stats"]["ind_mean"]["mean"],
                     "vs_baseline": fz["stats"]["ind_mean"]["vs_baseline"]},
        "ind_zero_vs_rnd_zero": fz["stats"]["ind_zero_vs_rnd_zero"],
        "ind_mean_vs_rnd_mean": fz["stats"]["ind_mean_vs_rnd_mean"]}
    out_path.write_text(json.dumps(out, indent=1))
    print("saved -> results/03_robustness_and_mechanism/induction_ablation_topk.json", flush=True)
    figure(out)
    (RESULTS / "induction_ablation_topk.md").write_text(report(out, base))
    print("saved -> results/03_robustness_and_mechanism/induction_ablation_topk.{png,md}", flush=True)


def figure(out: dict) -> None:
    ks = sorted([str(k) for k in out["config"]["ks"]] + ["10"], key=int)
    base_mean = out["frozen_k10"]["baseline_mean"]

    def get(k, cond):
        if k == "10":
            return out["frozen_k10"][cond]["mean"]
        return out[k]["stats"][cond]["mean"]

    def getdiff(k, cond):
        if k == "10":
            return out["frozen_k10"][cond]["vs_baseline"]["mean_diff"]
        return out[k]["stats"][cond]["vs_baseline"]["mean_diff"]

    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.axhline(0, color="k", lw=0.8)
    for cond, color, marker in (("ind_zero", "tab:red", "o"),
                                ("ind_mean", "tab:orange", "s")):
        ax.plot(x, [getdiff(k, cond) for k in ks], marker + "-", color=color,
                label=f"induction {cond[-4:]} Δ vs baseline")
    for k in ks:
        pass
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylabel("Δ final-layer Yoneda-ness vs baseline")
    ax.set_title(f"Top-k induction-head ablation @ step {out['config']['step']} "
                 f"(baseline {base_mean:.3f})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "induction_ablation_topk.png", dpi=150)
    plt.close(fig)


def report(out: dict, base: dict) -> str:
    def f(x, n=4):
        return f"{x:.{n}f}"

    def p_fmt(c):
        p = c["p_two_sided"]
        return "< 2e-4" if p == 0.0 else f"{p:.4f}"

    ks = sorted([str(k) for k in out["config"]["ks"]] + ["10"], key=int)
    lines = [f"""# Top-k scan of induction-head ablation @ step {out['config']['step']} (Q5)

Reviewer Q5 follow-up: the frozen causal test ablated only the top-10 induction
heads. This scan repeats the protocol at k = 1, 5, 30 (same checkpoint, same
layer-matched random controls, same paired bootstrap; frozen k=10 quoted for
reference). Baseline = cached module-2 reps, gated to module2_metrics.json.
Sanity: this script's k=10 head selection reproduces the frozen top-10 set.

![topk](induction_ablation_topk.png)

Baseline final-layer Yoneda-ness @ {out['config']['step']}: **{f(base['final_layer'])}**

| k | condition | mean | Δ vs baseline | 95% CI | p |
|---|---|---|---|---|---|"""]
    for k in ks:
        for cond in ("ind_zero", "ind_mean"):
            if k == "10":
                st = out["frozen_k10"][cond]
                diff = st["vs_baseline"]["mean_diff"]
                ci = [st["vs_baseline"]["ci_lo"], st["vs_baseline"]["ci_hi"]]
                p = st["vs_baseline"]["p_two_sided"]
                pstr = "< 2e-4" if p == 0.0 else f"{p:.4f}"
                lines.append(f"| {k} (frozen) | {cond} | {f(st['mean'])} | "
                             f"{f(diff)} | [{f(ci[0])}, {f(ci[1])}] | {pstr} |")
            else:
                st = out[k]["stats"][cond]
                v = st["vs_baseline"]
                lines.append(f"| {k} | {cond} | {f(st['mean'])} | {f(v['mean_diff'])} | "
                             f"[{f(v['ci_lo'])}, {f(v['ci_hi'])}] | {p_fmt(v)} |")
    lines.append("\n## Specificity (induction vs layer-matched random, same mode)\n")
    lines.append("| k | mode | Δ (ind − rnd) | 95% CI | p |")
    lines.append("|---|---|---|---|---|")
    for k in ks:
        for mode in ("zero", "mean"):
            if k == "10":
                v = out["frozen_k10"][f"ind_{mode}_vs_rnd_{mode}"]
            else:
                v = out[k]["stats"][f"ind_{mode}_vs_rnd_{mode}"]
            pstr = "< 2e-4" if v["p_two_sided"] == 0.0 else f"{v['p_two_sided']:.4f}"
            lines.append(f"| {k} | {mode} | {f(v['mean_diff'])} | "
                         f"[{f(v['ci_lo'])}, {f(v['ci_hi'])}] | {pstr} |")
    lines.append("""

## Reading guide

- The question (Q5): does the small specific effect found at k=10 (ablation
  LOWERS Yoneda-ness by ~0.004 at step 2000) concentrate in the top-1 head,
  or grow with k? And does the magnitude verdict (all effects ≤ 0.01 cos, an
  order of magnitude below the 0.175 mid-training decline) survive the scan?
- Random controls are layer-matched per k (same count per layer, seed 42);
  the k=30 random set can coincide with low-scoring induction-adjacent heads
  (31st+), shrinking the contrast — read ind-vs-rnd at k=30 with that caveat.
- Shuffled-profile controls per condition are in the json (`shuffled_final`).

## 术语与阅读指南

- **top-k 扫描**：归纳头消融强度按 k 扫描，检验冻结的 top-10 结论对小头子集选择的稳健性。
- **量级裁决（magnitude verdict）**：所有消融效应相对待解释动力学（降 0.175）的占比；≤0.01 即小一个数量级。
""")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
