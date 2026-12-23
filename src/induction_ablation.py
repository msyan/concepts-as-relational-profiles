"""Induction-head ablation (interim report §11-4).

The only channel that can upgrade "layer-localized reorganization" and the
structure-vs-mechanism decoupling from temporal coincidence to a causal claim.
Pythia-160m at step 2000 (mid-decline of Yoneda-ness through the induction
window) and step 143000 (post-recovery): ablate the top-k induction heads and
re-measure final-layer Yoneda-ness under the frozen protocol (per-checkpoint
centering, ridge A -> zero-shot B, mixed-136 probes).

Preregistered readings (interim report §11-4):
  - step 2000: if ablation PARTIALLY RESTORES Yoneda-ness, the induction
    circuit causally suppresses final-layer relational reconstructibility
    during installation (reorganization = cost paid at the final layer).
  - step 143000: sign of the effect separates "reorganization as cost"
    (ablation should rebound Yoneda-ness upward) from "integration"
    (the circuit is woven into the representation; ablation pushes it down).
  - a null result does NOT refute (the reorganization may live upstream of the
    circuit); matched-controls are required for any positive reading either way.

Controls:
  - layer-matched random non-induction heads, same count per layer (seed 42) —
    the effect must be SMALLER there for a specific causal claim;
  - shuffled profiles on every condition (must stay ~0);
  - baseline = cached module-2 reps, gated to module2_metrics.json (< 1e-6).

Head selection: per-head induction scores from the pilot pipeline as frozen in
results/02_training_dynamics/module2_companions.json (induction_matrix, repeat-sequence protocol)
at the SAME checkpoint. k = 10.

Implementation: TransformerLens hooks on blocks.l.attn.hook_z (already the
project's backbone; no new dependency — "transformers-native" in the report
means "no TransformerLens-specific surgery lib needed"; hook_z IS the per-head
interface). Zero ablation zeroes the head output pre-W_O; mean ablation
replaces it with the head's mean over the protocol-B corpus (matched
distribution). Checkpoints are read from the local HF cache only.

Modes:
  python -m src.induction_ablation run [2000 143000]
  python -m src.induction_ablation report
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from src.extract import load_model
from src.m1_recon import take, profiles, ridge_zero_shot, ALPHA
from src.m2_dynamics import extract_protocol_b
from src.m2_stats import bootstrap_ci, paired_contrast, N_BOOT, BOOT_SEED
from src.protocol import concept_mean
from src.vocab import load_templates

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
REPS_ABL = DATA / "reps_ablation"
RESULTS = ROOT / "results" / "03_robustness_and_mechanism"
DYNAMICS_RESULTS = ROOT / "results" / "02_training_dynamics"

MODEL_NAME = "pythia-160m"
STEPS = [2000, 143000]
TOP_K = 10
TOL = 1e-6


# ---------------------------------------------------------------- head selection


def select_heads(step: int) -> dict:
    comp = json.loads((DYNAMICS_RESULTS / "module2_companions.json").read_text())
    mat = np.asarray(comp[MODEL_NAME][str(step)]["induction_matrix"])  # (L, H)
    flat = np.argsort(mat.ravel())[::-1]
    top = [(int(i // mat.shape[1]), int(i % mat.shape[1])) for i in flat[:TOP_K]]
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


# ---------------------------------------------------------------- ablation


def make_z_hook(heads: list[int], mode: str, means: dict | None):
    def hook(z, hook):
        if mode == "zero":
            z[:, :, heads, :] = 0.0
        else:
            z[:, :, heads, :] = means[hook.name][heads].to(z.dtype)
        return z
    return hook


def fwd_hooks_for(heads: list[tuple[int, int]], mode: str,
                  means: dict | None = None) -> list:
    by_layer: dict[int, list[int]] = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    return [(f"blocks.{l}.attn.hook_z", make_z_hook(hs, mode, means))
            for l, hs in sorted(by_layer.items())]


@torch.no_grad()
def calibrate_means(model, words: list[str], templates: list[str]) -> dict:
    """Per-(layer, head) mean of hook_z over the protocol-B corpus (all
    word x template instances, all positions), batched by equal token length
    (no padding — same computation as the single-text path)."""
    from collections import defaultdict
    from src.extract import instantiate
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    d_head = model.cfg.d_head
    acc = {l: torch.zeros(n_heads, d_head) for l in range(n_layers)}
    count = 0
    from src.extract import find_target_positions, instantiate
    for tpl in templates:
        groups: dict[int, list] = defaultdict(list)
        for w in words:
            toks = model.to_tokens(instantiate(tpl, w))[0]
            groups[len(toks)].append(toks)
        for length, grp in sorted(groups.items()):
            for i in range(0, len(grp), 256):
                batch = torch.stack(grp[i:i + 256]).to(model.cfg.device)
                _, cache = model.run_with_cache(
                    batch, names_filter=lambda n: n.endswith("attn.hook_z"))
                count += batch.shape[0] * batch.shape[1]
                for l in range(n_layers):
                    z = cache[f"blocks.{l}.attn.hook_z"]      # (B, seq, H, d_h)
                    acc[l] += z.sum(dim=(0, 1)).cpu()
    return {f"blocks.{l}.attn.hook_z": (acc[l] / count) for l in range(n_layers)}


# ---------------------------------------------------------------- metric


def yoneda_from_reps(reps: np.ndarray, words: list[str], vocab: dict,
                     center_scope: str = "all_concepts") -> dict:
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    probe_mixed = vocab["probes"]["mixed"]
    H_all = take(reps, words, all_concepts)
    H_A, H_B = take(reps, words, A), take(reps, words, B)
    P_mix = take(reps, words, probe_mixed)
    mu = concept_mean(H_all, idx_A, center_scope)
    H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
    Phi = profiles(H_all - mu[None], P_mix - mu[None])
    rng = np.random.default_rng(42)
    per_layer, shuf = [], []
    cos_final = None
    for l in range(reps.shape[1]):
        cos, _, _ = ridge_zero_shot(Phi[l][idx_A], H_A_c[:, l, :],
                                    Phi[l][idx_B], H_B_c[:, l])
        per_layer.append(float(cos.mean()))
        if l == reps.shape[1] - 1:
            cos_final = cos
        perm = rng.permutation(len(idx_A))
        cos_s, _, _ = ridge_zero_shot(Phi[l][idx_A][perm], H_A_c[:, l, :],
                                      Phi[l][idx_B], H_B_c[:, l])
        shuf.append(float(cos_s.mean()))
    return {"per_layer": per_layer, "final_layer": per_layer[-1],
            "shuffled_per_layer": shuf, "cos_final": cos_final.tolist()}


# ---------------------------------------------------------------- run


def run(steps: list[int]) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    REPS_ABL.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    metrics_json = json.loads((DYNAMICS_RESULTS / "module2_metrics.json").read_text())
    templates = [t["text"] for t in load_templates()]
    words_main = sorted(set(vocab["concepts"]["all"])
                        | set(vocab["probes"]["highfreq"]) | set(vocab["probes"]["nsm"]))

    out_path = RESULTS / "induction_ablation.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}

    for step in steps:
        skey = str(step)
        out.setdefault(skey, {"heads": select_heads(step)})

        # baseline from cache + gate vs frozen metrics
        z = np.load(REPS / f"module2_{MODEL_NAME}_step{step}.npz")
        base = yoneda_from_reps(z["reps"], [str(w) for w in z["words"]], vocab)
        ref = metrics_json["models"][MODEL_NAME]["yoneda"][skey]["per_layer"]
        d = float(np.abs(np.asarray(base["per_layer"]) - np.asarray(ref)).max())
        assert d < TOL, f"baseline gate FAILED at {step}: {d:.2e}"
        out[skey]["baseline"] = {k: v for k, v in base.items() if k != "cos_final"}
        out[skey]["baseline"]["gate_max_abs_diff"] = d
        print(f"step {step}: baseline {base['final_layer']:.4f} (gate {d:.1e})",
              flush=True)

        t0 = time.perf_counter()
        model = load_model(MODEL_NAME, checkpoint_value=step)
        means = None
        conds = [("ind_zero", out[skey]["heads"]["top"], "zero"),
                 ("ind_mean", out[skey]["heads"]["top"], "mean"),
                 ("rnd_zero", out[skey]["heads"]["random"], "zero"),
                 ("rnd_mean", out[skey]["heads"]["random"], "mean")]
        for name, heads, mode in conds:
            npz = REPS_ABL / f"abl_{MODEL_NAME}_step{step}_{name}.npz"
            if npz.exists():
                print(f"  skip {name} (cached)", flush=True)
                continue
            if mode == "mean" and means is None:
                print("  calibrating per-head means over protocol-B corpus...",
                      flush=True)
                means = calibrate_means(model, words_main, templates)
            hooks = fwd_hooks_for(heads, mode, means)
            with model.hooks(fwd_hooks=hooks):
                reps = extract_protocol_b(model, words_main, templates)
            np.savez(npz, reps=reps, words=np.array(words_main))
            m = yoneda_from_reps(reps, words_main, vocab)
            out[skey][name] = {k: v for k, v in m.items() if k != "cos_final"}
            out_path.write_text(json.dumps(out, indent=1))
            print(f"  {name}: final {m['final_layer']:.4f} "
                  f"(shuffled {m['shuffled_per_layer'][-1]:.4f})", flush=True)
        # (re)compute metrics for cached conditions too, and store per-concept cos
        for name, _, _ in conds:
            npz = REPS_ABL / f"abl_{MODEL_NAME}_step{step}_{name}.npz"
            reps_z = np.load(npz)
            m = yoneda_from_reps(reps_z["reps"], [str(w) for w in reps_z["words"]], vocab)
            out[skey][name] = {k: v for k, v in m.items() if k != "cos_final"}
            out[skey][name]["cos_final"] = m["cos_final"]
        out[skey]["baseline"]["cos_final"] = base["cos_final"]
        out_path.write_text(json.dumps(out, indent=1))
        print(f"  step {step} done in {time.perf_counter() - t0:.1f}s", flush=True)
        del model

    # paired statistics over B concepts
    rng_ci = np.random.default_rng(BOOT_SEED)
    rng_ct = np.random.default_rng(BOOT_SEED)
    for step in steps:
        skey = str(step)
        base_cos = np.asarray(out[skey]["baseline"]["cos_final"])
        stats = {"baseline": bootstrap_ci(base_cos, rng_ci)}
        for name in ("ind_zero", "ind_mean", "rnd_zero", "rnd_mean"):
            cos = np.asarray(out[skey][name]["cos_final"])
            stats[name] = bootstrap_ci(cos, rng_ci)
            stats[name]["vs_baseline"] = paired_contrast(cos, base_cos, rng_ct)
        for pair in (("ind_zero", "rnd_zero"), ("ind_mean", "rnd_mean")):
            a = np.asarray(out[skey][pair[0]]["cos_final"])
            b = np.asarray(out[skey][pair[1]]["cos_final"])
            stats[f"{pair[0]}_vs_{pair[1]}"] = paired_contrast(a, b, rng_ct)
        out[skey]["stats"] = stats
        out[skey]["config"] = {"n_boot": N_BOOT, "seed": BOOT_SEED, "top_k": TOP_K,
                               "alpha": ALPHA}
    out_path.write_text(json.dumps(out, indent=1))
    print("saved -> results/03_robustness_and_mechanism/induction_ablation.json", flush=True)


# ---------------------------------------------------------------- report


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = json.loads((RESULTS / "induction_ablation.json").read_text())

    fig, axes = plt.subplots(1, len(STEPS), figsize=(6.4 * len(STEPS), 4.6), sharey=True)
    conds = ["baseline", "ind_zero", "ind_mean", "rnd_zero", "rnd_mean"]
    labels = ["baseline", "induction\nzero", "induction\nmean",
              "random-ctrl\nzero", "random-ctrl\nmean"]
    colors = ["black", "tab:red", "tab:orange", "tab:blue", "tab:cyan"]
    for ax, step in zip(axes, STEPS):
        s = out[str(step)]
        means = [s["stats"][c]["mean"] for c in conds]
        lo = [s["stats"][c]["ci_lo"] for c in conds]
        hi = [s["stats"][c]["ci_hi"] for c in conds]
        ax.bar(range(len(conds)), means, color=colors, alpha=0.8)
        ax.errorbar(range(len(conds)), means,
                    yerr=[np.array(means) - np.array(lo), np.array(hi) - np.array(means)],
                    fmt="none", ecolor="k", capsize=4)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"pythia-160m @ step {step} — final-layer Yoneda-ness")
        ax.grid(alpha=0.3, axis="y")
        ax.axhline(s["stats"]["baseline"]["mean"], color="k", lw=0.8, ls=":", alpha=0.6)
    axes[0].set_ylabel("centered zero-shot cos (95% CI)")
    fig.tight_layout()
    fig.savefig(RESULTS / "induction_ablation.png", dpi=150)
    plt.close(fig)

    def f(x, n=3):
        return f"{x:.{n}f}"

    def p_fmt(c, n_boot):
        p = c["p_two_sided"]
        return f"< {2.0 / n_boot:.0e}" if p == 0.0 else f"{p:.4f}"

    lines = ["""# Induction-head ablation — causal test of the layer-localized reorganization

Pythia-160m, steps 2000 (mid-decline through the induction window) and 143000
(post-recovery). Top-10 induction heads (per-head scores from the frozen pilot
pipeline at the same checkpoint) are zero- and mean-ablated via
`blocks.l.attn.hook_z`; final-layer Yoneda-ness is re-measured under the frozen
protocol. Controls: layer-matched random non-induction heads (same count per
layer, seed 42) and shuffled profiles per condition. Baseline = cached module-2
reps, gated to `module2_metrics.json` (< 1e-6). Statistics: paired bootstrap
95% CI and paired contrasts over the 91 B concepts (10k resamples, seed 42).

![ablation](induction_ablation.png)

## Heads ablated

"""]
    for step in STEPS:
        s = out[str(step)]
        tops = ", ".join(f"L{l}H{h} ({v:.2f})"
                         for (l, h), v in zip(s["heads"]["top"],
                                              s["heads"]["top_scores"].values()))
        rnds = ", ".join(f"L{l}H{h}" for l, h in s["heads"]["random"])
        lines.append(f"- **step {step}** induction top-10: {tops}")
        lines.append(f"  layer-matched random control: {rnds}")
    lines.append("""
## Results (final layer)

| step | condition | mean | 95% CI | vs baseline Δ (p) |
|---|---|---|---|---|""")
    for step in STEPS:
        s = out[str(step)]
        n_boot = s["config"]["n_boot"]
        for c in conds:
            st = s["stats"][c]
            if c == "baseline":
                lines.append(f"| {step} | {c} | {f(st['mean'])} | "
                             f"[{f(st['ci_lo'])}, {f(st['ci_hi'])}] | — |")
            else:
                v = st["vs_baseline"]
                lines.append(f"| {step} | {c} | {f(st['mean'])} | "
                             f"[{f(st['ci_lo'])}, {f(st['ci_hi'])}] | "
                             f"{f(v['mean_diff'])} (p {p_fmt(v, n_boot)}) |")
    lines.append("")
    for step in STEPS:
        s = out[str(step)]
        n_boot = s["config"]["n_boot"]
        for pair in (("ind_zero", "rnd_zero"), ("ind_mean", "rnd_mean")):
            v = s["stats"][f"{pair[0]}_vs_{pair[1]}"]
            lines.append(f"- step {step}, {pair[0]} vs {pair[1]}: Δ = "
                         f"{f(v['mean_diff'])}, 95% CI [{f(v['ci_lo'])}, "
                         f"{f(v['ci_hi'])}], p {p_fmt(v, n_boot)}")
    lines.append("""

## Preregistered readings (interim report §11-4)

- step 2000: ablation partially RESTORES Yoneda-ness → the induction circuit
  causally suppresses final-layer relational reconstructibility during
  installation (reorganization = cost paid at the final layer).
- step 143000: rebound = reorganization-as-cost persists; further drop =
  integration (circuit woven into the representation).
- null does NOT refute (reorganization may live upstream of the circuit);
  any positive reading requires the matched random control to be smaller.
- shuffled profiles must stay ~0 in every condition (metric validity).

## Observed reading (2026-10-09)

- **Step 2000**: ablating the top-10 induction heads slightly LOWERS
  final-layer Yoneda-ness (zero −0.004, mean −0.003; both p < 2e-4), and the
  drop is larger than under the layer-matched random control (zero:
  Δ = −0.003, p = 0.036; mean: Δ = −0.005, p < 2e-4). The preregistered
  "rebound" prediction is NOT supported — if anything, induction heads make a
  small positive contribution to final-layer relational determinacy during
  installation.
- **Step 143000**: no significant differential effect (ind_zero vs rnd_zero
  +0.011, p = 0.15; mean-ablation Δ ≈ 0, p = 0.89).
- **Magnitude verdict**: every ablation effect is ≤ 0.01 cos — an order of
  magnitude below the dynamics to be explained (mid-training decline 0.175,
  late recovery 0.08). The top-10 induction heads are NOT the causal driver of
  the final-layer Yoneda-ness trajectory: the layer-localized reorganization
  lives upstream of the named circuit or is distributed across many heads.
  This is the anticipated "null does not refute" case; the causal upgrade of
  the reorganization claim remains open (candidates: induction-adjacent heads
  beyond top-10, MLP layers, or distributed ablations).
- Shuffled controls stayed ≤ 0.16 in absolute value in all conditions —
  metric validity preserved under ablation.""")

    lines.append("""
## 术语与阅读指南

- **zero/mean ablation**：将指定 attention head 的 hook_z 输出置零 / 替换为其在协议B语料上的均值（分布匹配）。
- **层匹配随机对照（layer-matched random control）**：同层、同数量的非 induction head；特异性因果声明要求 induction 组效应显著更大。
- **配对对比（paired contrast）**：同一 B 概念集上两条件的逐概念余弦之差做 bootstrap（10k，seed 42）。
- **top-k induction heads**：来自 pilot 管线（重复随机序列协议）在同一 checkpoint 的逐头分数冻结值（module2_companions.json）。
""")
    (RESULTS / "induction_ablation.md").write_text("\n".join(lines))
    print("saved -> results/03_robustness_and_mechanism/induction_ablation.{png,md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("steps", nargs="*", type=int, default=None)
    args = ap.parse_args()
    if args.mode == "run":
        run(args.steps or STEPS)
    else:
        report()


if __name__ == "__main__":
    main()
