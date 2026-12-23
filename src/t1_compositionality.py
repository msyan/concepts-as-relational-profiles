"""Boundary test T1 — relational compositionality (interim report §8 T1, §11-3).

The mixed-route terminology (relational determinacy, Yoneda-inspired) claims the
representation space realizes a FRAGMENT of enriched (Lawvere) Yoneda: objects
as points, homs as distances, composition degenerating to the triangle
inequality. T1 probes the boundary of that fragment: are relational directions
COMPOSABLE? For WordNet hypernym chains (low -> mid -> top, e.g.
terrier -> dog -> animal), estimate each level's relation direction from many
independent pairs (d1 = mean unit offset low->mid, d2 = mean unit offset
mid->top; >= 20 pairs per level) and test whether d1 + d2 matches the
cross-level direction d12 of HELD-OUT chains. The raw offset identity
((h_mid - h_low) + (h_top - h_mid) = h_top - h_low) is trivially true for the
same words, so estimation pairs and evaluation chains are disjoint by
construction (2-fold split of the chain set, seed 42). A failure reads as
"relational determinacy without composition (Yoneda fragment without a
category)"; a success means the representation geometry carries weak category
structure.

Chain harvest: for each of the 400 frozen concepts, the first WordNet noun
synset's hypernym DAG is walked breadth-first; mid = nearest single-token
ancestor, top = the next one (levels = successive single-token hypernym steps).
First-synset sense noise is accepted as fixed-protocol conservatism (it dilutes
the hypothesized effect). Frozen to data/t1_chains.json.

Centering: offsets are invariant to the per-checkpoint concept mean by
construction ((a - mu) - (b - mu) = a - b), so T1 needs no centering decision.

Controls: per-level partial baselines cos(d1, d12), cos(d2, d12); random
control = same procedure with directions estimated from random word pairs
(20 draws, seed 42), expected ~0.

Outputs: data/t1_chains.json, data/reps_t1/*.npz (supplementary hypernym reps,
protocol-B batched extraction with the m2 numerical-equivalence gate),
results/05_compositionality/module2_compositionality.{json,png,md}.

Modes:
  python -m src.t1_compositionality harvest   # needs NLTK wordnet + pythia tokenizer
  python -m src.t1_compositionality extract [pythia-160m] [steps...]
  python -m src.t1_compositionality metrics
  python -m src.t1_compositionality report
"""

import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

import numpy as np

from src.extract import load_model
from src.m1_recon import take
from src.m2_dynamics import STEPS, MODELS, extract_protocol_b
from src.m2_vocab import fast_filter_spaced
from src.vocab import load_templates

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
REPS_T1 = DATA / "reps_t1"
RESULTS = ROOT / "results" / "05_compositionality"
DYNAMICS_RESULTS = ROOT / "results" / "02_training_dynamics"

N_RANDOM_DRAWS = 20
MIN_PAIRS_PER_LEVEL = 20                     # interim report §11-3 requirement


# ---------------------------------------------------------------- harvest


def single_token_ancestors(syn, max_depth: int = 8) -> list[tuple[int, str, str]]:
    """BFS up the hypernym DAG; keep first-lemma single-word (alpha) ancestors,
    nearest first. Returns [(distance, lemma, synset_name), ...]."""
    seen, out, frontier = {syn}, [], [syn]
    depth = 0
    while frontier and depth < max_depth:
        nxt = []
        for s in frontier:
            for h in s.hypernyms():
                if h in seen:
                    continue
                seen.add(h)
                lem = h.lemma_names()[0]
                if lem.isalpha():
                    out.append((depth + 1, lem, h.name()))
                nxt.append(h)
        frontier = nxt
        depth += 1
    return out


def harvest() -> None:
    from nltk.corpus import wordnet as wn

    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    concepts = vocab["concepts"]["all"]

    # any pythia checkpoint gives the same tokenizer; cached one (m2_vocab rule)
    model = load_model("pythia-160m", checkpoint_value=143000)

    raw_chains, no_synset, no_chain = [], [], []
    for w in concepts:
        ss = wn.synsets(w, pos=wn.NOUN)
        if not ss:
            no_synset.append(w)
            continue
        anc = single_token_ancestors(ss[0])
        if len(anc) < 2:
            no_chain.append(w)
            continue
        raw_chains.append({"low": w, "mid": anc[0][1], "top": anc[1][1],
                           "low_synset": ss[0].name(),
                           "mid_synset": anc[0][2], "top_synset": anc[1][2],
                           "mid_dist": anc[0][0], "top_dist": anc[1][0]})

    # tokenizer filter: all three words must be pythia spaced-single-token
    words_needed = sorted({c[k] for c in raw_chains for k in ("low", "mid", "top")})
    ok = fast_filter_spaced(model, words_needed)
    chains = [c for c in raw_chains
              if ok[c["low"]] and ok[c["mid"]] and ok[c["top"]]
              and len({c["low"], c["mid"], c["top"]}) == 3]
    rejected_tok = [c for c in raw_chains if c not in chains]

    # 2-fold split (seed 42)
    idx = list(range(len(chains)))
    random.Random(42).shuffle(idx)
    half = len(idx) // 2
    folds = {"fold0": sorted(idx[:half]), "fold1": sorted(idx[half:])}

    union_m2 = set(concepts) | set(vocab["probes"]["highfreq"]) | set(vocab["probes"]["nsm"])
    supplementary = sorted({w for w in words_needed if ok[w]} - union_m2)

    out = {
        "metadata": {
            "created": str(date.today()), "seed": 42,
            "source": "NLTK WordNet: first noun synset per concept, BFS hypernym "
                      "walk; mid = nearest single-token ancestor, top = next one",
            "tokenizer_filter": "pythia spaced-form single-token (fast_filter_spaced)",
            "folds": "2-fold split of chain indices, random.Random(42)",
            "sense_noise": "first-synset heuristic; noise accepted as "
                           "fixed-protocol conservatism (dilutes the effect)",
        },
        "chains": chains,
        "folds": folds,
        "supplementary_words": supplementary,
        "rejected": {"no_noun_synset": no_synset,
                     "fewer_than_2_single_token_ancestors": no_chain,
                     "tokenizer": [c["low"] for c in rejected_tok]},
    }
    (DATA / "t1_chains.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    n_pairs_1 = len({(chains[i]["low"], chains[i]["mid"]) for f in folds.values() for i in f})
    print(f"chains: {len(chains)} (from {len(raw_chains)} raw; "
          f"rejected: {len(no_synset)} no-synset, {len(no_chain)} short-path, "
          f"{len(rejected_tok)} tokenizer)")
    print(f"unique level-1 pairs: {n_pairs_1}; "
          f"fold sizes: {[len(v) for v in folds.values()]}")
    print(f"supplementary words to extract: {len(supplementary)}")
    for c in random.Random(42).sample(chains, min(10, len(chains))):
        print(f"  e.g. {c['low']} -> {c['mid']} -> {c['top']}")


# ---------------------------------------------------------------- extraction


def extract(model_name: str, steps: list[int]) -> None:
    import torch
    torch.manual_seed(42)
    np.random.seed(42)
    REPS_T1.mkdir(parents=True, exist_ok=True)
    chains = json.loads((DATA / "t1_chains.json").read_text())
    words = chains["supplementary_words"]
    templates = [t["text"] for t in load_templates()]
    print(f"{model_name}: {len(words)} supplementary words x {len(templates)} templates",
          flush=True)
    for step in steps:
        npz_path = REPS_T1 / f"t1_{model_name}_step{step}.npz"
        if npz_path.exists():
            print(f"skip {model_name} step {step} (already done)", flush=True)
            continue
        t0 = time.perf_counter()
        model = load_model(model_name, checkpoint_value=step)
        reps = extract_protocol_b(model, words, templates)
        np.savez(npz_path, reps=reps, words=np.array(words))
        print(f"  {model_name} step {step}: reps {reps.shape}, "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
        del model


# ---------------------------------------------------------------- metrics


def load_union_reps(model_name: str, step: int):
    z = np.load(REPS / f"module2_{model_name}_step{step}.npz")
    reps, words = z["reps"], [str(w) for w in z["words"]]
    t1 = np.load(REPS_T1 / f"t1_{model_name}_step{step}.npz")
    reps = np.concatenate([reps, t1["reps"]], axis=0)
    words += [str(w) for w in t1["words"]]
    assert len(words) == len(set(words)), "word collision between module2 and t1 reps"
    return reps, words


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (unit(a) * unit(b)).sum(-1)


def fold_score(H, ch, est_idx, eval_idx, rng) -> dict:
    """H: (n_words, d) reps at one layer. ch: chains as index triples."""
    lo, mid, top = ch[..., 0], ch[..., 1], ch[..., 2]
    d1 = unit(H[mid[est_idx]] - H[lo[est_idx]]).mean(axis=0)
    d2 = unit(H[top[est_idx]] - H[mid[est_idx]]).mean(axis=0)
    u12 = unit(H[top[eval_idx]] - H[lo[eval_idx]])              # (n_eval, d)
    comp = cos(d1 + d2, u12)
    b1 = cos(d1, u12)
    b2 = cos(d2, u12)
    # random control: same counts of random pairs, R draws
    n_words = H.shape[0]
    rand = []
    for _ in range(N_RANDOM_DRAWS):
        i1 = rng.integers(0, n_words, size=(len(est_idx), 2))
        i2 = rng.integers(0, n_words, size=(len(est_idx), 2))
        r1 = unit(H[i1[:, 1]] - H[i1[:, 0]]).mean(axis=0)
        r2 = unit(H[i2[:, 1]] - H[i2[:, 0]]).mean(axis=0)
        rand.append(cos(r1 + r2, u12).mean())
    return {"comp": float(comp.mean()), "base_d1": float(b1.mean()),
            "base_d2": float(b2.mean()), "random": float(np.mean(rand)),
            "comp_per_chain": comp.tolist()}


def metrics() -> None:
    chains_d = json.loads((DATA / "t1_chains.json").read_text())
    chains, folds = chains_d["chains"], chains_d["folds"]
    metrics_json = json.loads((DYNAMICS_RESULTS / "module2_metrics.json").read_text())
    assert all(len(v) >= MIN_PAIRS_PER_LEVEL for v in folds.values()), \
        "fewer than 20 estimation chains in a fold"

    out: dict = {"config": {
        "steps": STEPS, "models": MODELS, "seed": 42,
        "n_chains": len(chains), "fold_sizes": [len(v) for v in folds.values()],
        "n_random_draws": N_RANDOM_DRAWS,
        "centering": "none needed: offsets are invariant to the concept mean",
        "headline": "final layer",
        "metric": "cos(d1+d2, d12) on held-out chains, 2-fold; d1/d2 = mean unit "
                  "offsets per level on the estimation fold"},
        "models": {}}

    for model_name in MODELS:
        m: dict = {}
        for step in STEPS:
            reps, words = load_union_reps(model_name, step)
            n_layers = reps.shape[1]
            ch = np.array([[words.index(c["low"]), words.index(c["mid"]),
                            words.index(c["top"])] for c in chains])
            rng = np.random.default_rng(42)
            per_layer = []
            for l in range(n_layers):
                H = reps[:, l, :]
                s01 = fold_score(H, ch, folds["fold0"], folds["fold1"], rng)
                s10 = fold_score(H, ch, folds["fold1"], folds["fold0"], rng)
                per_layer.append({
                    "comp": (s01["comp"] + s10["comp"]) / 2,
                    "base_d1": (s01["base_d1"] + s10["base_d1"]) / 2,
                    "base_d2": (s01["base_d2"] + s10["base_d2"]) / 2,
                    "random": (s01["random"] + s10["random"]) / 2,
                    "comp_per_chain": s01["comp_per_chain"] + s10["comp_per_chain"]})
            m[str(step)] = {"per_layer": per_layer}
            print(f"  {model_name} step {step}: comp final "
                  f"{per_layer[-1]['comp']:.3f} (d1 {per_layer[-1]['base_d1']:.3f}, "
                  f"d2 {per_layer[-1]['base_d2']:.3f}, rand {per_layer[-1]['random']:.3f})",
                  flush=True)
        # spearman vs frozen Yoneda-ness final layer
        from scipy.stats import spearmanr
        y = [metrics_json["models"][model_name]["yoneda"][str(s)]["final_layer"]
             for s in STEPS]
        comp_final = [m[str(s)]["per_layer"][-1]["comp"] for s in STEPS]
        r = spearmanr(comp_final, y)
        m["spearman_vs_yoneda"] = {"rho": float(r.statistic), "p": float(r.pvalue),
                                   "n": len(STEPS)}
        out["models"][model_name] = m
    (RESULTS / "module2_compositionality.json").write_text(
        json.dumps(out, indent=1, default=lambda o: float(o)))
    print("saved -> results/05_compositionality/module2_compositionality.json", flush=True)


# ---------------------------------------------------------------- report


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.m2_report import MODEL_STYLE, style_ax, shade_windows, sx

    out = json.loads((RESULTS / "module2_compositionality.json").read_text())
    steps = out["config"]["steps"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    key_steps = [128, 2000, 143000]
    for col, model_name in enumerate(out["config"]["models"]):
        m = out["models"][model_name]
        ax = axes[0, col]
        ax.plot(sx(steps), [m[str(s)]["per_layer"][-1]["comp"] for s in steps],
                "o-", color="tab:red", ms=4, label="compositionality cos(d1+d2, d12)")
        ax.plot(sx(steps), [m[str(s)]["per_layer"][-1]["base_d1"] for s in steps],
                "s--", color="tab:blue", ms=3, label="baseline cos(d1, d12)")
        ax.plot(sx(steps), [m[str(s)]["per_layer"][-1]["base_d2"] for s in steps],
                "^--", color="tab:green", ms=3, label="baseline cos(d2, d12)")
        ax.plot(sx(steps), [m[str(s)]["per_layer"][-1]["random"] for s in steps],
                ":", color="gray", label="random control")
        shade_windows(ax)
        style_ax(ax)
        ax.axhline(0, color="k", lw=0.6, alpha=0.4)
        ax.set_ylabel("cosine")
        ax.set_title(f"{model_name} — compositionality(t), final layer")
        ax.legend(fontsize=7)

        ax = axes[1, col]
        n_layers = len(m[str(steps[0])]["per_layer"])
        cmap = plt.cm.viridis(np.linspace(0, 0.9, len(key_steps)))
        for i, s in enumerate(key_steps):
            ax.plot(range(n_layers), [p["comp"] for p in m[str(s)]["per_layer"]],
                    "o-", color=cmap[i], ms=3, label=f"step {s}")
        ax.set_xticks(range(n_layers))
        ax.set_xlabel("layer")
        ax.set_ylabel("compositionality")
        ax.grid(alpha=0.3)
        ax.set_title(f"{model_name} — per-layer at key checkpoints")
        ax.legend(fontsize=8)
    fig.text(0.02, 0.005,
             "gray band: representation-collapse window (steps 8-128, pilot); "
             "purple band: induction phase-change window (steps 512-2000, pilot)",
             fontsize=8, alpha=0.7)
    fig.tight_layout(rect=[0, 0.015, 1, 1])
    fig.savefig(RESULTS / "module2_compositionality.png", dpi=150)
    plt.close(fig)

    def f(x, n=3):
        return f"{x:.{n}f}"

    lines = [f"""# Boundary test T1 — relational compositionality

Does the representation geometry compose relations? For WordNet hypernym
chains (low → mid → top), each level's direction is estimated as the mean unit
offset over >= {out['config']['fold_sizes'][0]} INDEPENDENT pairs of the
estimation fold; the test asks whether d1+d2 predicts the cross-level direction
d12 of HELD-OUT chains (2-fold cross-split, seed 42; the same-chain offset
identity is trivial, so estimation and evaluation never share a chain).
Chains: {out['config']['n_chains']} (first noun synset per concept, BFS to the
two nearest single-token hypernym ancestors; first-synset sense noise accepted
as conservatism). Offsets are invariant to the per-checkpoint concept mean, so
no centering decision is involved. Metric headline: final layer.

![compositionality](module2_compositionality.png)

## Dynamics (final layer, mean over held-out chains)

| model | step | cos(d1+d2, d12) | cos(d1, d12) | cos(d2, d12) | random |
|---|---|---|---|---|---|"""]
    for model_name in out["config"]["models"]:
        m = out["models"][model_name]
        for s in steps:
            p = m[str(s)]["per_layer"][-1]
            lines.append(f"| {model_name} | {s} | **{f(p['comp'])}** | "
                         f"{f(p['base_d1'])} | {f(p['base_d2'])} | {f(p['random'])} |")
    lines.append("")
    for model_name in out["config"]["models"]:
        r = out["models"][model_name]["spearman_vs_yoneda"]
        lines.append(f"- Spearman(compositionality, Yoneda-ness) over 18 checkpoints, "
                     f"**{model_name}**: rho = **{f(r['rho'], 2)}** "
                     f"(p = {r['p']:.3f}, descriptive).")
    lines.append("""
## Findings
""")
    import numpy as _np
    for model_name in out["config"]["models"]:
        m = out["models"][model_name]
        tag = model_name.replace("pythia-", "")
        comps = [m[str(s)]["per_layer"][-1]["comp"] for s in steps]
        gains = [m[str(s)]["per_layer"][-1]["comp"]
                 - max(m[str(s)]["per_layer"][-1]["base_d1"],
                       m[str(s)]["per_layer"][-1]["base_d2"]) for s in steps]
        pc = _np.asarray(m["143000"]["per_layer"][-1]["comp_per_chain"])
        lines.append(
            f"- **{tag}**: compositionality is near zero at init "
            f"({f(comps[0])}@0), rises monotonically to {f(comps[-1])}@143000 "
            f"(random control ≈ 0 throughout). It exceeds BOTH partial baselines at "
            f"every trained checkpoint, but the additive gain over the best single "
            f"level is small ({f(min(gains[3:]))}–{f(max(gains))}, steps ≥ 32): the "
            f"two level directions share a global isa-component, and d1+d2 mostly "
            f"averages it. Per-chain spread at 143000: median {f(float(_np.median(pc)))}, "
            f"fraction > 0.3: {_np.mean(pc > 0.3):.2f} — a substantial right tail of "
            f"cleanly composing chains under a noisy mean.")
    lines.append("""- **A third decoupling**: compositionality grows monotonically while Yoneda-ness
  is non-monotone (Spearman −0.48 / −0.65, 160m/70m) — the *composability* of
  relational directions is a later, gradually-installed property, not the same
  developmental event as relational determinacy.

## Interpretation

- cos(d1+d2, d12) ≫ max(cos(d1,d12), cos(d2,d12), random) → the two level
  directions carry non-overlapping, ADDITIVELY composable information about the
  cross-level direction: the geometry carries weak category structure (the
  Lawvere fragment extends to composition).
- cos(d1+d2, d12) ≈ either partial baseline → level directions exist but do not
  compose: "relational determinacy without composition" — a one-line boundary
  result for the Yoneda fragment.
- **Observed**: the intermediate-positive case — composition beats both partial
  baselines at every trained checkpoint (genuine but small additive gain), with
  a heavy-tailed per-chain distribution. The fragment extends to composition
  weakly and late, not strongly and early.

## 术语与阅读指南

- **关系复合性（relational compositionality）**：跨级关系方向能否由两级方向相加预测。
- **平凡恒等式陷阱**：同词 offset 复合 (h_mid−h_low)+(h_top−h_mid)=h_top−h_low 恒成立，因此估计对与评测链必须不相交（2-fold）。
- **d1/d2/d12**：level-1（low→mid）、level-2（mid→top）、跨级（low→top）的单位 offset 均值方向（d12 按评测链逐链计算再取均值）。
- **部分基线（partial baselines）**：cos(d1,d12)、cos(d2,d12)——单级方向单独能解释多少。
- **随机对照（random control）**：同数量随机词对估计的方向，20 次抽样取均值，期望 ≈0。
- **中心化无关性**：offset 对概念均值不变，T1 无需中心化决策。
""")
    (RESULTS / "module2_compositionality.md").write_text("\n".join(lines))
    print("saved -> results/05_compositionality/module2_compositionality.{png,md}", flush=True)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["harvest", "extract", "metrics", "report"])
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("steps", nargs="*", type=int, default=None)
    args = ap.parse_args()

    if args.mode == "harvest":
        harvest()
    elif args.mode == "extract":
        models = [args.model] if args.model else MODELS
        for model_name in models:
            extract(model_name, args.steps or STEPS)
    elif args.mode == "metrics":
        metrics()
    elif args.mode == "report":
        report()


if __name__ == "__main__":
    main()
