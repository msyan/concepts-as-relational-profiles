"""Module 2b — key-checkpoint probe-efficiency battery (follow-up to module 2).

Module 2 read Yoneda-ness(t) at a single frozen probe configuration (mixed 136,
n=136), which conflates "how relationally organized the representations are"
with "how much of them n=136 probes can resolve". This module replays the frozen
module-1 probe-efficiency methodology (5 strategies x n-grid) at the 5 key
checkpoints {0, 128, 512, 2000, 143000} x {pythia-160m, pythia-70m}:

  strategies: random (target 500), highfreq (m2's 100), nsm (m2's 62),
              greedy (target 200 pool + frozen greedy order), pca (ceiling)
  n grid:     [5, 10, 20, 50, 100, 200, 500], capped at pool size (m1 rule)
  metric:     per-checkpoint centering, ridge(alpha=1.0) fit on split_A (309),
              zero-shot centered cosine on split_B (91); fit-on-A recorded too;
              per-concept cosine arrays saved for every cell.

New vocabulary: m1's `random` and `greedy_pool` probe lists re-filtered under
the Pythia (GPT-NeoX) tokenizer (m2_vocab.fast_filter_spaced), with per-list
deficits topped up from m1's ORIGINAL candidate pools (reconstructed exactly:
wordfreq top_n_list("en", 9000) -> alpha -> GPT-2 spaced-single-token ->
minus m1 concepts), seed-42 shuffle, mirroring m2_vocab's top-up rule. Words
colliding with the m2 concept set or the m2 highfreq/nsm probe sets are
rejected (notes §8.5 disjointness). Frozen to data/module2_battery_vocab.json.

Frozen greedy ordering (ambiguity resolution, documented in the report):
m1 stored only GPT-2's greedy first-20, so "stored greedy order" cannot mean
m1's list. m1's greedy is by construction model-adaptive (greedy_select on the
model's own centered profiles, reference = final layer). We freeze ONE order
per model, computed with m1's verbatim greedy_select on the final checkpoint
(step 143000) at the final layer, stored in data/module2_battery_vocab.json and
used for ALL checkpoints of that model. This keeps the profile definition
("first-n probes under a frozen ordering") literal and cross-checkpoint
comparable.

Reps: concept + highfreq/nsm probe reps are READ from data/reps/ (module 2's
extractions; not re-extracted). New probe words (random + greedy_pool union)
are extracted here with the identical batched protocol-B path
(m2_dynamics.extract_protocol_b, incl. the per-model numerical-equivalence
gate against the single-text path) into data/reps_battery/.

Modes:
  python -m src.m2b_battery vocab                       # -> data/module2_battery_vocab.json
  python -m src.m2b_battery extract [pythia-160m] [steps...]  # -> data/reps_battery/
  python -m src.m2b_battery metrics                     # -> results/03_robustness_and_mechanism/module2_battery.json
  python -m src.m2b_battery plot                        # -> results/03_robustness_and_mechanism/module2_battery.png
"""

import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

from src.extract import load_model
from src.m1_recon import ALPHA, N_GRID, greedy_select, profiles, ridge_zero_shot, take
from src.m2_dynamics import extract_protocol_b
from src.m2_vocab import fast_filter_spaced, verify_fast_filter
from src.protocol import concept_mean, greedy_rows
from src.vocab import load_templates

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
REPS_BATTERY = DATA / "reps_battery"
RESULTS = ROOT / "results" / "03_robustness_and_mechanism"

STEPS = [0, 128, 512, 2000, 143000]          # battery key checkpoints
MODELS = ["pythia-160m", "pythia-70m"]       # order fixed by notes §9.3
REF_STEP = 143000                            # greedy-order reference checkpoint
RANDOM_TARGET = 500
GREEDY_TARGET = 200

# ---------------------------------------------------------------- vocab


def reconstruct_m1_pools(model_gpt2) -> tuple[dict, list[str]]:
    """Reconstruct m1's exact probe candidate pools (m1_vocab.build_probes):
    wordfreq top_n_list('en', 9000) -> isalpha -> GPT-2 spaced-single-token ->
    minus m1 concepts. Guards: the reconstruction must reproduce m1's stored
    highfreq list, and a fresh seed-42 rng must re-sample m1's stored random and
    greedy_pool lists exactly (proves pool + sampling-order reconstruction)."""
    from wordfreq import top_n_list

    m1 = json.loads((DATA / "module1_vocab.json").read_text())
    freq = top_n_list("en", 9000)
    cand = [w for w in freq if w.isalpha()]
    ok = fast_filter_spaced(model_gpt2, cand)
    single = [w for w in cand if ok[w]]
    concept_set = set(m1["concepts"]["all"])
    avail = [w for w in single if w not in concept_set]

    assert avail[:500] == m1["probes"]["highfreq"], "m1 avail reconstruction off (highfreq)"
    highfreq_set = set(avail[:500])
    mid = [w for w in avail[1000:] if w not in highfreq_set]
    pool_src = [w for w in avail[500:2500] if w not in highfreq_set]
    rng = random.Random(42)
    assert sorted(rng.sample(mid, 500)) == m1["probes"]["random"], \
        "m1 random list not reproduced"
    assert sorted(rng.sample(pool_src, 200)) == m1["probes"]["greedy_pool"], \
        "m1 greedy_pool not reproduced"
    print(f"  m1 pools reconstructed exactly: avail {len(avail)}, "
          f"random source {len(mid)}, greedy source {len(pool_src)}", flush=True)
    return m1, avail


def refilter_list(model_pythia, stored: list[str], source: list[str], target: int,
                  forbidden: set[str], rng: random.Random, name: str) -> dict:
    """m2_vocab-style refilter + top-up: survivors keep their stored order;
    deficits filled from the source pool (Pythia-filtered, excluding stored
    words and forbidden sets), seed-42 shuffle, appended after survivors."""
    ok = fast_filter_spaced(model_pythia, stored)
    survivors = [w for w in stored if ok[w] and w not in forbidden]
    rejected = {}
    for w in stored:
        if not ok[w]:
            rejected[w] = "multi-token (pythia)"
        elif w in forbidden:
            rejected[w] = "collision with m2 concept/highfreq/nsm set"
    cands = [w for w in source if w not in set(stored) and w not in forbidden]
    okc = fast_filter_spaced(model_pythia, cands)
    cands = [w for w in cands if okc[w]]
    rng.shuffle(cands)
    deficit = max(0, target - len(survivors))
    topups = cands[:deficit]
    print(f"  {name}: {len(survivors)}/{len(stored)} survive, "
          f"{len(rejected)} rejected, {len(topups)} top-ups "
          f"(pool had {len(cands)} eligible)", flush=True)
    return {"words": survivors + topups, "rejected": rejected, "topups": topups}


def build_vocab() -> None:
    model_gpt2 = load_model("gpt2-small")
    model_pythia = load_model("pythia-160m", checkpoint_value=143000)
    print("verifying fast filter on both tokenizers...", flush=True)
    probe_words = json.loads((DATA / "module1_vocab.json").read_text())["probes"]
    verify_fast_filter(model_gpt2, probe_words["random"])
    verify_fast_filter(model_pythia, probe_words["random"])
    print("fast filter verified against is_single_token_spaced (gpt2 + pythia)",
          flush=True)

    m1, avail = reconstruct_m1_pools(model_gpt2)
    highfreq_set = set(avail[:500])
    mid = [w for w in avail[1000:] if w not in highfreq_set]
    pool_src = [w for w in avail[500:2500] if w not in highfreq_set]

    v2 = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    forbidden = (set(v2["concepts"]["all"]) | set(v2["probes"]["highfreq"])
                 | set(v2["probes"]["nsm"]))

    rng = random.Random(42)
    rnd = refilter_list(model_pythia, m1["probes"]["random"], mid,
                        RANDOM_TARGET, forbidden, rng, "random")
    grd = refilter_list(model_pythia, m1["probes"]["greedy_pool"], pool_src,
                        GREEDY_TARGET, forbidden, rng, "greedy_pool")

    out = {
        "metadata": {
            "tokenizer": "pythia (GPT-NeoX via EleutherAI/pythia-160m)",
            "created": str(date.today()), "seed": 42,
            "filter": "spaced-form single-token (module-0 rule), fast_filter_spaced",
            "rule": "m1 random/greedy_pool re-filtered under Pythia; survivors keep "
                    "m1 stored order; deficits topped up from m1's ORIGINAL candidate "
                    "pools (reconstructed exactly: wordfreq top 9000 -> alpha -> GPT-2 "
                    "spaced-single-token -> minus m1 concepts; random from avail[1000:] "
                    "minus m1 highfreq500, greedy from avail[500:2500] minus m1 "
                    "highfreq500), seed-42 shuffle, appended after survivors (mirrors "
                    "m2_vocab top-up rule)",
            "disjointness": "battery probe words disjoint from m2 concepts AND from "
                            "m2 highfreq/nsm probe sets (notes §8.5)",
            "random_order": "m1 stored order (seed-42 sample, stored alphabetized) "
                            "for survivors; top-ups appended in seed-42 shuffled pool order",
            "targets": {"random": RANDOM_TARGET, "greedy_pool": GREEDY_TARGET},
        },
        "probes": {"random": rnd["words"], "greedy_pool": grd["words"]},
        "rejected_from_m1": {"random": rnd["rejected"], "greedy_pool": grd["rejected"]},
        "topups": {"random": rnd["topups"], "greedy_pool": grd["topups"]},
    }
    (DATA / "module2_battery_vocab.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False))
    print(f"frozen -> data/module2_battery_vocab.json: random {len(rnd['words'])}, "
          f"greedy_pool {len(grd['words'])}", flush=True)
    for name, ps in out["probes"].items():
        overlap = forbidden & set(ps)
        assert not overlap, f"{name} overlaps forbidden sets: {overlap}"
    print("disjointness OK", flush=True)


# ---------------------------------------------------------------- extraction


def extract(model_name: str, steps: list[int]) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    REPS_BATTERY.mkdir(parents=True, exist_ok=True)
    bv = json.loads((DATA / "module2_battery_vocab.json").read_text())
    words = sorted(set(bv["probes"]["random"]) | set(bv["probes"]["greedy_pool"]))
    templates = [t["text"] for t in load_templates()]
    print(f"{model_name}: {len(words)} new probe words x {len(templates)} templates",
          flush=True)
    for step in steps:
        npz_path = REPS_BATTERY / f"module2_battery_{model_name}_step{step}.npz"
        if npz_path.exists():
            print(f"skip {model_name} step {step} (already done)", flush=True)
            continue
        t0 = time.perf_counter()
        model = load_model(model_name, checkpoint_value=step)
        reps = extract_protocol_b(model, words, templates)
        np.savez(npz_path, reps=reps, words=np.array(words))
        dt = time.perf_counter() - t0
        print(f"  {model_name} step {step}: reps {reps.shape}, {dt:.1f}s", flush=True)
        log_path = REPS_BATTERY / "extract_log.json"
        log = json.loads(log_path.read_text()) if log_path.exists() else {}
        log.setdefault(model_name, {})[str(step)] = {"seconds": round(dt, 1)}
        log_path.write_text(json.dumps(log, indent=1))
        del model


# ---------------------------------------------------------------- metrics


def load_step_reps(model_name: str, step: int):
    """Concept+highfreq/nsm reps from module 2's npz plus battery probe reps."""
    z = np.load(REPS / f"module2_{model_name}_step{step}.npz")
    zb = np.load(REPS_BATTERY / f"module2_battery_{model_name}_step{step}.npz")
    reps = np.concatenate([z["reps"], zb["reps"]], axis=0)
    words = [str(w) for w in z["words"]] + [str(w) for w in zb["words"]]
    assert len(words) == len(set(words)), "word collision between reps and reps_battery"
    return reps, words


def greedy_order_for_model(model_name: str, pool: list[str],
                           center_scope: str = "all_concepts",
                           vocab_path: Path = DATA / "module2_battery_vocab.json") -> list[str]:
    bv = json.loads(vocab_path.read_text())
    orders = bv.setdefault("greedy_order", {})
    if model_name in orders:
        assert sorted(orders[model_name]) == sorted(pool)
        assert bv["metadata"].get("center_scope", "all_concepts") == center_scope
        return orders[model_name]
    reps, words = load_step_reps(model_name, REF_STEP)
    concepts = json.loads((DATA / "module2_vocab_pythia.json").read_text())["concepts"]
    all_concepts, A = concepts["all"], concepts["split_A"]
    idx_A = [all_concepts.index(w) for w in A]
    H_all = take(reps, words, all_concepts)
    mu = concept_mean(H_all, idx_A, center_scope)
    P_pool = take(reps, words, pool)
    Phi_pool = profiles(H_all - mu[None], P_pool - mu[None])
    final_layer = H_all.shape[1] - 1
    rows = greedy_rows(Phi_pool[final_layer], idx_A, center_scope)
    sel = greedy_select(rows, n_select=len(pool))
    order = [pool[i] for i in sel]
    orders[model_name] = order
    bv["metadata"]["center_scope"] = center_scope
    bv["metadata"]["greedy_order_rule"] = (
        "m1 greedy_select verbatim on centered profiles restricted by center_scope, "
        f"reference = step {REF_STEP} final layer, per model; frozen for all checkpoints")
    vocab_path.write_text(json.dumps(bv, indent=1, ensure_ascii=False))
    print(f"  greedy order ({model_name}, {center_scope}) frozen at step {REF_STEP} "
          f"layer {final_layer}; first 20: {order[:20]}", flush=True)
    return order


def metrics(center_scope: str = "all_concepts", results_dir: Path = RESULTS,
            vocab_path: Path = DATA / "module2_battery_vocab.json") -> None:
    from sklearn.decomposition import PCA

    v2 = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    bv = json.loads(vocab_path.read_text())
    concepts = v2["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    probe_lists = {"random": bv["probes"]["random"],
                   "highfreq": v2["probes"]["highfreq"],
                   "nsm": v2["probes"]["nsm"],
                   "greedy": None}              # per-model frozen order, filled below

    out: dict = {"config": {"steps": STEPS, "models": MODELS, "alpha": ALPHA, "seed": 42,
                            "n_grid": N_GRID, "n_A": len(A), "n_B": len(B),
                            "pool_sizes": {"random": len(bv["probes"]["random"]),
                                           "highfreq": len(v2["probes"]["highfreq"]),
                                           "nsm": len(v2["probes"]["nsm"]),
                                           "greedy": len(bv["probes"]["greedy_pool"]),
                                           "pca": len(A) - 1},
                            "center_scope": center_scope,
                            "centering": ("per-layer, per-checkpoint concept mean "
                                          "(400 concepts; notes §9.1)" if center_scope == "all_concepts"
                                          else "per-layer, per-checkpoint split-A mean"),
                            "greedy_order": f"frozen per model, m1 greedy_select at "
                                            f"step {REF_STEP} final layer on {center_scope}",
                            "headline": "final layer"},
                 "models": {}}

    for model_name in MODELS:
        pool = bv["probes"]["greedy_pool"]
        probe_lists["greedy"] = greedy_order_for_model(model_name, pool, center_scope, vocab_path)
        mres: dict = {}
        for step in STEPS:
            t0 = time.perf_counter()
            reps, words = load_step_reps(model_name, step)
            n_layers = reps.shape[1]
            H_all = take(reps, words, all_concepts)
            H_A, H_B = take(reps, words, A), take(reps, words, B)
            mu = concept_mean(H_all, idx_A, center_scope)
            H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
            H_all_c = H_all - mu[None]

            Phi = {k: profiles(H_all_c, take(reps, words, v) - mu[None])
                   for k, v in probe_lists.items()}
            pca_feats = {}
            for l in range(n_layers):
                pca = PCA(n_components=min(max(N_GRID), len(A) - 1)).fit(H_A_c[:, l, :])
                pca_feats[l] = (pca.transform(H_A_c[:, l, :]),
                                pca.transform(H_B_c[:, l, :]))

            cells: dict = {}
            for strat in ("random", "highfreq", "nsm", "greedy"):
                P = Phi[strat]
                cap = P.shape[2]
                for n in N_GRID:
                    if n > cap:
                        continue
                    cos_B_layers, cos_A_layers = [], []
                    for l in range(n_layers):
                        cos_b, _, reg = ridge_zero_shot(P[l][idx_A][:, :n], H_A_c[:, l, :],
                                                        P[l][idx_B][:, :n], H_B_c[:, l, :])
                        pred_a = reg.predict(P[l][idx_A][:, :n])
                        cos_a = ((pred_a * H_A_c[:, l, :]).sum(1)
                                 / (np.linalg.norm(pred_a, axis=1)
                                    * np.linalg.norm(H_A_c[:, l, :], axis=1)))
                        cos_B_layers.append(np.round(cos_b, 6).tolist())
                        cos_A_layers.append(np.round(cos_a, 6).tolist())
                    cells[f"{strat}@{n}"] = {
                        "zeroshot_B_per_layer": [float(np.mean(c)) for c in cos_B_layers],
                        "fit_A_per_layer": [float(np.mean(c)) for c in cos_A_layers],
                        "cos_B_per_concept": cos_B_layers,
                        "cos_A_per_concept": cos_A_layers}
            for n in N_GRID:
                if n > len(A) - 1:
                    continue                    # PCA on 309 train samples caps at 308
                cos_B_layers, cos_A_layers = [], []
                for l in range(n_layers):
                    fa, fb = pca_feats[l]
                    cos_b, _, reg = ridge_zero_shot(fa[:, :n], H_A_c[:, l, :],
                                                    fb[:, :n], H_B_c[:, l, :])
                    pred_a = reg.predict(fa[:, :n])
                    cos_a = ((pred_a * H_A_c[:, l, :]).sum(1)
                             / (np.linalg.norm(pred_a, axis=1)
                                * np.linalg.norm(H_A_c[:, l, :], axis=1)))
                    cos_B_layers.append(np.round(cos_b, 6).tolist())
                    cos_A_layers.append(np.round(cos_a, 6).tolist())
                cells[f"pca@{n}"] = {
                    "zeroshot_B_per_layer": [float(np.mean(c)) for c in cos_B_layers],
                    "fit_A_per_layer": [float(np.mean(c)) for c in cos_A_layers],
                    "cos_B_per_concept": cos_B_layers,
                    "cos_A_per_concept": cos_A_layers}

            mres[str(step)] = {"n_layers": n_layers, "cells": cells}
            print(f"  metrics {model_name} step {step}: {len(cells)} cells "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
        out["models"][model_name] = mres

    output_path = results_dir / "module2_battery.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    if center_scope == "split_A":
        from src.v2_common import save_json
        inputs = []
        for model_name in MODELS:
            for step in STEPS:
                inputs.extend([REPS / f"module2_{model_name}_step{step}.npz",
                               REPS_BATTERY / f"module2_battery_{model_name}_step{step}.npz"])
        save_json(output_path, out, input_paths=inputs,
                  vocab_paths=[DATA / "module2_vocab_pythia.json", vocab_path])
    else:
        output_path.write_text(json.dumps(out, indent=1, default=lambda o: float(o)))
    print(f"metrics saved -> {output_path}", flush=True)


# ---------------------------------------------------------------- plot


STRAT_STYLE = {"random": ("o", "-", "random words (lower bound)"),
               "highfreq": ("s", "-", "high-frequency words"),
               "nsm": ("^", "-", "NSM semantic primes"),
               "greedy": ("d", "-", "greedy (ambiguity reduction)"),
               "pca": ("x", "--", "PCA directions (ceiling)")}
STRAT_COLOR = {"random": "gray", "highfreq": "tab:blue", "nsm": "tab:green",
               "greedy": "tab:orange", "pca": "tab:red"}


def min_n_for(cellmap: dict, threshold: float, layer: int) -> float | None:
    for n in sorted(int(k) for k in cellmap):
        if cellmap[f"{n}"]["zeroshot_B_per_layer"][layer] >= threshold:
            return float(n)
    return None


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = json.loads((RESULTS / "module2_battery.json").read_text())
    steps = m["config"]["steps"]
    cmap = plt.cm.viridis(np.linspace(0, 0.92, len(steps)))
    ckpt_color = {s: cmap[i] for i, s in enumerate(steps)}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    for ax, model_name in zip(axes[:2], MODELS):
        mres = m["models"][model_name]
        final_layer = mres[str(steps[0])]["n_layers"] - 1
        for strat, (mk, ls, label) in STRAT_STYLE.items():
            for step in steps:
                cells = {k.split("@")[1]: v for k, v in mres[str(step)]["cells"].items()
                         if k.startswith(strat + "@")}
                xs = sorted(int(n) for n in cells)
                ys = [cells[str(n)]["zeroshot_B_per_layer"][final_layer] for n in xs]
                ax.plot(xs, ys, marker=mk, ls=ls, color=ckpt_color[step], ms=5,
                        lw=1.2, alpha=0.9)
        ax.axhline(0.5, color="k", lw=0.8, ls=":", alpha=0.6)
        ax.text(4.2, 0.505, "cos=0.5", fontsize=8, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xticks(m["config"]["n_grid"])
        ax.set_xticklabels(m["config"]["n_grid"])
        ax.set_xlabel("n probes (log scale)")
        ax.set_ylabel("zero-shot reconstruction cosine (centered)")
        ax.set_title(f"{model_name} — probe-efficiency at final layer (L{final_layer})")
        h_ck = [plt.Line2D([], [], color=ckpt_color[s], lw=2, label=f"step {s}")
                for s in steps]
        h_st = [plt.Line2D([], [], color="k", marker=mk, ls=ls, ms=5, label=label)
                for mk, ls, label in STRAT_STYLE.values()]
        leg1 = ax.legend(handles=h_ck, fontsize=8, loc="lower right", title="checkpoint")
        ax.add_artist(leg1)
        ax.legend(handles=h_st, fontsize=8, loc="upper left", title="strategy")
        ax.grid(alpha=0.3)

    ax = axes[2]
    any_miss = False
    for strat, (mk, _, label) in STRAT_STYLE.items():
        short = label.split(" (")[0]
        for model_name, ls, mkm in (("pythia-160m", "-", "o"), ("pythia-70m", "--", "s")):
            mres = m["models"][model_name]
            final_layer = mres[str(steps[0])]["n_layers"] - 1
            xs, ys, miss = [], [], []
            for step in steps:
                cells = {k.split("@")[1]: v for k, v in mres[str(step)]["cells"].items()
                         if k.startswith(strat + "@")}
                n_min = min_n_for(cells, 0.5, final_layer)
                if n_min is not None:
                    xs.append(np.log10(step + 1))
                    ys.append(n_min)
                else:
                    miss.append(np.log10(step + 1))
            any_miss = any_miss or bool(miss)
            ax.plot(xs, ys, ls, marker=mkm, ms=5, color=STRAT_COLOR[strat],
                    label=f"{short} ({model_name.replace('pythia-', '')})")
            for x in miss:          # threshold never reached within the pool
                ax.plot([x], [420], marker="v", color=STRAT_COLOR[strat], ms=7,
                        fillstyle="none", ls="none")
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 50, 100, 200, 500])
    ax.set_yticklabels([5, 10, 20, 50, 100, 200, 500])
    ax.set_ylim(4, 560)
    ax.set_xlabel("log10(training step + 1)")
    ax.set_ylabel("min n for zero-shot cos ≥ 0.5 (log)")
    ax.set_title("Probe cost of a fixed reconstruction quality over training")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    if any_miss:
        ax.annotate("open triangle: cos 0.5 not reached within pool",
                    xy=(0.02, 0.03), xycoords="axes fraction", fontsize=7,
                    va="bottom", alpha=0.7)
    fig.tight_layout()
    fig.savefig(RESULTS / "module2_battery.png", dpi=150)
    print("figure saved -> results/03_robustness_and_mechanism/module2_battery.png", flush=True)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["vocab", "extract", "metrics", "plot"])
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("steps", nargs="*", type=int, default=None)
    ap.add_argument("--center-scope", choices=["all_concepts", "split_A"], default="all_concepts")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--vocab-path", type=Path, default=DATA / "module2_battery_vocab.json")
    args = ap.parse_args()

    if args.mode == "vocab":
        build_vocab()
    elif args.mode == "extract":
        models = [args.model] if args.model else MODELS
        steps = args.steps or STEPS
        for model_name in models:
            extract(model_name, steps)
    elif args.mode == "metrics":
        metrics(args.center_scope, args.results_dir, args.vocab_path)
    elif args.mode == "plot":
        plot()


if __name__ == "__main__":
    main()
