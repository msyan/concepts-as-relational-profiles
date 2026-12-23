"""Five-checkpoint top-10 induction zero-ablation under A-only evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.extract import load_model
from src.induction_ablation import fwd_hooks_for, yoneda_from_reps
from src.m2_dynamics import extract_protocol_b
from src.v2_common import (DATA, RESULTS_V2, bootstrap_ci, bootstrap_indices,
                           paired_contrast, save_json)
from src.vocab import load_templates

OUT = RESULTS_V2 / "03_robustness_and_mechanism"
V1_COMP = DATA.parent / "results" / "02_training_dynamics" / "module2_companions.json"
V1_ABL = DATA / "reps_ablation"
V2_ABL = DATA / "reps_ablation_v2"
MODEL = "pythia-160m"
STEPS = [128, 2000, 8000, 64000, 143000]
SEEDS = [42, 43, 44]
CONDITIONS = ["ind_zero", "rnd42_zero", "rnd43_zero", "rnd44_zero"]


def select_heads(step: int, seed: int) -> dict:
    comp = json.loads(V1_COMP.read_text())
    mat = np.asarray(comp[MODEL][str(step)]["induction_matrix"])
    flat = np.argsort(mat.ravel())[::-1]
    top = [(int(i // mat.shape[1]), int(i % mat.shape[1])) for i in flat[:10]]
    top_set = set(top)
    rng = np.random.default_rng(seed)
    rnd = []
    for layer in range(mat.shape[0]):
        n_layer = sum(h[0] == layer for h in top)
        if not n_layer:
            continue
        candidates = [h for h in range(mat.shape[1]) if (layer, h) not in top_set]
        pick = rng.choice(candidates, size=min(n_layer, len(candidates)), replace=False)
        rnd.extend((layer, int(h)) for h in pick)
    return {"top": top, "random": rnd,
            "top_scores": {f"L{l}H{h}": float(mat[l, h]) for l, h in top},
            "random_scores": {f"L{l}H{h}": float(mat[l, h]) for l, h in rnd}}


def raw_path(step: int, condition: str) -> tuple[Path, str]:
    if step in (2000, 143000):
        if condition == "ind_zero":
            return V1_ABL / f"abl_{MODEL}_step{step}_ind_zero.npz", "reused_v1"
        if condition == "rnd42_zero":
            return V1_ABL / f"abl_{MODEL}_step{step}_rnd_zero.npz", "reused_v1"
    return V2_ABL / f"abl_{MODEL}_step{step}_{condition}.npz", "v2"


def extract_all() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    V2_ABL.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    templates = [t["text"] for t in load_templates()]
    words = sorted(set(vocab["concepts"]["all"]) | set(vocab["probes"]["highfreq"])
                   | set(vocab["probes"]["nsm"]))
    log = {"config": {"model": MODEL, "steps": STEPS, "top_k": 10,
                      "random_seeds": SEEDS, "expected_new_extractions": 16,
                      "intervention": "zero", "center_scope_at_evaluation": "split_A"},
           "conditions": {}}
    for step in STEPS:
        specs = {"ind_zero": select_heads(step, 42)["top"]}
        for seed in SEEDS:
            specs[f"rnd{seed}_zero"] = select_heads(step, seed)["random"]
        missing = []
        for condition in CONDITIONS:
            path, source = raw_path(step, condition)
            entry = {"path": str(path), "heads": specs[condition], "source": source}
            log["conditions"][f"{step}/{condition}"] = entry
            if not path.exists():
                missing.append(condition)
            else:
                entry["status"] = "cache_available"
        if not missing:
            print(f"step {step}: all four caches available", flush=True)
            continue
        t0 = time.perf_counter()
        model = load_model(MODEL, checkpoint_value=step)
        for condition in missing:
            path, _ = raw_path(step, condition)
            heads = specs[condition]
            start = time.perf_counter()
            with model.hooks(fwd_hooks=fwd_hooks_for(heads, "zero")):
                reps = extract_protocol_b(model, words, templates)
            metadata = {"version": "v2", "model": MODEL, "step": step,
                        "condition": condition, "heads": heads, "intervention": "zero",
                        "extraction_protocol": "B", "evaluation_center_scope": "split_A"}
            np.savez(path, reps=reps, words=np.array(words), metadata_json=json.dumps(metadata))
            log["conditions"][f"{step}/{condition}"]["status"] = "extracted_v2"
            log["conditions"][f"{step}/{condition}"]["seconds"] = time.perf_counter() - start
            print(f"step {step} {condition}: extracted in {time.perf_counter() - start:.1f}s", flush=True)
        log["conditions"][f"{step}/{missing[0]}"]["model_load_and_conditions_seconds"] = time.perf_counter() - t0
        del model
    inputs = [Path(e["path"]) for e in log["conditions"].values()]
    save_json(OUT / "induction_zero_extraction_log.json", log, input_paths=inputs,
              vocab_paths=[DATA / "module2_vocab_pythia.json", DATA / "templates.json"])


def analyze() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    v2_metrics_path = RESULTS_V2 / "02_training_dynamics" / "module2_metrics.json"
    v2_metrics = json.loads(v2_metrics_path.read_text()) if v2_metrics_path.exists() else None
    idx_b = bootstrap_indices(len(vocab["concepts"]["split_B"]))
    out = {"config": {"model": MODEL, "steps": STEPS, "conditions": CONDITIONS,
                      "center_scope": "split_A", "top_k": 10, "intervention": "zero",
                      "random_seeds": SEEDS, "n_boot": 10_000, "seed": 42,
                      "dynamic_interactions": {"decline": "delta_8000-delta_128",
                                                "late_recovery": "delta_143000-delta_64000"},
                      "scope": "immediate measured-head contribution; no training-history causal exclusion"},
           "checkpoints": {}, "dynamic_interactions": {}, "random_variation": {}}
    inputs = []
    cosines = {}
    for step in STEPS:
        base_path = DATA / "reps" / f"module2_{MODEL}_step{step}.npz"
        inputs.append(base_path)
        z = np.load(base_path)
        base = yoneda_from_reps(z["reps"], [str(w) for w in z["words"]], vocab,
                                center_scope="split_A")
        if v2_metrics is not None:
            ref = v2_metrics["models"][MODEL]["yoneda"][str(step)]["per_layer"]
            diff = float(np.abs(np.asarray(base["per_layer"]) - np.asarray(ref)).max())
            assert diff < 1e-6, f"A-only baseline gate failed at {step}: {diff}"
        else:
            diff = None
        base_cos = np.asarray(base["cos_final"])
        cosines[(step, "baseline")] = base_cos
        entry = {"baseline": {**bootstrap_ci(base_cos, idx_b),
                              "per_layer": base["per_layer"], "gate_max_abs_diff": diff,
                              "shuffled_final": base["shuffled_per_layer"][-1]},
                 "conditions": {}, "heads": {}}
        for seed in SEEDS:
            selected = select_heads(step, seed)
            if seed == 42:
                entry["heads"]["ind_zero"] = {"heads": selected["top"],
                                              "induction_scores": selected["top_scores"]}
            entry["heads"][f"rnd{seed}_zero"] = {"heads": selected["random"],
                                                  "induction_scores": selected["random_scores"]}
        for condition in CONDITIONS:
            path, source = raw_path(step, condition)
            inputs.append(path)
            rz = np.load(path)
            m = yoneda_from_reps(rz["reps"], [str(w) for w in rz["words"]], vocab,
                                 center_scope="split_A")
            cos = np.asarray(m["cos_final"])
            cosines[(step, condition)] = cos
            entry["conditions"][condition] = {
                **bootstrap_ci(cos, idx_b), "cos_final": cos,
                "shuffled_final": m["shuffled_per_layer"][-1],
                "vs_baseline": paired_contrast(cos, base_cos, idx_b),
                "raw_path": str(path), "cache_source": source,
            }
            print(f"step {step} {condition}: delta {cos.mean() - base_cos.mean():+.5f}", flush=True)
        for seed in SEEDS:
            condition = f"rnd{seed}_zero"
            entry["conditions"][f"ind_vs_rnd{seed}"] = paired_contrast(
                cosines[(step, "ind_zero")], cosines[(step, condition)], idx_b)
        out["checkpoints"][str(step)] = entry

    deltas = {(s, c): cosines[(s, c)] - cosines[(s, "baseline")]
              for s in STEPS for c in CONDITIONS}
    for label, s1, s0 in (("decline_8000_minus_128", 8000, 128),
                          ("late_143000_minus_64000", 143000, 64000)):
        rows = {}
        for condition in CONDITIONS:
            rows[condition] = paired_contrast(deltas[(s1, condition)], deltas[(s0, condition)], idx_b)
        random_means = [rows[f"rnd{seed}_zero"]["mean_diff"] for seed in SEEDS]
        rows["random_between_set_variation"] = {
            "min": float(min(random_means)), "max": float(max(random_means)),
            "range": float(max(random_means) - min(random_means)),
            "sample_sd": float(np.std(random_means, ddof=1)),
        }
        out["dynamic_interactions"][label] = rows
    for step in STEPS:
        values = [out["checkpoints"][str(step)]["conditions"][f"rnd{s}_zero"][
            "vs_baseline"]["mean_diff"] for s in SEEDS]
        out["random_variation"][str(step)] = {
            "min": float(min(values)), "max": float(max(values)),
            "range": float(max(values) - min(values)),
            "sample_sd": float(np.std(values, ddof=1)),
        }
    save_json(OUT / "induction_zero_ablation.json", out,
              input_paths=inputs + ([v2_metrics_path] if v2_metrics else []),
              vocab_paths=[DATA / "module2_vocab_pythia.json", V1_COMP])
    figure(out)
    print(f"saved -> {OUT / 'induction_zero_ablation.json'}", flush=True)


def legacy_metrics() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    rows = {}
    inputs = []
    for path in sorted(V1_ABL.glob("*.npz")):
        z = np.load(path)
        m = yoneda_from_reps(z["reps"], [str(w) for w in z["words"]], vocab,
                             center_scope="split_A")
        rows[path.name] = {"final_layer": m["final_layer"],
                           "shuffled_final": m["shuffled_per_layer"][-1],
                           "cos_final": m["cos_final"]}
        inputs.append(path)
    save_json(OUT / "legacy_ablated_metrics.json", {
        "config": {"center_scope": "split_A", "role": "auxiliary only; not dynamic primary evidence"},
        "conditions": rows}, input_paths=inputs, vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"recomputed {len(rows)} existing ablated caches", flush=True)


def figure(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"ind_zero": "tab:red", "rnd42_zero": "tab:blue",
              "rnd43_zero": "tab:cyan", "rnd44_zero": "tab:green"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(STEPS))
    for condition in CONDITIONS:
        vals = [out["checkpoints"][str(s)]["conditions"][condition]["vs_baseline"] for s in STEPS]
        means = [v["mean_diff"] for v in vals]
        lo = [v["ci_lo"] for v in vals]
        hi = [v["ci_hi"] for v in vals]
        axes[0].errorbar(x, means, yerr=[np.array(means) - lo, np.array(hi) - means],
                         marker="o", capsize=3, label=condition, color=colors[condition])
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x, [str(s) for s in STEPS])
    axes[0].set_xlabel("checkpoint")
    axes[0].set_ylabel("ablated - baseline centered zero-shot cosine")
    axes[0].set_title("Immediate zero-ablation effects (95% concept bootstrap CI)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    labels = ["decline_8000_minus_128", "late_143000_minus_64000"]
    width = 0.18
    for i, condition in enumerate(CONDITIONS):
        vals = [out["dynamic_interactions"][label][condition] for label in labels]
        means = [v["mean_diff"] for v in vals]
        lo = [v["ci_lo"] for v in vals]
        hi = [v["ci_hi"] for v in vals]
        axes[1].errorbar(np.arange(2) + (i - 1.5) * width, means,
                         yerr=[np.array(means) - lo, np.array(hi) - means],
                         fmt="o", capsize=4, color=colors[condition], label=condition)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks([0, 1], ["8000-128", "143000-64000"])
    axes[1].set_ylabel("dynamic interaction")
    axes[1].set_title("Pre-fixed changes in ablation effects")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "induction_zero_ablation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "extract", "analyze", "legacy"])
    args = ap.parse_args()
    if args.mode in ("run", "extract"):
        extract_all()
    if args.mode in ("run", "analyze"):
        analyze()
    if args.mode == "legacy":
        legacy_metrics()
