"""Module 2 — training dynamics (notes §4 module 2; kickoff checklist §9.3).

Replay the frozen module-1 pipeline on Pythia checkpoints x 2 models
(pythia-160m first, pythia-70m second); stage-1 global scan of 16 checkpoints,
plus stage-2 densification {64, 256} around the step-128 peak:
  protocol-B extraction -> PER-CHECKPOINT centering (subtract that checkpoint's
  concept-distribution mean; mandatory per notes §9.1) -> per-layer ridge fit on
  concept set A -> zero-shot reconstruction of held-out set B.
  Yoneda-ness(t) = centered zero-shot reconstruction cosine (headline = final
  layer; full-layer trajectories reported).

Companion curves on the same checkpoints, same protocol:
  induction score (src/induction.py), fixed-text collapse metric
  (src/collapse.py + frozen collapse_texts.json), self-computed fixed-text loss,
  shuffled-profile control; module-0 analogy reference replay on the
  Pythia-filtered question set (data/analogy_filtered_pythia.json).

Extraction is batched: texts are grouped by equal token length (no padding, no
attention mask — the same computation as the validated single-text path) and a
numerical-equivalence gate against src.extract.extract_residual runs once per
model; on failure the runner falls back to the single-text loop.

Modes:
  python -m src.m2_dynamics extract pythia-160m [steps...]   # reps + companions
  python -m src.m2_dynamics metrics                          # -> module2_metrics.json
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.collapse import load_collapse_texts, mean_pairwise_cosine
from src.extract import load_model, extract_residual, find_target_positions, instantiate
from src.induction import induction_scores, make_repeat_sequences
from src.m0_analogy import eval_3cosadd, direction_consistency
from src.m1_recon import take, profiles, ridge_zero_shot, ALPHA
from src.protocol import concept_mean
from src.vocab import load_templates

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPS = DATA / "reps"
RESULTS = ROOT / "results" / "02_training_dynamics"

STEPS = [0, 2, 8, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 8000,
         16000, 32000, 64000, 143000]   # stage-1 16 + stage-2 densification {64, 256}
MODELS = ["pythia-160m", "pythia-70m"]     # order fixed by notes §9.3
BATCH_SIZE = 256

# ---------------------------------------------------------------- extraction


@torch.no_grad()
def _extract_templates_batched(model, words: list[str], templates: list[str],
                               batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Batched protocol-B extraction: (n_words, n_layers, d).

    Groups (template, word) instances by identical token length so batches need
    no padding and no attention mask; each sequence then undergoes exactly the
    same computation as in the single-text path (extract_residual)."""
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    acc = np.zeros((len(words), n_layers, d_model), dtype=np.float64)
    for tpl in templates:
        groups: dict[int, list[tuple[int, torch.Tensor, list[int]]]] = defaultdict(list)
        for wi, w in enumerate(words):
            pos = find_target_positions(model, tpl, w)
            toks = model.to_tokens(instantiate(tpl, w))[0]
            groups[len(toks)].append((wi, toks, pos))
        for length, grp in sorted(groups.items()):
            for i in range(0, len(grp), batch_size):
                chunk = grp[i:i + batch_size]
                batch = torch.stack([c[1] for c in chunk]).to(model.cfg.device)
                _, cache = model.run_with_cache(
                    batch, names_filter=lambda n: n.endswith("hook_resid_post"))
                for bi, (wi, _, pos) in enumerate(chunk):
                    vecs = torch.stack(
                        [cache[f"blocks.{l}.hook_resid_post"][bi, pos].mean(dim=0)
                         for l in range(n_layers)])
                    acc[wi] += vecs.cpu().numpy().astype(np.float64)
    return (acc / len(templates)).astype(np.float32)


@torch.no_grad()
def _extract_templates_single(model, words: list[str], templates: list[str]) -> np.ndarray:
    """Validated per-text path (identical to m1_extract.extract_union)."""
    out = []
    for w in words:
        per_tpl = []
        for tpl in templates:
            pos = find_target_positions(model, tpl, w)
            per_tpl.append(extract_residual(model, instantiate(tpl, w), pos).numpy())
        out.append(np.stack(per_tpl).mean(axis=0))
    return np.stack(out)


def extract_protocol_b(model, words: list[str], templates: list[str]) -> np.ndarray:
    """Batched extraction with a one-time numerical-equivalence gate against the
    validated single-text path; falls back to the single-text path on failure."""
    if not getattr(model, "_m2_gate_done", False):
        sample = sorted(np.random.default_rng(42).choice(
            len(words), size=min(12, len(words)), replace=False).tolist())
        sw = [words[i] for i in sample]
        ref = _extract_templates_single(model, sw, templates)
        got = _extract_templates_batched(model, sw, templates)
        abs_diff = np.abs(ref - got).max()
        cos = float((ref.ravel() * got.ravel()).sum()
                    / (np.linalg.norm(ref) * np.linalg.norm(got)))
        print(f"  batched-extraction gate: max abs diff {abs_diff:.2e}, cos {cos:.8f}",
              flush=True)
        model._m2_batched_ok = bool(abs_diff < 1e-3 and cos > 0.9999)
        model._m2_gate_done = True
        if not model._m2_batched_ok:
            print("  WARNING: batched path mismatch — falling back to single-text",
                  flush=True)
    if model._m2_batched_ok:
        return _extract_templates_batched(model, words, templates)
    return _extract_templates_single(model, words, templates)


# ---------------------------------------------------------------- companions


@torch.no_grad()
def fixed_text_loss(model, texts: list[str]) -> float:
    """Mean per-token cross-entropy over the fixed text set (self-computed loss
    companion; per-text mean first, then mean over texts)."""
    losses = [model(t, return_type="loss").item() for t in texts]
    return float(np.mean(losses))


@torch.no_grad()
def checkpoint_fingerprint(model) -> float:
    """Logit sum on a fixed prompt — adjacent checkpoints must differ (t6 pattern)."""
    return model("The capital of France is").sum().item()


def _update_companions(model_name: str, step: int, entry: dict) -> None:
    path = RESULTS / "module2_companions.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(model_name, {})[str(step)] = entry
    path.write_text(json.dumps(data, indent=1))


# ---------------------------------------------------------------- driver


def run_checkpoint(model_name: str, step: int, vocab: dict, analogy: dict,
                   templates: list[str], texts: list[str]) -> None:
    npz_path = REPS / f"module2_{model_name}_step{step}.npz"
    comp = json.loads((RESULTS / "module2_companions.json").read_text()) \
        if (RESULTS / "module2_companions.json").exists() else {}
    if npz_path.exists() and str(step) in comp.get(model_name, {}):
        print(f"skip {model_name} step {step} (already done)", flush=True)
        return

    t0 = time.perf_counter()
    model = load_model(model_name, checkpoint_value=step)

    words_main = sorted(set(vocab["concepts"]["all"])
                        | set(vocab["probes"]["highfreq"]) | set(vocab["probes"]["nsm"]))
    words_analogy = sorted({q[k] for q in analogy["questions"] for k in "abcd"})

    print(f"  extracting main union ({len(words_main)} words)...", flush=True)
    reps = extract_protocol_b(model, words_main, templates)
    print(f"  extracting analogy vocab ({len(words_analogy)} words)...", flush=True)
    reps_analogy = extract_protocol_b(model, words_analogy, templates)
    np.savez(npz_path, reps=reps, words=np.array(words_main),
             reps_analogy=reps_analogy, words_analogy=np.array(words_analogy))

    seqs = make_repeat_sequences(model, n_seqs=64, half_len=50, seed=42)
    ind = induction_scores(model, seqs)                       # (n_layers, n_heads)
    col = mean_pairwise_cosine(model, texts)                  # (n_layers,)
    entry = {"fingerprint": checkpoint_fingerprint(model),
             "induction_max": ind.max().item(),
             "induction_mean": ind.mean().item(),
             "induction_matrix": ind.tolist(),
             "collapse_per_layer": col.tolist(),
             "collapse_mean": col.mean().item(),
             "collapse_max": col.max().item(),
             "loss": fixed_text_loss(model, texts),
             "extract_seconds": round(time.perf_counter() - t0, 1)}
    _update_companions(model_name, step, entry)
    print(f"  step {step}: induction_max {entry['induction_max']:.3f}, "
          f"collapse_mean {entry['collapse_mean']:.3f}, loss {entry['loss']:.3f}, "
          f"fp {entry['fingerprint']:.1f} ({entry['extract_seconds']}s)", flush=True)
    del model


# ---------------------------------------------------------------- metrics


def changepoint_2seg(steps: list[int], y: list[float]) -> dict:
    """Two-segment least-squares fit on x = log10(step + 1); returns the split
    that minimizes SSE (needs >= 3 points per side)."""
    x = np.log10(np.asarray(steps, dtype=float) + 1.0)
    y = np.asarray(y, dtype=float)
    best = None
    for i in range(3, len(x) - 3):
        sse = 0.0
        coefs = []
        for sl in (slice(0, i), slice(i, None)):
            c = np.polyfit(x[sl], y[sl], 1)
            coefs.append(c)
            sse += ((np.polyval(c, x[sl]) - y[sl]) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, i, coefs)
    sse, i, coefs = best
    return {"elbow_step": steps[i], "slope_before": float(coefs[0][0]),
            "slope_after": float(coefs[1][0]), "sse": float(sse)}


def metrics(center_scope: str = "all_concepts", results_dir: Path = RESULTS,
            models: list[str] = MODELS) -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    analogy = json.loads((DATA / "analogy_filtered_pythia.json").read_text())
    questions = analogy["questions"]
    concepts = vocab["concepts"]
    all_concepts, A, B = concepts["all"], concepts["split_A"], concepts["split_B"]
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]
    probe_mixed = vocab["probes"]["mixed"]
    probe_hf50 = vocab["probes"]["highfreq"][:50]

    out: dict = {"config": {"steps": STEPS, "models": models, "alpha": ALPHA, "seed": 42,
                            "n_A": len(A), "n_B": len(B),
                            "n_probe_mixed": len(probe_mixed),
                            "center_scope": center_scope,
                            "centering": ("per-layer, per-checkpoint concept mean (notes §9.1)"
                                          if center_scope == "all_concepts"
                                          else "per-layer, per-checkpoint split-A mean"),
                            "headline": "final layer"},
                 "models": {}}

    for model_name in models:
        mres: dict = {"yoneda": {}, "analogy": {}}
        for step in STEPS:
            npz_path = REPS / f"module2_{model_name}_step{step}.npz"
            if not npz_path.exists():
                continue
            z = np.load(npz_path)
            reps, words = z["reps"], [str(w) for w in z["words"]]
            words_analogy = [str(w) for w in z["words_analogy"]]
            n_layers = reps.shape[1]

            H_all = take(reps, words, all_concepts)
            H_A, H_B = take(reps, words, A), take(reps, words, B)
            P_mix = take(reps, words, probe_mixed)
            P_hf = take(reps, words, probe_hf50)
            mu = concept_mean(H_all, idx_A, center_scope)
            H_A_c, H_B_c = H_A - mu[None], H_B - mu[None]
            Phi = profiles(H_all - mu[None], P_mix - mu[None])         # (L, 400, n_mix)
            Phi_hf = profiles(H_all - mu[None], P_hf - mu[None])       # (L, 400, 50)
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
            from src.m0_analogy import SEMANTIC
            sem = [c for c in cat_cons if c in SEMANTIC]
            gram = [c for c in cat_cons if c not in SEMANTIC]
            mres["analogy"][str(step)] = {
                "n_questions": len(questions),
                "overall_acc_per_layer": acc.tolist(),
                "semantic_cons_per_layer": np.mean([cat_cons[c] for c in sem], axis=0).tolist(),
                "grammatical_cons_per_layer": np.mean([cat_cons[c] for c in gram], axis=0).tolist(),
                "random_cons_per_layer": rand_cons.tolist()}
            print(f"  metrics {model_name} step {step}: "
                  f"Yoneda-ness final {per_layer[-1]:.3f} (shuffled {shuf[-1]:.3f})",
                  flush=True)

        steps_done = sorted(int(s) for s in mres["yoneda"])
        if len(steps_done) >= 7:
            y = [mres["yoneda"][str(s)]["final_layer"] for s in steps_done]
            mres["changepoint"] = changepoint_2seg(steps_done, y)
            mres["changepoint"]["steps"] = steps_done
        out["models"][model_name] = mres

    output_path = results_dir / "module2_metrics.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    if center_scope == "split_A":
        from src.v2_common import save_json
        inputs = [REPS / f"module2_{m}_step{s}.npz" for m in models for s in STEPS
                  if (REPS / f"module2_{m}_step{s}.npz").exists()]
        save_json(output_path, out, input_paths=inputs,
                  vocab_paths=[DATA / "module2_vocab_pythia.json",
                               DATA / "analogy_filtered_pythia.json"])
    else:
        output_path.write_text(json.dumps(out, indent=1, default=lambda o: float(o)))
    print(f"metrics saved -> {output_path}")


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "metrics"])
    ap.add_argument("model", nargs="?", default=None)
    ap.add_argument("steps", nargs="*", type=int, default=None)
    ap.add_argument("--center-scope", choices=["all_concepts", "split_A"], default="all_concepts")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    args = ap.parse_args()

    if args.mode == "metrics":
        models = [args.model] if args.model else MODELS
        metrics(args.center_scope, args.results_dir, models)
        return

    torch.manual_seed(42)
    np.random.seed(42)
    RESULTS.mkdir(exist_ok=True)
    REPS.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    analogy = json.loads((DATA / "analogy_filtered_pythia.json").read_text())
    templates = [t["text"] for t in load_templates()]
    texts = load_collapse_texts()
    models = [args.model] if args.model else MODELS
    steps = args.steps or STEPS
    for model_name in models:
        for step in steps:
            print(f"=== {model_name} step {step} ===", flush=True)
            run_checkpoint(model_name, step, vocab, analogy, templates, texts)


if __name__ == "__main__":
    main()
