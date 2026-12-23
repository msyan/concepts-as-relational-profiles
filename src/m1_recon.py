"""Module 1 — core experiment: relational-shadow reconstruction (notes §4 module 1).

YSH-v2: a shared linear map R recovers a concept's representation from its scalar
profile (cosines to n probes), zero-shot on held-out concepts.

CRITICAL METHODOLOGY (the anisotropy confound, discovered on first run):
GPT-2 concept representations live in a narrow cone (mean pairwise cos 0.7-0.93),
so predicting the cone-mean direction yields cos ~0.97 for free — the raw
reconstruction metric saturates trivially: the shuffled-profile control
"succeeds" (0.975), a random-init model scores 1.000, and greedy ambiguity
cannot move. The metric then measures cone geometry, not relational
determination. Fix (standard in the representation literature): CENTER per layer
by the concept-distribution mean. The shared cone direction carries no
concept-distinguishing information; the Yoneda question is about what
distinguishes concepts. All headline numbers are centered; raw numbers are kept
in `curves_raw` / `controls_raw` to document the confound itself.

Chain: baseline -> probe-efficiency curve (5 strategies x n grid) -> crown
experiment A (zero-shot on split B) -> per-layer trajectory. Controls: shuffled
profiles (must fail), random-init model (lower bound), GloVe static embeddings
(Yoneda principle vs Transformer prior; Levy & Goldberg predict it is HIGH).
PCA directions as ceiling probes (projection features — an upper bound by
construction).

Run: python -m src.m1_recon
"""

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from src.protocol import concept_mean, greedy_rows

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "01_static_determinacy"
N_GRID = [5, 10, 20, 50, 100, 200, 500]
ALPHA = 1.0           # frozen regularization (notes §4 module 2)


def load_reps(name: str):
    z = np.load(ROOT / "data" / "reps" / name)
    return z["reps"], [str(w) for w in z["words"]]


def take(reps: np.ndarray, words: list[str], wanted: list[str]) -> np.ndarray:
    idx = {w: i for i, w in enumerate(words)}
    return reps[[idx[w] for w in wanted]]


def center(*arrs: np.ndarray, mu: np.ndarray) -> list[np.ndarray]:
    """Subtract the per-layer concept-distribution mean mu (L, d)."""
    return [a - mu[None, :, :] for a in arrs]


def profiles(H: np.ndarray, P: np.ndarray) -> np.ndarray:
    """H (Nc, L, d), P (Np, L, d) -> Phi (L, Nc, Np) of cosine similarities."""
    Hn = H / np.linalg.norm(H, axis=-1, keepdims=True)
    Pn = P / np.linalg.norm(P, axis=-1, keepdims=True)
    return np.einsum("cjd,pjd->jcp", Hn, Pn)


def ridge_zero_shot(Phi_A, H_A, Phi_B, H_B, alpha: float = ALPHA):
    reg = Ridge(alpha=alpha).fit(Phi_A, H_A)
    pred = reg.predict(Phi_B)
    cos = (pred * H_B).sum(1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(H_B, axis=1))
    return cos, reg.score(Phi_B, H_B), reg


def greedy_select(Phi_pool: np.ndarray, n_select: int) -> list[int]:
    """Relational-Shadow greedy probe construction, smooth ambiguity proxy:
    iteratively add the candidate minimizing the mean pairwise cosine of the
    concepts' normalized profile rows (lower = fewer shadow collisions).
    Phi_pool: (Nc, n_candidates) profiles at the reference layer."""
    Nc = Phi_pool.shape[0]

    def ambiguity(sel: list[int]) -> float:
        X = Phi_pool[:, sel]                               # (Nc, s) profile rows
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        C = X @ X.T
        return (C.sum() - Nc) / (Nc * (Nc - 1))

    selected: list[int] = []
    remaining = list(range(Phi_pool.shape[1]))
    for it in range(n_select):
        best, best_val = None, np.inf
        for c in remaining:
            val = ambiguity(selected + [c])
            if val < best_val:
                best, best_val = c, val
        selected.append(best)
        remaining.remove(best)
        if (it + 1) % 50 == 0:
            print(f"  greedy {it + 1}/{n_select}, ambiguity {best_val:.4f}", flush=True)
    return selected


def load_glove(wanted: set[str]) -> dict[str, np.ndarray]:
    path = ROOT / "data" / "glove" / "glove.6B.300d.txt"
    vecs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word = line.split(" ", 1)[0]
            if word in wanted:
                vecs[word] = np.fromstring(line.split(" ", 1)[1], sep=" ", dtype=np.float32)
    return vecs


def sweep(Phi: dict[str, np.ndarray], H_A, H_B, idx_A, idx_B, n_layers,
          pca_feats=None, with_r2: bool = False) -> dict:
    """Probe-efficiency curves for word strategies (+ optional PCA ceiling)."""
    out = {}
    for strat, P in Phi.items():
        cap = P.shape[2]
        for n in N_GRID:
            if n > cap:
                continue
            cos_curve, r2_curve = [], []
            for l in range(n_layers):
                P_l = P[l, :, :n]
                cos, r2, _ = ridge_zero_shot(P_l[idx_A], H_A[:, l, :],
                                             P_l[idx_B], H_B[:, l, :])
                cos_curve.append(cos.mean())
                r2_curve.append(r2)
            entry = {"cos": cos_curve}
            if with_r2:
                entry["r2"] = r2_curve
            out[f"{strat}@{n}"] = entry
    if pca_feats is not None:
        for n in N_GRID:
            if n > H_A.shape[0] - 1:
                continue                # PCA on 315 train samples caps at 314 components
            cos_curve = []
            for l in range(n_layers):
                fa, fb = pca_feats[l]
                cos, _, _ = ridge_zero_shot(fa[:, :n], H_A[:, l, :],
                                            fb[:, :n], H_B[:, l, :])
                cos_curve.append(cos.mean())
            out[f"pca@{n}"] = {"cos": cos_curve}
    return out


def control_battery(Phi_hf50, H_A, H_B, idx_A, idx_B, n_layers,
                    Phi_rand50=None, H_A_rand=None, H_B_rand=None, seed: int = 42) -> dict:
    """Shuffled-profile leakage control (+ optional random-init model control),
    highfreq n=50, per layer."""
    rng = np.random.default_rng(seed)
    res = {"zeroshot_B": [], "fit_A": [], "shuffled": [], "random_init": []}
    for l in range(n_layers):
        cos_B, _, reg = ridge_zero_shot(Phi_hf50[l][idx_A], H_A[:, l, :],
                                        Phi_hf50[l][idx_B], H_B[:, l, :])
        res["zeroshot_B"].append(cos_B.mean())
        pred_A = reg.predict(Phi_hf50[l][idx_A])
        res["fit_A"].append(((pred_A * H_A[:, l, :]).sum(1) /
                             (np.linalg.norm(pred_A, axis=1) * np.linalg.norm(H_A[:, l, :], axis=1))).mean())
        perm = rng.permutation(len(idx_A))
        _, _, reg_s = ridge_zero_shot(Phi_hf50[l][idx_A][perm], H_A[:, l, :],
                                      Phi_hf50[l][idx_B], H_B[:, l, :])
        pred_s = reg_s.predict(Phi_hf50[l][idx_B])
        res["shuffled"].append(((pred_s * H_B[:, l, :]).sum(1) /
                                (np.linalg.norm(pred_s, axis=1) * np.linalg.norm(H_B[:, l, :], axis=1))).mean())
        if Phi_rand50 is not None:
            cos_r, _, _ = ridge_zero_shot(Phi_rand50[l][idx_A], H_A_rand[:, l, :],
                                          Phi_rand50[l][idx_B], H_B_rand[:, l, :])
            res["random_init"].append(cos_r.mean())
    return res


def glove_control(A, B, all_concepts, probe_lists, with_center: bool,
                  center_scope: str = "all_concepts") -> dict:
    wanted = set(all_concepts)
    for v in probe_lists.values():
        wanted |= set(v)
    vecs = load_glove(wanted)
    missing = sorted(wanted - set(vecs))
    print(f"  glove coverage: {len(vecs)}/{len(wanted)}, missing e.g. {missing[:5]}")

    def gmat(ws):
        return np.stack([vecs[w] for w in ws])

    def gcos(X, Y):
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
        return Xn @ Yn.T

    gA, gB = gmat(A), gmat(B)
    if with_center:
        mu = (gmat(all_concepts).mean(axis=0, keepdims=True)
              if center_scope == "all_concepts" else gA.mean(axis=0, keepdims=True))
        gA, gB = gA - mu, gB - mu
    out = {}
    for strat, plist in probe_lists.items():
        P = gmat(plist[:50])
        if with_center:
            P = P - mu
        cos_g, r2_g, _ = ridge_zero_shot(gcos(gA, P), gA, gcos(gB, P), gB)
        out[f"glove_{strat}@50"] = {"zeroshot_B": cos_g.mean(), "r2": r2_g}
    out["glove_meta"] = {"coverage": len(vecs), "of": len(wanted)}
    return out


def main(center_scope: str = "all_concepts", results_dir: Path = RESULTS,
         greedy_output: Path | None = None) -> dict:
    np.random.seed(42)
    results_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((ROOT / "data" / "module1_vocab.json").read_text())
    concepts = vocab["concepts"]
    A, B = concepts["split_A"], concepts["split_B"]
    all_concepts = concepts["all"]

    reps, words = load_reps("module1_gpt2small.npz")
    reps_rand, _ = load_reps("module1_gpt2small_random.npz")
    H_all = take(reps, words, all_concepts)                 # (400, 12, 768)
    H_A, H_B = take(reps, words, A), take(reps, words, B)
    H_A_rand, H_B_rand = take(reps_rand, words, A), take(reps_rand, words, B)
    H_all_rand = take(reps_rand, words, all_concepts)
    n_layers = H_all.shape[1]

    probe_lists = {k: vocab["probes"][k] for k in ("highfreq", "random", "nsm")}
    P_all = {k: take(reps, words, v) for k, v in probe_lists.items()}
    pool = take(reps, words, vocab["probes"]["greedy_pool"])
    P_all_rand = {k: take(reps_rand, words, v) for k, v in probe_lists.items()}
    idx_A = [all_concepts.index(w) for w in A]
    idx_B = [all_concepts.index(w) for w in B]

    # ---- centering: shared all-concept (v1) or split-A-only (v2) mean ----
    mu = concept_mean(H_all, idx_A, center_scope)
    H_A_c, H_B_c = center(H_A, H_B, mu=mu)
    P_c = {k: (P - mu[None, :, :]) for k, P in P_all.items()}
    pool_c = pool - mu[None, :, :]
    mu_rand = concept_mean(H_all_rand, idx_A, center_scope)
    H_A_rand_c, H_B_rand_c = center(H_A_rand, H_B_rand, mu=mu_rand)
    P_rand_c = {k: (P - mu_rand[None, :, :]) for k, P in P_all_rand.items()}

    metrics: dict = {"config": {"alpha": ALPHA, "n_grid": N_GRID, "seed": 42,
                                "n_A": len(A), "n_B": len(B),
                                "center_scope": center_scope,
                                "centering": ("per-layer mean over 400 concepts"
                                              if center_scope == "all_concepts"
                                              else "per-layer mean over split A only")},
                     "curves": {}, "curves_raw": {}, "controls": {}, "controls_raw": {}}

    print("profiles (centered + raw)...", flush=True)
    Phi_c = {k: profiles(H_all - mu[None, :, :], P) for k, P in P_c.items()}
    Phi_raw = {k: profiles(H_all, P) for k, P in P_all.items()}
    Phi_pool_c = profiles(H_all - mu[None, :, :], pool_c)
    Phi_rand_c50 = profiles(H_all_rand - mu_rand[None, :, :],
                            P_rand_c["highfreq"])[:, :, :50]
    Phi_rand_raw50 = profiles(H_all_rand, P_all_rand["highfreq"])[:, :, :50]

    print("greedy probe selection (centered, reference layer 11)...", flush=True)
    sel = greedy_select(greedy_rows(Phi_pool_c[11], idx_A, center_scope), n_select=200)
    greedy_words = [vocab["probes"]["greedy_pool"][i] for i in sel]
    if greedy_output is not None:
        greedy_output.parent.mkdir(parents=True, exist_ok=True)
        greedy_payload = {
            "center_scope": center_scope,
            "reference_layer": 11,
            "pool": vocab["probes"]["greedy_pool"],
            "order": greedy_words,
        }
        if center_scope == "split_A":
            from src.v2_common import save_json
            save_json(greedy_output, greedy_payload,
                      input_paths=[ROOT / "data" / "reps" / "module1_gpt2small.npz"],
                      vocab_paths=[ROOT / "data" / "module1_vocab.json"])
        else:
            greedy_output.write_text(json.dumps(greedy_payload, indent=1))
    metrics["greedy"] = {"greedy_first20": greedy_words[:20], "reference_layer": 11,
                       "objective": "smooth ambiguity proxy on centered profiles"}
    Phi_c["greedy"] = Phi_pool_c[:, :, sel]
    Phi_raw["greedy"] = Phi_pool_c[:, :, sel]     # same words; raw values for contrast

    print("PCA ceiling (centered)...", flush=True)
    pca_feats = {}
    for l in range(n_layers):
        pca = PCA(n_components=min(max(N_GRID), len(A) - 1)).fit(H_A_c[:, l, :])
        pca_feats[l] = (pca.transform(H_A_c[:, l, :]), pca.transform(H_B_c[:, l, :]))

    print("sweep (centered)...", flush=True)
    metrics["curves"] = sweep(Phi_c, H_A_c, H_B_c, idx_A, idx_B, n_layers,
                              pca_feats=pca_feats, with_r2=True)
    print("sweep (raw, confound contrast)...", flush=True)
    metrics["curves_raw"] = sweep(Phi_raw, H_A, H_B, idx_A, idx_B, n_layers)

    print("controls...", flush=True)
    metrics["controls"]["highfreq@50"] = control_battery(
        Phi_c["highfreq"][:, :, :50], H_A_c, H_B_c, idx_A, idx_B, n_layers,
        Phi_rand50=Phi_rand_c50, H_A_rand=H_A_rand_c, H_B_rand=H_B_rand_c)
    metrics["controls_raw"]["highfreq@50"] = control_battery(
        Phi_raw["highfreq"][:, :, :50], H_A, H_B, idx_A, idx_B, n_layers,
        Phi_rand50=Phi_rand_raw50, H_A_rand=H_A_rand, H_B_rand=H_B_rand)

    print("GloVe control...", flush=True)
    metrics["controls"].update(glove_control(
        A, B, all_concepts, probe_lists, with_center=True, center_scope=center_scope))
    metrics["controls_raw"].update(glove_control(A, B, all_concepts, probe_lists, with_center=False))

    # synthetic i.i.d. Gaussian baseline: what profile-reconstruction yields for
    # maximum-entropy geometry (~sqrt(n/d)); anchors the scale next to the
    # degenerate low-rank random-init geometry
    g = np.random.default_rng(42)
    H_syn = g.normal(size=(len(all_concepts), 768))
    P_syn = g.normal(size=(500, 768))
    if center_scope == "all_concepts":
        H_syn -= H_syn.mean(axis=0, keepdims=True)
        P_syn -= P_syn.mean(axis=0, keepdims=True)
    else:
        mu_syn = H_syn[idx_A].mean(axis=0, keepdims=True)
        H_syn -= mu_syn
        P_syn -= mu_syn
    Phi_syn = profiles(H_syn[:, None, :], P_syn[:, None, :])[0, :, :50]
    cos_syn, _, _ = ridge_zero_shot(Phi_syn[idx_A], H_syn[idx_A],
                                    Phi_syn[idx_B], H_syn[idx_B])
    metrics["controls"]["synthetic_iid@50"] = {"zeroshot_B": cos_syn.mean()}

    output_path = results_dir / "module1_metrics.json"
    if center_scope == "split_A":
        from src.v2_common import save_json
        save_json(output_path, metrics,
                  input_paths=[ROOT / "data" / "reps" / "module1_gpt2small.npz",
                               ROOT / "data" / "reps" / "module1_gpt2small_random.npz",
                               ROOT / "data" / "glove" / "glove.6B.300d.txt"],
                  vocab_paths=[ROOT / "data" / "module1_vocab.json"])
    else:
        output_path.write_text(json.dumps(metrics, indent=1, default=lambda o: float(o)))
    print(f"metrics saved -> {output_path}")
    return metrics


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--center-scope", choices=["all_concepts", "split_A"], default="all_concepts")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--greedy-output", type=Path, default=None)
    args = ap.parse_args()
    main(args.center_scope, args.results_dir, args.greedy_output)
