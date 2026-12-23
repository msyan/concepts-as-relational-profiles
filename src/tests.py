"""T5 unit tests. Run: python -m src.tests

UT1: synthetic attention pattern -> exact expected induction score
UT2: index alignment on a toy repeat sequence
UT3: output shapes on real models (gpt2-small, pythia-160m)
UT4: single-token filter accepts/rejects correctly
"""

import json
from pathlib import Path

import numpy as np
import torch

from src.extract import load_model, extract_residual
from src.induction import _score_from_pattern, induction_scores, make_repeat_sequences
from src.m1_recon import greedy_select, profiles
from src.protocol import concept_mean, greedy_rows
from src.v2_common import make_metadata, sha256_file
from src.vocab import is_single_token

ROOT = Path(__file__).resolve().parent.parent


def ut1_synthetic_pattern():
    """Hand-built (1,1,8,8) pattern, L=4: 1.0 at (q, q-3) for q in {4,5,6}, else 0.
    Expected score = 1.0 - 1/8 = 0.875."""
    L = 4
    pattern = torch.zeros(1, 1, 2 * L, 2 * L)
    for q in range(L, 2 * L - 1):          # q in {4,5,6}
        pattern[0, 0, q, q - L + 1] = 1.0
    score = _score_from_pattern(pattern)
    expected = 1.0 - 1.0 / 8
    assert abs(score.item() - expected) < 1e-6, f"UT1 failed: {score.item()} != {expected}"
    print(f"UT1 passed (score = {score.item():.3f})")


def ut2_index_alignment():
    """Toy sequence [a,b,c,d,a,b,c,d] (L=4): induction target of q is q-L+1."""
    L = 4
    targets = {q: q - L + 1 for q in range(L, 2 * L - 1)}
    assert targets[4] == 1 and targets[6] == 3, f"UT2 failed: {targets}"
    # cross-check against the diagonal used in _score_from_pattern
    pattern = torch.zeros(1, 1, 8, 8)
    for q, k in targets.items():
        pattern[0, 0, q, k] = 1.0
    diag = pattern.diagonal(offset=1 - L, dim1=-2, dim2=-1)[0, 0, 1:-1]
    assert torch.all(diag == 1.0), "UT2 failed: diagonal extraction misaligned"
    print(f"UT2 passed (targets = {targets})")


def ut3_shapes():
    gpt2 = load_model("gpt2-small")
    reps = extract_residual(gpt2, " dog")
    assert reps.shape == (12, 768), f"UT3 failed: extract_residual {reps.shape}"
    pythia = load_model("pythia-160m", checkpoint_value=143000)
    seqs = make_repeat_sequences(pythia, n_seqs=4, half_len=20)
    scores = induction_scores(pythia, seqs)
    assert scores.shape == (12, 12), f"UT3 failed: induction_scores {scores.shape}"
    print("UT3 passed (extract_residual (12,768), induction_scores (12,12))")


def ut4_single_token_filter():
    model = load_model("gpt2-small")
    assert is_single_token(model, "the"), "UT4 failed: 'the' rejected"
    assert is_single_token(model, "dog"), "UT4 failed: 'dog' rejected"
    # a word GPT-2 is known to split into multiple BPE pieces must be rejected
    assert not is_single_token(model, "pterodactyl"), "UT4 failed: 'pterodactyl' accepted"
    print("UT4 passed (the/dog accepted, pterodactyl rejected)")


def ut5_v2_b_invariance():
    rng = np.random.default_rng(7)
    H = rng.normal(size=(9, 2, 5)).astype(np.float32)
    P = rng.normal(size=(4, 2, 5)).astype(np.float32)
    idx_A = [0, 1, 2, 3, 4]
    changed = H.copy()
    changed[5:] = rng.normal(size=(4, 2, 5)) * 100
    mu1 = concept_mean(H, idx_A, "split_A")
    mu2 = concept_mean(changed, idx_A, "split_A")
    assert np.array_equal(mu1, mu2), "UT5 failed: B changed the split-A mean"
    assert not np.array_equal(concept_mean(H, idx_A), concept_mean(changed, idx_A)), \
        "UT5 failed: synthetic control does not exercise all-concept centering"
    phi1 = profiles(H - mu1[None], P - mu1[None])
    phi2 = profiles(changed - mu2[None], P - mu2[None])
    rows1 = greedy_rows(phi1[-1], idx_A, "split_A")
    rows2 = greedy_rows(phi2[-1], idx_A, "split_A")
    assert greedy_select(rows1, 3) == greedy_select(rows2, 3), \
        "UT5 failed: B changed the split-A greedy order"
    print("UT5 passed (split-A mean and greedy order are invariant to B)")


def ut6_v1_cached_replay_and_hash():
    from src.m2_stats import recompute_checkpoint
    vocab = json.loads((ROOT / "data" / "module2_vocab_pythia.json").read_text())
    frozen = json.loads((ROOT / "results" / "02_training_dynamics" /
                         "module2_metrics.json").read_text())
    path = ROOT / "data" / "reps" / "module2_pythia-160m_step128.npz"
    before = sha256_file(path)
    rec = recompute_checkpoint("pythia-160m", 128, vocab)
    ref = frozen["models"]["pythia-160m"]["yoneda"]["128"]
    for key in ("per_layer", "shuffled_per_layer", "fit_A_per_layer", "highfreq50_per_layer"):
        diff = float(np.abs(np.asarray(rec[key]) - np.asarray(ref[key])).max())
        assert diff < 1e-6, f"UT6 failed: v1 {key} diff {diff}"
    assert sha256_file(path) == before, "UT6 failed: raw representation hash changed"
    print("UT6 passed (v1 cached replay <1e-6; raw SHA-256 unchanged)")


def ut7_v2_metadata():
    metadata = make_metadata(
        input_paths=[ROOT / "data" / "reps" / "module1_gpt2small.npz"],
        vocab_paths=[ROOT / "data" / "module1_vocab.json"])
    assert metadata["protocol"]["center_scope"] == "split_A"
    assert metadata["code"]["base_commit"]
    assert metadata["input_sha256"] and metadata["vocab_sha256"]
    print("UT7 passed (v2 protocol, code, vocab, and input hashes present)")


if __name__ == "__main__":
    import sys
    ut1_synthetic_pattern()
    ut2_index_alignment()
    ut5_v2_b_invariance()
    ut6_v1_cached_replay_and_hash()
    ut7_v2_metadata()
    if "--fast" not in sys.argv:
        ut4_single_token_filter()
        ut3_shapes()
    print("All requested unit tests passed.")
