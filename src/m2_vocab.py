"""Module 2 vocabulary: re-filter the module-1 concept/probe sets under the
Pythia (GPT-NeoX) tokenizer and freeze data/module2_vocab_pythia.json; also
re-filter the Google Analogy question set -> data/analogy_filtered_pythia.json
(module-0 reference-curve replay per its frozen definition in
results/01_static_determinacy/module0_analogy.md).

Rules (notes §9.3 kickoff checklist):
- concepts: the 400 module-1 concepts that survive the Pythia spaced-form
  single-token filter; per-category deficits are topped up from the m1_vocab
  source pools (CONCEPT_CATEGORIES) to restore the m1 per-category sizes;
- A/B split: survivors inherit their module-1 split membership; top-up words
  are split 80/20 stratified by category (seed 42);
- probes: the frozen "highfreq100 + NSM65" mixed set (notes §3 decision):
  highfreq = first 100 spaced-form single-token words of
  wordfreq top_n_list("en", 9000) disjoint from concepts; nsm = NSM_PRIMES
  filtered likewise;
- all probe sets disjoint from the concept set (notes §8.5).

Run: python -m src.m2_vocab
"""

import json
import random
from datetime import date
from pathlib import Path

from src.extract import load_model
from src.m1_vocab import CONCEPT_CATEGORIES, NSM_PRIMES, _words
from src.vocab import is_single_token_spaced

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
N_HIGHFREQ = 100


def fast_filter_spaced(model, words: list[str]) -> dict[str, bool]:
    """Batch version of is_single_token_spaced: one fast-tokenizer call for the
    whole list instead of one model.to_tokens call per word (same semantics:
    the canonical spaced form must encode to exactly one token)."""
    enc = model.tokenizer([" " + w for w in words], add_special_tokens=False)["input_ids"]
    return {w: len(ids) == 1 for w, ids in zip(words, enc)}


def verify_fast_filter(model, words: list[str], n: int = 300) -> None:
    """Guard the fast filter against the slow reference on a sample."""
    sample = random.Random(42).sample(words, min(n, len(words)))
    fast = fast_filter_spaced(model, sample)
    slow = {w: is_single_token_spaced(model, w) for w in sample}
    assert fast == slow, "fast filter disagrees: " + str(
        [(w, fast[w], slow[w]) for w in sample if fast[w] != slow[w]][:5])


def build_concepts(model, seed: int = 42) -> dict:
    """Surviving m1 concepts + top-ups from the same pools to restore m1 sizes."""
    m1 = json.loads((DATA / "module1_vocab.json").read_text())["concepts"]
    rng = random.Random(seed)

    # unique pool words, first-category ownership (m1 dedup rule)
    owner: dict[str, str] = {}
    for cat, text in CONCEPT_CATEGORIES.items():
        for w in _words(text):
            owner.setdefault(w, cat)
    ok = fast_filter_spaced(model, list(owner))
    pools: dict[str, list[str]] = {}
    for w, cat in owner.items():
        if ok[w]:
            pools.setdefault(cat, []).append(w)
    passing = {w for w, v in ok.items() if v}

    m1_cats = m1["categories"]                       # includes "_extra"
    selected: dict[str, list[str]] = {}
    rejected: dict[str, str] = {}
    chosen: set[str] = set()
    for cat, m1_words in m1_cats.items():
        survivors = []
        for w in m1_words:
            if w in passing:
                survivors.append(w)
            else:
                rejected[w] = "multi-token (pythia)"
        selected[cat] = survivors
        chosen.update(survivors)

    # top-ups: per category first, then a global round for "_extra"
    for cat, m1_words in m1_cats.items():
        deficit = len(m1_words) - len(selected[cat])
        if deficit <= 0:
            continue
        if cat in pools:
            cands = [w for w in pools[cat] if w not in chosen]
        else:                                        # "_extra": global leftovers
            cands = [w for w in sorted(passing) if w not in chosen]
        rng.shuffle(cands)
        selected[cat] += cands[:deficit]
        chosen.update(cands[:deficit])

    concepts = sorted(chosen)
    # A/B split: survivors inherit m1 membership, top-ups split 80/20 per category
    m1_a, m1_b = set(m1["split_A"]), set(m1["split_B"])
    split_a = sorted(w for w in concepts if w in m1_a)
    split_b = sorted(w for w in concepts if w in m1_b)
    for cat, ws in selected.items():
        new = [w for w in ws if w not in m1_a and w not in m1_b]
        rng.shuffle(new)
        n_b = max(1, round(len(new) * 0.2)) if new else 0
        split_b += new[:n_b]
        split_a += new[n_b:]
    return {"categories": {c: sorted(ws) for c, ws in selected.items()},
            "all": concepts,
            "split_A": sorted(split_a), "split_B": sorted(split_b),
            "rejected_from_m1": rejected}


def build_probes(model, concept_set: set[str]) -> dict:
    """Frozen mixed probe set: highfreq100 + NSM (notes §3 decision for module 2)."""
    from wordfreq import top_n_list
    cand = [w for w in top_n_list("en", 9000) if w.isalpha()]
    ok = fast_filter_spaced(model, cand)
    avail = [w for w in cand if ok[w] and w not in concept_set]
    highfreq = avail[:N_HIGHFREQ]
    nsm_ok = fast_filter_spaced(model, _words(NSM_PRIMES))
    nsm = sorted(w for w in _words(NSM_PRIMES)
                 if w not in concept_set and nsm_ok[w])
    mixed = list(dict.fromkeys(highfreq + nsm))      # dedupe, highfreq order first
    return {"highfreq": highfreq, "nsm": nsm, "mixed": mixed}


def build_analogy(model) -> dict:
    """Re-filter the frozen GPT-2-filtered analogy questions under the Pythia
    tokenizer (module-0 reference curve's frozen definition)."""
    src = json.loads((DATA / "analogy_filtered.json").read_text())
    questions = src["questions"]
    vocab = sorted({q[k] for q in questions for k in "abcd"})
    ok = fast_filter_spaced(model, vocab)
    kept = [q for q in questions if all(ok[q[k]] for k in "abcd")]
    out = {
        "metadata": {"tokenizer": "pythia (GPT-NeoX via EleutherAI/pythia-160m)",
                     "seed": 42,
                     "source": "data/analogy_filtered.json re-filtered (itself from tomasmcz/word2vec_analogy)",
                     "filter": "all four words single-token in spaced form; original case kept"},
        "questions": kept,
        "rejected_words": sorted(w for w, v in ok.items() if not v),
    }
    (DATA / "analogy_filtered_pythia.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False))
    return {"kept": len(kept), "of": len(questions),
            "vocab": len({q[k] for q in kept for k in "abcd"})}


def main():
    # any pythia checkpoint gives the same tokenizer; use a cached one.
    # (Never load without checkpoint_value here: the no-checkpoint TL path can
    # hang on mirror HTTP; the checkpoint fallback path is the proven one.)
    model = load_model("pythia-160m", checkpoint_value=143000)
    print("model loaded; verifying fast filter...", flush=True)
    probe_words = list({w for t in CONCEPT_CATEGORIES.values() for w in _words(t)}
                       | set(_words(NSM_PRIMES)))
    verify_fast_filter(model, probe_words)
    print("fast filter verified against is_single_token_spaced", flush=True)

    concepts = build_concepts(model)
    print("concepts built", flush=True)
    concept_set = set(concepts["all"])
    probes = build_probes(model, concept_set)
    print("probes built", flush=True)
    analogy = build_analogy(model)

    out = {
        "metadata": {"tokenizer": "pythia (GPT-NeoX via EleutherAI/pythia-160m)",
                     "created": str(date.today()), "seed": 42,
                     "filter": "spaced-form single-token (module-0 rule)",
                     "rule": "m1 concepts re-filtered + per-category top-up from m1 pools; "
                             "A/B inherited for survivors, top-ups split 80/20 (notes §9.3)",
                     "n_concepts": len(concepts["all"]),
                     "n_split_A": len(concepts["split_A"]), "n_split_B": len(concepts["split_B"]),
                     "probes": "frozen mixed set highfreq100 + NSM (notes §3)",
                     "disjointness": "all probe sets disjoint from concepts (notes §8.5)"},
        "concepts": concepts,
        "probes": probes,
    }
    (DATA / "module2_vocab_pythia.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False))

    print(f"concepts: {len(concepts['all'])} "
          f"(A {len(concepts['split_A'])} / B {len(concepts['split_B'])}), "
          f"rejected from m1: {len(concepts['rejected_from_m1'])}")
    print(f"probes: highfreq {len(probes['highfreq'])}, nsm {len(probes['nsm'])}, "
          f"mixed {len(probes['mixed'])}")
    print(f"analogy: {analogy['kept']}/{analogy['of']} questions kept, "
          f"vocab {analogy['vocab']}")
    for name, ps in probes.items():
        overlap = concept_set & set(ps)
        assert not overlap, f"{name} overlaps concepts: {overlap}"
    print("disjointness OK")


if __name__ == "__main__":
    main()
