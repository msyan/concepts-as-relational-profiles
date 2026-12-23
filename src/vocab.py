"""T2: pilot vocabulary (60 words, hardcoded for reproducibility) + single-token
filter + high-frequency probe set. Run `python -m src.vocab` to build
data/pilot_vocab.json (frozen afterwards; changes require a recorded reason).
"""

import json
from datetime import date
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

PILOT_CATEGORIES = {
    "animals":     ["dog", "cat", "horse", "bird", "fish", "lion", "tiger", "bear", "wolf", "snake"],
    "tools":       ["hammer", "knife", "screwdriver", "saw", "drill", "wrench", "shovel", "needle", "scissors", "brush"],
    "foods":       ["bread", "cheese", "apple", "rice", "meat", "milk", "sugar", "salt", "egg", "soup"],
    "professions": ["doctor", "teacher", "lawyer", "farmer", "nurse", "engineer", "writer", "painter", "singer", "judge"],
    "body":        ["hand", "foot", "head", "eye", "ear", "mouth", "arm", "leg", "finger", "heart"],
    "abstract":    ["justice", "freedom", "truth", "beauty", "time", "death", "love", "war", "peace", "power"],
}

# Fallback for wordfreq (source: hand-picked common English words, >50 so the
# single-token filter can drop some and still yield 50).
FALLBACK_HIGHFREQ = [
    "the", "of", "and", "to", "in", "is", "you", "that", "it", "he",
    "was", "for", "on", "are", "as", "with", "his", "they", "at", "be",
    "this", "have", "from", "or", "one", "had", "by", "but", "not", "what",
    "all", "were", "we", "when", "your", "can", "said", "there", "use", "each",
    "which", "she", "do", "how", "their", "if", "will", "up", "other", "about",
    "out", "many", "then", "them", "these", "so", "some", "her", "would", "make",
]


def is_single_token(model, word: str) -> bool:
    """Both surface forms — leading space (mid-sentence) and none (sentence-initial)
    — must be single tokens."""
    spaced = len(model.to_tokens(" " + word, prepend_bos=False)[0]) == 1
    initial = len(model.to_tokens(word, prepend_bos=False)[0]) == 1
    return spaced and initial


def is_single_token_spaced(model, word: str) -> bool:
    """Only the canonical spaced form must be a single token. Used by module 0/1:
    sentence-initial multi-token words are handled by span-mean extraction
    (find_target_positions returns the whole span)."""
    return len(model.to_tokens(" " + word, prepend_bos=False)[0]) == 1


def build_vocab(model, n_probes: int = 50) -> dict:
    concept_words = {w for ws in PILOT_CATEGORIES.values() for w in ws}
    categories, rejected = {}, {}
    for cat, words in PILOT_CATEGORIES.items():
        kept = []
        for w in words:
            if is_single_token(model, w):
                kept.append(w)
            else:
                rejected[w] = "multi-token"
        categories[cat] = kept

    try:
        from wordfreq import top_n_list
        candidates = top_n_list("en", 500)
        probe_source = "wordfreq.top_n_list('en', 500)"
    except Exception:
        candidates = FALLBACK_HIGHFREQ
        probe_source = "hardcoded fallback (wordfreq unavailable)"

    probes = []
    for w in candidates:
        if len(probes) >= n_probes:
            break
        if w in concept_words:          # notes §8.5: probes and concepts must be disjoint
            continue
        if is_single_token(model, w):
            probes.append(w)

    return {
        "metadata": {"tokenizer": "gpt2", "created": str(date.today()), "seed": 42,
                     "probe_source": probe_source},
        "categories": categories,
        "probes_highfreq50": probes,
        "rejected": rejected,
    }


def load_vocab() -> dict:
    return json.loads((DATA / "pilot_vocab.json").read_text())


def load_templates() -> list[dict]:
    return json.loads((DATA / "templates.json").read_text())["templates"]


if __name__ == "__main__":
    from src.extract import load_model
    model = load_model("gpt2-small")
    vocab = build_vocab(model)
    (DATA / "pilot_vocab.json").write_text(json.dumps(vocab, indent=2, ensure_ascii=False))
    n_kept = sum(len(ws) for ws in vocab["categories"].values())
    print(f"concepts kept: {n_kept}/60, rejected: {vocab['rejected']}")
    print(f"probes ({len(vocab['probes_highfreq50'])}): {vocab['probes_highfreq50']}")
