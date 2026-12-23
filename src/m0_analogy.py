"""Module 0 — baseline reproduction: word analogy (3CosAdd) + relation-direction
consistency, GPT-2 Small, protocol B representations (same extraction protocol as
module 1, for cross-module comparability).

Purpose (notes §4): (a) validate the full pipeline on a known result; (b) define
the reference curve that module 2 replays across Pythia checkpoints. NOT a paper
selling point.

Data: Google Analogy Test (tomasmcz/word2vec_analogy mirror of questions-words),
14 categories, downloaded to data/analogy/raw/. Filtered (single-token, both
surface forms) and frozen to data/analogy_filtered.json.

Run: python -m src.m0_analogy
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.extract import load_model, extract_residual, find_target_positions, instantiate
from src.vocab import is_single_token_spaced, load_templates

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "analogy" / "raw"
REPS = ROOT / "data" / "reps"
RESULTS = ROOT / "results" / "01_static_determinacy"
SEMANTIC = {"capital-common-countries", "capital-world", "city-in-state", "currency", "family"}


def load_questions() -> list[dict]:
    qs = []
    for f in sorted(RAW.glob("*.csv")):
        cat = f.name.rsplit("_001", 1)[0]
        with open(f) as fh:
            for row in csv.DictReader(fh):
                # keep the dataset's original case: capitalized proper nouns
                # (" Ghana") are often single GPT-2 tokens where lowercase splits
                words = [row[f"word_{k}"].strip() for k in "abcd"]
                if any((" " in w) or ("_" in w) or ("-" in w) for w in words):
                    continue
                qs.append({"category": cat, "a": words[0], "b": words[1],
                           "c": words[2], "d": words[3]})
    return qs


def build_filtered(model, questions: list[dict]) -> tuple[list[dict], list[str]]:
    """Keep only questions whose four words are all single-token in the canonical
    spaced form (sentence-initial multi-token handled by span-mean extraction).
    Freeze to data/analogy_filtered.json."""
    vocab = sorted({w for q in questions for w in (q["a"], q["b"], q["c"], q["d"])})
    ok = {w: is_single_token_spaced(model, w) for w in vocab}
    kept = [q for q in questions
            if all(ok[q[k]] for k in "abcd")]
    frozen = {
        "metadata": {"tokenizer": "gpt2", "seed": 42,
                     "source": "tomasmcz/word2vec_analogy (questions-words mirror)",
                     "filter": "all four words single-token in spaced form; original case kept; multiword entries dropped"},
        "questions": kept,
        "rejected_words": sorted(w for w, v in ok.items() if not v),
    }
    (ROOT / "data" / "analogy_filtered.json").write_text(
        json.dumps(frozen, indent=1, ensure_ascii=False))
    return kept, sorted({w for q in kept for w in (q["a"], q["b"], q["c"], q["d"])})


@torch.no_grad()
def extract_vocab_reps(model, words: list[str], templates: list[dict]) -> np.ndarray:
    """Protocol B for every word -> (n_words, n_layers, d)."""
    texts = [t["text"] for t in templates]
    reps = []
    for i, w in enumerate(words):
        per_tpl = []
        for tpl in texts:
            pos = find_target_positions(model, tpl, w)
            per_tpl.append(extract_residual(model, instantiate(tpl, w), pos).numpy())
        reps.append(np.stack(per_tpl).mean(axis=0))
        if (i + 1) % 200 == 0:
            print(f"  extracted {i + 1}/{len(words)}", flush=True)
    return np.stack(reps)


def eval_3cosadd(reps: np.ndarray, words: list[str], questions: list[dict]
                 ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per-layer 3CosAdd accuracy, overall and per category.
    Candidates: the filtered analogy vocabulary, excluding the three query words."""
    idx = {w: i for i, w in enumerate(words)}
    acc = np.zeros(reps.shape[1])
    per_cat: dict[str, list] = {}
    for l in range(reps.shape[1]):
        H = reps[:, l, :]
        Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
        correct, total = 0, 0
        for q in questions:
            ia, ib, ic, id_ = (idx[q[k]] for k in "abcd")
            query = Hn[ib] - Hn[ia] + Hn[ic]
            query /= np.linalg.norm(query)          # true cosine similarities
            sims = Hn @ query
            sims[[ia, ib, ic]] = -np.inf
            hit = int(sims.argmax() == id_)
            correct += hit
            total += 1
            per_cat.setdefault(q["category"], []).append((l, hit))
        acc[l] = correct / total
    cat_acc = {c: np.zeros(reps.shape[1]) for c in per_cat}
    for c, hits in per_cat.items():
        arr = np.array(hits)          # (n_q_in_cat, 2): layer, hit
        for l in range(reps.shape[1]):
            cat_acc[c][l] = arr[arr[:, 0] == l, 1].mean()
    return acc, cat_acc


def direction_consistency(reps: np.ndarray, words: list[str], questions: list[dict],
                          n_random: int = 200, seed: int = 42
                          ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per category: mean pairwise cosine of normalized offset vectors (b - a),
    per layer. Random-pair baseline with the same statistic."""
    idx = {w: i for i, w in enumerate(words)}
    rng = np.random.default_rng(seed)
    cats: dict[str, list[tuple[int, int]]] = {}
    for q in questions:
        cats.setdefault(q["category"], []).append((idx[q["a"]], idx[q["b"]]))

    def consistency(pairs: list[tuple[int, int]], l: int) -> float:
        H = reps[:, l, :]
        offs = np.stack([H[j] - H[i] for i, j in pairs])
        offs /= np.linalg.norm(offs, axis=1, keepdims=True)
        C = offs @ offs.T
        n = C.shape[0]
        return (C.sum() - n) / (n * (n - 1))

    n_layers = reps.shape[1]
    cat_cons = {c: np.array([consistency(p, l) for l in range(n_layers)])
                for c, p in cats.items() if len(p) >= 4}
    all_pairs = [(i, j) for i in range(len(words)) for j in range(i + 1, len(words))]
    sel = rng.choice(len(all_pairs), size=min(n_random, len(all_pairs)), replace=False)
    rand_pairs = [all_pairs[i] for i in sel]
    rand_cons = np.array([consistency(rand_pairs, l) for l in range(n_layers)])
    return cat_cons, rand_cons


def qualitative_neighbors(reps: np.ndarray, words: list[str], topk: int = 5) -> list[dict]:
    """king - man + woman ≈ ? per layer (classic qualitative display)."""
    idx = {w: i for i, w in enumerate(words)}
    if not all(w in idx for w in ("king", "man", "woman")):
        return []
    out = []
    for l in range(reps.shape[1]):
        H = reps[:, l, :]
        Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
        query = Hn[idx["king"]] - Hn[idx["man"]] + Hn[idx["woman"]]
        query /= np.linalg.norm(query)              # true cosine similarities
        sims = Hn @ query
        sims[[idx["king"], idx["man"], idx["woman"]]] = -np.inf
        top = sims.argsort()[::-1][:topk]
        out.append({"layer": l, "neighbors": [(words[i], round(float(sims[i]), 3)) for i in top]})
    return out


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    RESULTS.mkdir(exist_ok=True)

    model = load_model("gpt2-small")
    templates = load_templates()
    questions = load_questions()
    print(f"raw questions: {len(questions)}")
    kept, words = build_filtered(model, questions)
    print(f"after single-token filter: {len(kept)} questions, {len(words)} vocab words")

    print("extracting protocol-B reps for analogy vocab...", flush=True)
    reps = extract_vocab_reps(model, words, templates)          # (V, 12, 768)
    np.savez(REPS / "analogy_words_gpt2small.npz", reps=reps, words=np.array(words))

    print("3CosAdd...", flush=True)
    acc, cat_acc = eval_3cosadd(reps, words, kept)
    print("direction consistency...", flush=True)
    cat_cons, rand_cons = direction_consistency(reps, words, kept)
    neighbors = qualitative_neighbors(reps, words)

    sem = [c for c in cat_acc if c in SEMANTIC]
    gram = [c for c in cat_acc if c not in SEMANTIC]
    sem_acc = np.mean([cat_acc[c] for c in sem], axis=0) if sem else np.zeros(12)
    gram_acc = np.mean([cat_acc[c] for c in gram], axis=0) if gram else np.zeros(12)
    sem_cons = np.mean([cat_cons[c] for c in cat_cons if c in SEMANTIC], axis=0)
    gram_cons = np.mean([cat_cons[c] for c in cat_cons if c not in SEMANTIC], axis=0)

    layers = np.arange(12)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(layers, acc, "o-", label="overall")
    axes[0].plot(layers, sem_acc, "s--", label="semantic (5 cats)")
    axes[0].plot(layers, gram_acc, "^--", label="grammatical (9 cats)")
    axes[0].set_xlabel("layer"); axes[0].set_ylabel("accuracy")
    axes[0].set_title("3CosAdd analogy accuracy, GPT-2 small")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(layers, sem_cons, "s-", label="semantic consistency")
    axes[1].plot(layers, gram_cons, "^-", label="grammatical consistency")
    axes[1].plot(layers, rand_cons, ":", color="gray", label="random pairs (control)")
    axes[1].set_xlabel("layer"); axes[1].set_ylabel("mean pairwise cos of offsets")
    axes[1].set_title("relation-direction consistency")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "module0_layerwise.png", dpi=150)

    def row(c): return f"| {c} | {len([q for q in kept if q['category'] == c])} | " \
        f"{cat_acc[c].mean():.3f} | {cat_acc[c][11]:.3f} | {cat_cons[c].mean():.3f} |"
    lines = ["# Module 0 — Analogy Baseline (GPT-2 small, protocol B)\n",
             f"Questions: {len(kept)}/{len(questions)} after single-token filter; "
             f"vocab {len(words)}. Candidates for argmax: the filtered analogy vocabulary "
             f"minus the 3 query words. Seed 42, float32.\n",
             "| category | n | 3CosAdd mean (layers) | 3CosAdd layer 11 | direction consistency mean |",
             "|----------|---|----------------------|------------------|---------------------------|"]
    lines += [row(c) for c in sorted(cat_acc)]
    lines += ["",
              f"**overall accuracy**: mean {acc.mean():.3f}, best layer {int(acc.argmax())} "
              f"({acc.max():.3f}), layer 0 {acc[0]:.3f}, layer 11 {acc[11]:.3f}",
              f"**semantic mean**: {sem_acc.mean():.3f}; **grammatical mean**: {gram_acc.mean():.3f}",
              f"**random-pair control consistency**: mean {rand_cons.mean():.3f} "
              f"(category consistency should clearly exceed this)",
              "\n## king - man + woman, top-5 neighbors per layer\n"]
    lines += [f"- L{n['layer']}: " + ", ".join(f"{w} ({s})" for w, s in n["neighbors"])
              for n in neighbors]
    lines += ["\n## Module-2 reference curve (frozen definition)\n",
              "For each Pythia checkpoint: re-filter this question set by the Pythia "
              "tokenizer's single-token rule, re-extract protocol-B reps, then replay "
              "(1) overall 3CosAdd accuracy per layer and (2) semantic/grammatical "
              "direction consistency per layer. Random-pair control with the same seed.",
              "\nFigure: `results/01_static_determinacy/module0_layerwise.png`. Reps: `data/reps/analogy_words_gpt2small.npz`. "
              "Filtered set: `data/analogy_filtered.json`."]
    lines.append("""
## 术语与阅读指南（2026-09-22 补）

- **Google Analogy Test（questions-words）**：Mikolov et al. 2013 的类比测验集，19544 题、14 类。每题形如"a 之于 b 如同 c 之于 ?"（记作 a:b::c:d，例 man:woman::king:queen）；答对 = 在候选词表中 argmax 命中 d。本项目用 tomasmcz/word2vec_analogy 镜像。
- **单token过滤（spaced form）**：只保留四个词在 GPT-2 BPE 下都是单 token 的题（词形取带前导空格的句中形式，如 " king"）；过滤后 10885 题、640 词。3CosAdd 的候选词表 = 这 640 词减去该题的 3 个查询词（a、b、c）。
- **协议B（protocol B，表示提取）**：把词 w 填入 12 个模板句的 X 槽（句首 X 不加前导空格），逐层取目标词 token span 上残差流的均值，再对 12 个模板取均值 → 每词每层一个 768 维向量。层 l 的表示 = `blocks.{l}.hook_resid_post`（第 l 个 transformer block 的输出残差流）：L0 = 第一个 block 的输出，L11 = 最后一个 block 的输出（未经 ln_final）。
- **3CosAdd**：Mikolov et al. 2013 的类比求解规则。对 a:b::c:d，先把每个词的表示 L2 归一化得 ê(·)，查询向量 q = normalize(ê(b) − ê(a) + ê(c))，在候选词表中取与 q 余弦最大者；准确率 = 命中率。（本实现两次归一化，是"真余弦"版 3CosAdd。）
- **direction consistency（方向一致性）**：检验"关系 = 单一线性方向"假说（parallelogram 模型）。类别内每个词对 (a,b) 取偏移 o = rep(b) − rep(a)（原始、未归一化表示之差），把每个 o 归一化后计算类别内平均两两余弦（不含自身对）。≈1 = 该关系共享同一方向；≈0 = 各词对方向互不相关。逐层计算，表中为 12 层均值。
- **random-pair control（随机词对对照）**：从 640 词随机抽 200 对做同一统计（seed 42）→ 0.050。类别一致性必须显著超过它才有意义。
- **semantic / grammatical 类别**：前 5 类（capital-common-countries、capital-world、city-in-state、currency、family）是语义关系；gram1–gram9 是语法/形态关系。
- **"高准确率 + 中等一致性"为何不矛盾**：3CosAdd 是 argmax——只要求查询向量离正确答案最近，不要求所有词对的偏移严格平行。一致性 ~0.5（远高于随机的 0.05）说明关系方向只被部分共享。这正是本项目的入口：若概念身份不完全由单一线性方向承载，它可能由"与全部 probe 的标量关系整体"（关系档案）承载——即模块1测量的 Yoneda-ness。
- **currency 为何失败（0.199）**：已知难点：货币词低频且多义（won、dram 等），且在仅 640 词的候选表中 argmax 易被高频词抢占。其余相对较低的是 city-in-state（0.799）与 gram2-opposite（0.799）。
- **本模块定位**：管道验证（复现已知现象：king−man+woman≈queen 全层成立、语法类 0.937 > 语义类 0.788）+ 冻结模块2参照曲线的定义（见上节）。不是论文卖点（notes §4）。""")
    (RESULTS / "module0_analogy.md").write_text("\n".join(lines))
    print("\n".join(lines[:25]))


if __name__ == "__main__":
    main()
