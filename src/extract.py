"""T1: representation extraction (shared by modules 0/1).

Conventions: seed 42, float32, CPU device. Returned tensors are on CPU so
downstream sklearn/numpy code is simple.
"""

import json
import time
from pathlib import Path

import torch
from transformer_lens import HookedTransformer

# CPU, not MPS: TransformerLens warns that MPS may produce silently incorrect
# results with this torch version (issue #1178). At pilot scale CPU costs only
# minutes; the plan's risk table explicitly allows full-CPU for MPS issues.
DEVICE = "cpu"
RESULTS = Path(__file__).resolve().parent.parent / "archives" / "pilot" / "results"


@torch.no_grad()
def load_model(name: str, device: str = DEVICE, checkpoint_value: int | None = None) -> HookedTransformer:
    kwargs = {"device": device}
    if checkpoint_value is not None:
        kwargs["checkpoint_value"] = checkpoint_value
    ROOT = Path(__file__).resolve().parent.parent
    local = None
    if checkpoint_value is not None:
        # Pre-downloaded local revision takes precedence (curl channel; python
        # huggingface_hub TLS is intermittently blocked on this network, and a
        # python-side download would fill the HF cache with a duplicate copy).
        alt = ROOT / "data" / f"models{name.split('-')[-1]}" / f"step{checkpoint_value}"
        if (alt / "model.safetensors").exists():
            local = str(alt)
    if local is not None:
        from transformers import AutoModelForCausalLM
        hf_model = AutoModelForCausalLM.from_pretrained(local)
        kwargs.pop("checkpoint_value")
        model = HookedTransformer.from_pretrained(name, hf_model=hf_model, **kwargs)
    else:
        try:
            model = HookedTransformer.from_pretrained(name, **kwargs)
        except Exception:
            if checkpoint_value is None:
                raise
            # Fallback: download the checkpoint revision manually and wrap it.
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM

            hf_name = {"pythia-160m": "EleutherAI/pythia-160m",
                       "pythia-70m": "EleutherAI/pythia-70m",
                       "pythia-410m": "EleutherAI/pythia-410m",
                       "pythia-1b": "EleutherAI/pythia-1b"}.get(name, name)
            # safetensors-only: each revision also carries a duplicate pytorch_model.bin
            # (~half the download size); AutoModelForCausalLM prefers safetensors.
            # transient mirror failures (SSL resets, connection refused) are retried
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    local = snapshot_download(hf_name, revision=f"step{checkpoint_value}",
                                              allow_patterns=["*.safetensors", "*.json", "*.txt"])
                    break
                except Exception as e:                          # noqa: PERF203
                    last_err = e
                    print(f"  snapshot_download attempt {attempt} failed: "
                          f"{type(e).__name__}: {str(e)[:120]}", flush=True)
                    time.sleep(10 * (attempt + 1))
            if local is None:
                raise last_err
            hf_model = AutoModelForCausalLM.from_pretrained(local)
            kwargs.pop("checkpoint_value")
            model = HookedTransformer.from_pretrained(name, hf_model=hf_model, **kwargs)
    model.eval()
    return model


@torch.no_grad()
def extract_residual(model: HookedTransformer, text: str,
                     target_positions: list[int] | None = None) -> torch.Tensor:
    """Return (n_layers, d_model) CPU tensor. target_positions=None takes the last
    token; otherwise the mean over those positions (protocol B: target word position)."""
    tokens = model.to_tokens(text)
    _, cache = model.run_with_cache(tokens)
    layers = []
    for l in range(model.cfg.n_layers):
        resid = cache[f"blocks.{l}.hook_resid_post"][0]          # (seq, d)
        layers.append(resid[-1] if target_positions is None
                      else resid[target_positions].mean(dim=0))
    return torch.stack(layers).cpu()                             # (n_layers, d)


def instantiate(template: str, word: str) -> str:
    """Fill the X slot. Sentence-initial X gets no leading space — initial "dog"
    and mid-sentence " dog" are different tokens."""
    surface = word if template.startswith("X") else " " + word
    return template.replace("X", surface)


@torch.no_grad()
def find_target_positions(model: HookedTransformer, template: str, word: str) -> list[int]:
    """Token positions of the target word's span in the instantiated template.
    Sentence-initial X gets no leading space — initial "dog" and mid-sentence
    " dog" are different tokens. Located via the tokenizer's character offset
    mapping, so a multi-token word (possible sentence-initially) returns its
    whole span, and template-self collisions (e.g. "They saw a X" with word
    "saw") are handled by construction. Single-token words return one position."""
    at_start = template.startswith("X")
    text = instantiate(template, word)
    # char span of the word itself, skipping the leading space of the surface form
    char_start = template.index("X") + (0 if at_start else 1)
    span = (char_start, char_start + len(word))
    ids_full = model.to_tokens(text)[0]
    offsets = model.tokenizer(text, return_offsets_mapping=True,
                              add_special_tokens=False)["offset_mapping"]
    n_special = len(ids_full) - len(offsets)      # BOS etc. prepended by to_tokens
    pos = [i + n_special for i, (s, e) in enumerate(offsets)
           if s < span[1] and e > span[0]]
    assert pos, f"no token found for '{word}' in '{text}'"
    return pos


def run_sanity_checks() -> None:
    """T1 sanity checks SC1-SC5; writes archives/pilot/results/t1_benchmark.json."""
    torch.manual_seed(42)
    model = load_model("gpt2-small")
    report: dict = {"model": "gpt2-small", "device": str(model.cfg.device),
                    "n_layers": model.cfg.n_layers, "d_model": model.cfg.d_model}

    # SC1: shape
    reps = extract_residual(model, " dog")
    assert reps.shape == (12, 768), f"SC1 failed: {reps.shape}"
    report["sc1_shape"] = list(reps.shape)

    # SC2: residual norm grows with depth (known GPT-2 phenomenon); record, don't hard-fail
    norms = reps.norm(dim=-1).tolist()
    report["sc2_layer_norms"] = [round(n, 2) for n in norms]
    report["sc2_monotonic_roughly"] = bool(norms[-1] > norms[0])

    # SC3: logit lens on final layer for " dog"
    logits = model.unembed(model.ln_final(reps[-1].to(model.cfg.device)))  # (d_vocab,)
    top5 = torch.topk(logits, 5).indices.tolist()
    report["sc3_logit_lens_top5"] = [model.to_string([t]) for t in top5]

    # SC4: exactly one target position for all 60 words x 12 templates
    from src.vocab import PILOT_CATEGORIES, is_single_token
    templates = [t["text"] for t in json.loads(
        (Path(__file__).resolve().parent.parent / "data" / "templates.json").read_text())["templates"]]
    words = [w for ws in PILOT_CATEGORIES.values() for w in ws]
    n_single = sum(is_single_token(model, w) for w in words)
    bad = []
    for w in words:
        if not is_single_token(model, w):
            continue
        for tpl in templates:
            pos = find_target_positions(model, tpl, w)
            if len(pos) != 1:
                bad.append((w, tpl, pos))
    report["sc4_single_token_words"] = f"{n_single}/{len(words)}"
    report["sc4_bad_position_cases"] = bad
    assert not bad, f"SC4 failed: {bad[:5]}"

    # SC5: single-forward memory/time benchmark (for module-2 cost estimate)
    if str(model.cfg.device) == "mps":
        torch.mps.empty_cache()
    t0 = time.perf_counter()
    extract_residual(model, "The word dog means")
    dt = time.perf_counter() - t0
    report["sc5_forward_seconds"] = round(dt, 4)
    if str(model.cfg.device) == "mps":
        report["sc5_mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 1)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "t1_benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("SC1-SC5 passed.")


if __name__ == "__main__":
    run_sanity_checks()
