"""Orchestration and provenance gates for the isolated v2 analysis."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.v2_common import (DATA, PAPER_FIGURE_MAP, RESULTS_V2, ROOT,
                           paper_figures_synchronized, paper_main_changed_from_v1,
                           save_json, sha256_file)

V1_RESULTS = ROOT / "results"


def tracked_inputs() -> list[Path]:
    files = []
    for name in ("reps", "reps_ablation", "reps_battery", "reps_m3", "reps_t1"):
        directory = DATA / name
        files.extend(p for p in directory.glob("*") if p.suffix in (".npz", ".npy"))
    files.extend(DATA.glob("*.json"))
    files.extend(V1_RESULTS.glob("**/*.json"))
    files.extend((ROOT / "paper" / "figures").glob("*"))
    files.append(ROOT / "paper" / "main.md")
    return sorted({p.resolve() for p in files if p.is_file()})


def snapshot() -> None:
    path = RESULTS_V2 / "input_hashes.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite baseline snapshot: {path}")
    files = tracked_inputs()
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    save_json(path, {"config": {"n_files": len(files), "scope": "v1 raw inputs and protected outputs"},
                     "sha256": hashes},
              vocab_paths=[DATA / "module1_vocab.json", DATA / "module2_vocab_pythia.json"])
    print(f"baseline hashes saved for {len(files)} files -> {path}", flush=True)


def prepare() -> None:
    source = DATA / "module2_battery_vocab.json"
    target = DATA / "module2_battery_vocab_v2.json"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite frozen v2 vocab: {target}")
    vocab = json.loads(source.read_text())
    vocab.pop("greedy_order", None)
    vocab["metadata"] = {
        **vocab.get("metadata", {}),
        "version": "v2",
        "center_scope": "split_A",
        "source_vocab": str(source.relative_to(ROOT)),
        "source_sha256": sha256_file(source),
        "greedy_order_rule": "to be selected on split-A profiles only at step 143000 final layer",
    }
    save_json(target, vocab, input_paths=[source], vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(f"v2 battery vocab prepared -> {target}", flush=True)


def promote_paper() -> None:
    source_dir = RESULTS_V2 / "figures"
    target_dir = ROOT / "paper" / "figures"
    sources = sorted(p for p in source_dir.glob("fig*.*") if p.suffix in (".png", ".pdf"))
    if len(sources) != 14:
        raise AssertionError(f"expected 14 figure files, found {len(sources)}")
    target_dir.mkdir(parents=True, exist_ok=True)
    for source in sources:
        shutil.copy2(source, target_dir / source.name)
    documents = [ROOT / "paper" / name for name in
                 ("main.md", "appendix.md", "outline.md", "glossary.md", "category_positioning.md")]
    documents.append(ROOT / "notes" / "draft_revision_plan_v2.md")
    payload = {
        "config": {
            "paper_main_modified": paper_main_changed_from_v1(),
            "paper_figures_modified": paper_figures_synchronized(),
            "display_number_map": PAPER_FIGURE_MAP,
        },
        "figures": [{"source": str(p.relative_to(ROOT)),
                     "target": str((target_dir / p.name).relative_to(ROOT)),
                     "sha256": sha256_file(p)} for p in sources],
        "documents": [{"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)}
                      for p in documents if p.exists()],
    }
    save_json(RESULTS_V2 / "paper_sync.json", payload,
              input_paths=[*sources, *documents])
    figure_manifest_path = RESULTS_V2 / "figure_manifest.json"
    if figure_manifest_path.exists():
        figure_manifest = json.loads(figure_manifest_path.read_text())
        figure_manifest["config"]["paper_figures_modified"] = paper_figures_synchronized()
        save_json(figure_manifest_path, figure_manifest, input_paths=sources)
    print(f"promoted {len(sources)} figure files and saved paper synchronization record", flush=True)


def verify_snapshot(allow_paper_promotion: bool = False) -> None:
    path = RESULTS_V2 / "input_hashes.json"
    baseline = json.loads(path.read_text())["sha256"]
    current_files = {str(p.relative_to(ROOT)) for p in tracked_inputs()}
    changed = {}
    paper_changes = {}
    for rel, old in baseline.items():
        new = sha256_file(ROOT / rel)
        if new == old:
            continue
        is_paper = rel == "paper/main.md" or rel.startswith("paper/figures/")
        if allow_paper_promotion and is_paper:
            paper_changes[rel] = {"before": old, "after": new}
        else:
            changed[rel] = {"before": old, "after": new}
    missing_from_current_scan = sorted(set(baseline) - current_files)
    save_json(RESULTS_V2 / "hash_verification.json", {
        "config": {"n_baseline_files": len(baseline),
                   "allow_paper_promotion": allow_paper_promotion},
        "passed": not changed,
        "protected_v1_unchanged": not changed,
        "changed": changed,
        "authorized_paper_changes": paper_changes,
        "baseline_files_not_in_current_scan": missing_from_current_scan,
    }, input_paths=[path])
    print(f"hash verification: {'PASS' if not changed else 'FAIL'}; "
          f"{len(changed)} protected changes; {len(paper_changes)} authorized paper changes", flush=True)
    if changed:
        raise AssertionError("protected v1 inputs or results changed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["snapshot", "prepare", "verify-hashes", "promote-paper"])
    ap.add_argument("--allow-paper-promotion", action="store_true")
    args = ap.parse_args()
    if args.mode == "snapshot":
        snapshot()
    elif args.mode == "prepare":
        prepare()
    elif args.mode == "promote-paper":
        promote_paper()
    else:
        verify_snapshot(args.allow_paper_promotion)


if __name__ == "__main__":
    main()
