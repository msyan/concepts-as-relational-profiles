# Concepts as Relational Profiles

_Exploratory language-model interpretability research with a Yoneda-inspired relational-profile protocol. Public research report; not peer reviewed._

---

This release presents a finite relational-profile measurement, a split-A-only centering lesson, and a descriptive training trajectory across Pythia-70M/160M/410M. The headline metric is held-out directional relational decodability: cosine direction after centering, not full vector reconstruction or complete concept recovery. Each model scale contributes one training run, so the developmental pattern is a hypothesis for independent replication rather than a general law.

## Start here

| Material | Path |
|---|---|
| Canonical public PDF | `release/manuscript/concepts-as-relational-profiles.pdf` |
| Assembled public Markdown | `release/manuscript/concepts-as-relational-profiles.md` |
| Editable main text and secondary studies | `release/manuscript/main.md`, `release/manuscript/secondary_studies.md` |
| Internal critical review, not external peer review | `review/internal_critical_review.md` |
| Frozen research draft and numerical source | `paper/main.md`, `paper/appendix.md` |
| Reproduction guide | `notes/reproducibility.md` |
| Citation verification and venue research | `sources/` |

The canonical public report focuses on directional decodability, the centering/control methodology, and exploratory dynamics. Four secondary suites are reported in Appendix A; the complete numerical tables are preserved separately in `paper/appendix.md`. The frozen `paper/` draft is retained for pipeline compatibility; it is not the canonical public narrative.

## Analysis map

| Analysis | Frozen evidence | Main code |
|---|---|---|
| Static decodability | `results_v2/01_static_determinacy/module1_metrics.json` | `src/m1_recon.py` |
| Training dynamics | `results_v2/02_training_dynamics/` | `src/v2_dynamics.py`, `src/m2_stats.py`, `src/m2_late_followup.py` |
| Robustness and local mechanism | `results_v2/03_robustness_and_mechanism/` | `src/v2_ablation.py`, `src/v2_aux.py`, `src/m2b_battery.py` |
| Cross-layer transfer | `results_v2/04_crosslayer/` | `src/v2_crosslayer.py` |
| Compositionality | `results_v2/05_compositionality/module2_compositionality.json` | `src/t1_compositionality.py`, `src/v2_aux.py` |
| Contextual drift | `results_v2/06_context_drift/` | `src/v2_bridge.py`, `src/m3_drift_norms.py` |

`results/` preserves the frozen v1 evidence used by integrity checks. `results_v2/` contains the current split-A-only results. The historical `archives/` tree, local notebooks, scratch files, model weights, external embeddings, and regenerable activation caches are intentionally absent from this public export.

## Lightweight rebuild without model weights

Create an isolated environment and install the pinned dependencies:

```bash
python3.12 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

Rebuild the frozen-pipeline figures and numerical appendix:

```bash
python -m src.v2_figures
python -m src.v2_appendix
python -m src.v2_pipeline promote-paper
python -m src.v2_paper_audit
python -m src.v2_report
```

Run these commands from a Git clone of the public repository so the provenance helper can read the current commit. If you use the ZIP independently, initialize a Git repository and commit the unpacked snapshot first. No activation caches are needed for this sequence.

`src.v2_pipeline verify-hashes` reads the baseline activation-cache list, and `src.v2_manifest` additionally checks for W_U cache files. Both are therefore cache-dependent rather than part of the no-weights path. Their passed records from the complete research workspace are preserved under `results_v2/`; the export refreshes provenance hashes after replacing machine-specific absolute paths with relative paths.

Rebuild the public-release figures and manuscript sources:

```bash
python release/scripts/build_figures.py
python release/scripts/build_manuscript.py
```

The PDF builder requires XeLaTeX and the LaTeX packages used by `release/manuscript/scientific_report.sty`; these are system dependencies, not Python packages.

The manuscript builder's `--require-final` gate rejects unresolved author, repository, or DOI values. After supplying the release metadata, run:

```bash
python release/scripts/build_manuscript.py --require-final
```

## Tests and full extraction

Run the project tests with:

```bash
python -m src.tests
```

The test suite includes real GPT-2/Pythia model loading and cached-replay checks, so a fresh machine needs both model access and the regenerable caches described in `notes/reproducibility.md`; it is not part of the no-weights path. Full activation extraction requires the corresponding model downloads. CPU/float32 is the recorded protocol. No API keys are needed to rebuild the public figures from frozen metrics.

## Licensing and provenance

Original code is offered under the MIT License in `LICENSE`. Original manuscript text, articles, and figures are offered under CC BY 4.0 as described in `LICENSE-CONTENT.md`, where third-party rights permit. Third-party datasets, notices, and license texts are identified in `THIRD_PARTY_NOTICES.md` and `licenses/`. No model weights or GloVe embeddings are redistributed.

`CITATION.cff` contains pre-release placeholders. Replace the author, repository, version, date, and DOI before creating the public release. A Zenodo DOI is an archival identifier, not a peer-review endorsement.
