# Public manuscript sources

_The canonical public report is `concepts-as-relational-profiles.pdf`; the editable entry point is `main.md`._

---

`main.md` contains the focused main text and references. `secondary_studies.md` contains Appendix A. The complete frozen numerical tables remain in `paper/appendix.md` as a separate companion document; they are preserved in the repository and release ZIP rather than included in the public PDF. `concepts-as-relational-profiles.md` is the assembled Markdown output for the main report and Appendix A.

Build from the repository root:

```bash
env/bin/python release/scripts/build_figures.py
env/bin/python release/scripts/build_manuscript.py
```

The `--require-final` gate rejects unresolved author, repository, or DOI metadata. After editing `release/metadata.json`, run:

```bash
env/bin/python release/scripts/build_manuscript.py --require-final
```

The professional layout uses `scientific_report.sty` from the locally installed scientific-writing skill and XeLaTeX. The build directory contains intermediate LaTeX files and can be regenerated or deleted. The PDF is the only upload-ready manuscript artifact after final metadata is supplied.
