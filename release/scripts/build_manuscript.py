from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "release"
SOURCE = RELEASE / "manuscript"
BUILD = RELEASE / "build"
STY_SOURCE = SOURCE / "scientific_report.sty"


def latex_escape(text: str) -> str:
    placeholders = {}
    for i, char in enumerate("%&#_{}"):
        token = f"ZXESC{i}XZ"
        placeholders[token] = {"%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}[char]
        text = text.replace(char, token)
    text = text.replace("\\", r"\textbackslash{}")
    replacements = {
        "²": r"\textsuperscript{2}",
        "³": r"\textsuperscript{3}",
        "ρ": r"$\rho$",
        "λ": r"$\lambda$",
        "γ": r"$\gamma$",
        "μ": r"$\mu$",
        "δ": r"$\delta$",
        "φ": r"$\phi$",
        "α": r"$\alpha$",
        "Δ": r"$\Delta$",
        "≤": r"$\leq$",
        "≥": r"$\geq$",
        "×": r"$\times$",
        "→": r"$\rightarrow$",
        "↔": r"$\leftrightarrow$",
        "−": "$-$",
        "∞": r"$\infty$",
        "—": "---",
        "–": "--",
        "“": "``",
        "”": "''",
        "’": "'",
        "‘": "`",
        "…": r"\ldots{}",
        "ć": r"\'c",
        "Ć": r"\'C",
        "č": r"\v{c}",
        "Č": r"\v{C}",
        "š": r"\v{s}",
        "Š": r"\v{S}",
        "ž": r"\v{z}",
        "Ž": r"\v{Z}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    for token, target in placeholders.items():
        text = text.replace(token, target)
    return text


def inline_latex(text: str) -> str:
    text = text.strip()
    segments = re.split(r"(\$[^$]+\$)", text)
    rendered = []
    for segment in segments:
        if not segment:
            continue
        if segment.startswith("$") and segment.endswith("$"):
            rendered.append(segment)
            continue
        codes = []

        def protect_code(match):
            codes.append(match.group(1))
            return f"ZXCODE{len(codes) - 1}XZ"

        segment = re.sub(r"`([^`]+)`", protect_code, segment)
        segment = latex_escape(segment)
        segment = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\\href{\2}{\1}", segment)
        segment = re.sub(r"(?<![\\A-Za-z0-9])(https?://[^\s]+)", lambda m: r"\url{" + m.group(1).rstrip(".,") + "}" + m.group(1)[len(m.group(1).rstrip(".,")):], segment)
        segment = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", segment)
        segment = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\textit{\1}", segment)
        for i, code in enumerate(codes):
            segment = segment.replace(f"ZXCODE{i}XZ", r"\nolinkurl{" + code + "}")
        rendered.append(segment)
    return "".join(rendered)


def split_blocks(text: str) -> list[str]:
    return re.split(r"\n\s*\n", text.strip())


def is_table(block: str) -> bool:
    lines = block.splitlines()
    return len(lines) >= 2 and lines[0].lstrip().startswith("|") and bool(re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[1]))


def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def table_latex(block: str) -> str:
    lines = block.splitlines()
    headers = table_cells(lines[0])
    rows = [table_cells(line) for line in lines[2:] if line.strip()]
    ncols = len(headers)
    landscape = ncols >= 8
    available = 630 if landscape else 450
    lengths = []
    for i in range(ncols):
        values = [headers[i]] + [row[i] if i < len(row) else "" for row in rows]
        lengths.append(min(60, max(8, max(len(re.sub(r"[*$\\]", "", value)) for value in values))))
    total = sum(lengths)
    widths = [max(30, available * length / total - 5) for length in lengths]
    font = "\\scriptsize" if ncols >= 5 else "\\small"
    spec = "@{}" + "".join(f">{{\\raggedright\\arraybackslash}}p{{{width:.1f}pt}}" for width in widths) + "@{}"
    output = []
    if landscape:
        output.append("\\begin{landscape}")
    output.extend([font, "\\setlength{\\tabcolsep}{2.5pt}", "\\renewcommand{\\arraystretch}{1.22}",
                   f"\\begin{{longtable}}{{{spec}}}", "\\toprule"])
    output.append(" & ".join("\\textbf{" + inline_latex(cell) + "}" for cell in headers) + r" \\")
    output.extend(["\\midrule", "\\endfirsthead", "\\toprule"])
    output.append(" & ".join("\\textbf{" + inline_latex(cell) + "}" for cell in headers) + r" \\")
    continued = "\\multicolumn{" + str(ncols) + "}{r}{Continued on next page} " + r"\\"
    output.extend(["\\midrule", "\\endhead", "\\midrule", continued, "\\endfoot", "\\bottomrule", "\\endlastfoot"])
    for index, row in enumerate(rows):
        padded = row + [""] * (ncols - len(row))
        if index % 2 == 1:
            output.append("\\rowcolor{tablealt}")
        output.append(" & ".join(inline_latex(cell) for cell in padded[:ncols]) + r" \\")
    output.append("\\end{longtable}")
    if landscape:
        output.append("\\end{landscape}")
    return "\n".join(output)


def list_latex(block: str, ordered: bool = False) -> str:
    env = "enumerate" if ordered else "itemize"
    output = [f"\\begin{{{env}}}[leftmargin=1.5em,itemsep=2pt]"]
    for line in block.splitlines():
        match = re.match(r"^\s*(?:[-*+]|\d+\.)\s+(.*)$", line)
        if match:
            output.append("\\item " + inline_latex(match.group(1)))
    output.append(f"\\end{{{env}}}")
    return "\n".join(output)


def markdown_to_latex(text: str, title: str, metadata: dict) -> str:
    blocks = split_blocks(text)
    output = []
    i = 0
    while i < len(blocks):
        block = blocks[i].strip()
        if not block:
            i += 1
            continue
        if block == "---":
            i += 1
            continue
        if block.startswith("```"):
            lines = block.splitlines()
            code = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
            output.extend(["\\begin{codeblock}", code, "\\end{codeblock}"])
            i += 1
            continue
        if block.startswith("$$"):
            math = block.strip("$").strip()
            output.append("\\[\n" + math + "\n\\]")
            i += 1
            continue
        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", block)
        if image:
            caption = ""
            numbered = True
            if i + 1 < len(blocks) and blocks[i + 1].strip().startswith(("**Figure", "**Graphical abstract")):
                caption = inline_latex(blocks[i + 1].strip())
                numbered = not caption.startswith("\\textbf{Graphical abstract")
                i += 1
            path = (SOURCE / image.group(2)).resolve()
            if path.suffix == ".png" and path.with_suffix(".pdf").exists():
                path = path.with_suffix(".pdf")
            output.extend(["\\begin{figure}[htbp]", "\\centering",
                           f"\\includegraphics[width=\\linewidth,height=0.72\\textheight,keepaspectratio]{{{path.as_posix()}}}"])
            if caption:
                output.append("\\caption*{" + caption + "}")
            output.append("\\end{figure}")
            i += 1
            continue
        heading = re.match(r"^(#{2,5})\s+(.*)$", block)
        if heading:
            level = len(heading.group(1)) - 2
            command = ["chapter", "section", "subsection", "subsubsection"][level]
            heading_text = inline_latex(heading.group(2))
            output.append(f"\\{command}*{{{heading_text}}}")
            if level == 0:
                output.append(f"\\markboth{{{heading_text}}}{{{heading_text}}}")
            toc_level = "chapter" if level == 0 else "section" if level == 1 else "subsection"
            if level <= 2:
                output.append(f"\\addcontentsline{{toc}}{{{toc_level}}}{{{heading_text}}}")
            i += 1
            continue
        if is_table(block):
            output.append(table_latex(block))
            i += 1
            continue
        if all(re.match(r"^\s*[-*+]\s+", line) for line in block.splitlines()):
            output.append(list_latex(block))
            i += 1
            continue
        if all(re.match(r"^\s*\d+\.\s+", line) for line in block.splitlines()):
            output.append(list_latex(block, ordered=True))
            i += 1
            continue
        paragraph = " ".join(line.strip() for line in block.splitlines())
        if paragraph.startswith(">"):
            paragraph = paragraph.lstrip("> ")
            output.append("\\begin{quote}" + inline_latex(paragraph) + "\\end{quote}")
        else:
            output.append(inline_latex(paragraph) + "\n")
        i += 1

    full_title = title.split(":", 1)
    main_title = full_title[0]
    subtitle = full_title[1].strip() if len(full_title) > 1 else "Public research report"
    preamble = r"""
\documentclass[10pt,letterpaper]{report}
\usepackage{scientific_report}
\usepackage{pdflscape}
\usepackage{listings}
\lstnewenvironment{codeblock}{\lstset{basicstyle=\small\ttfamily,breaklines=true,breakatwhitespace=false,columns=fullflexible,keepspaces=true,xleftmargin=1em}}{}
\setlength{\emergencystretch}{3em}
\setlength{\headheight}{20pt}
\setcounter{tocdepth}{2}
\fancyhead[R]{\small\textit{Concepts as Relational Profiles}}
\hypersetup{hypertexnames=false,pdftitle={TITLE},pdfauthor={AUTHOR},pdfsubject={Exploratory research report on relational representations in language models},pdfkeywords={language models, interpretability, relational profiles, directional decodability, Yoneda, Pythia}}
\begin{document}
\makereporttitle{MAINTITLE}{SUBTITLE}{AUTHOR}{AFFILIATION \\ \href{mailto:EMAIL}{\nolinkurl{EMAIL}} \\ Public research report --- not peer reviewed}{DATE}
\pagenumbering{roman}
\tableofcontents
\clearpage
\pagenumbering{arabic}
"""
    preamble = preamble.replace("MAINTITLE", latex_escape(main_title)).replace("SUBTITLE", latex_escape(subtitle))
    preamble = preamble.replace("AFFILIATION", latex_escape(metadata["author_affiliation"])).replace("EMAIL", latex_escape(metadata["email"])).replace("DATE", latex_escape(metadata["publication_date"]))
    preamble = preamble.replace("TITLE", latex_escape(title)).replace("AUTHOR", latex_escape(metadata["author_name"]))
    return preamble + "\n" + "\n\n".join(output) + "\n\\end{document}\n"


def assemble(metadata: dict) -> tuple[str, str, str]:
    main = (SOURCE / "main.md").read_text()
    secondary = (SOURCE / "secondary_studies.md").read_text()
    for key, value in metadata.items():
        main = main.replace("{{" + key.upper() + "}}", str(value))
    title = main.splitlines()[0].removeprefix("# ").strip()
    header, body = main.split("\n---\n", 1)
    header = "\n".join(header.splitlines()[1:]).strip()
    full = body.strip() + "\n\n" + secondary.strip() + "\n"
    return title, header, full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-final", action="store_true")
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args()
    metadata = json.loads((RELEASE / "metadata.json").read_text())
    unresolved = [key for key in ("author_name", "repository_url", "zenodo_doi") if "REQUIRED" in metadata[key]]
    if args.require_final and unresolved:
        raise SystemExit("Unresolved release metadata: " + ", ".join(unresolved))
    if not STY_SOURCE.exists():
        raise SystemExit(f"Missing report style: {STY_SOURCE}")
    BUILD.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STY_SOURCE, BUILD / "scientific_report.sty")
    title, header, markdown = assemble(metadata)
    markdown_path = SOURCE / "concepts-as-relational-profiles.md"
    markdown_path.write_text("# " + title + "\n\n" + header + "\n\n" + markdown)
    latex = markdown_to_latex(markdown, title, metadata)
    tex_path = BUILD / "concepts-as-relational-profiles.tex"
    tex_path.write_text(latex)
    if args.tex_only:
        print(markdown_path)
        print(tex_path)
        return
    command = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name]
    for _ in range(3):
        result = subprocess.run(command, cwd=BUILD, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            print(result.stdout[-12000:])
            raise SystemExit(result.returncode)
    pdf_path = BUILD / "concepts-as-relational-profiles.pdf"
    destination = SOURCE / "concepts-as-relational-profiles.pdf"
    shutil.copyfile(pdf_path, destination)
    print(f"Built {destination}")
    if unresolved:
        print("PRE-RELEASE: edit release/metadata.json and rerun with --require-final after reserving the DOI.")


if __name__ == "__main__":
    main()
