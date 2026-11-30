#!/usr/bin/env python3
"""
Convert docs/icml27_full_manuscript_draft.md into a clean, publication-grade
Chinese LaTeX manuscript (paper/main_zh.tex) compatible with BOTH:
  - Overleaf (Compiler: XeLaTeX)
  - TeX Live / GitHub Actions (xelatex + ctex fontset=fandol)
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "docs" / "icml27_full_manuscript_draft.md"
OUT_TEX = ROOT / "paper" / "main_zh.tex"
FIG_DIR = ROOT / "paper" / "figures"

PREAMBLE = r"""\documentclass[10.5pt, a4paper]{article}
\usepackage[UTF8]{ctex}
\usepackage[top=2.2cm, bottom=2.2cm, left=2.0cm, right=2.0cm]{geometry}
\usepackage{amsmath, amssymb, amsthm}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{float}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{hyperref}

\hypersetup{
    colorlinks=true,
    linkcolor=blue!55!black,
    urlcolor=blue!55!black,
    citecolor=blue!55!black,
    pdfauthor={ICML 2027 Draft},
    pdftitle={Boundary-Anchored Frozen-Core Adaptation (Chinese Manuscript)}
}

\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}
\setlist[itemize]{leftmargin=1.6em, itemsep=0.25em, topsep=0.3em}
\setlist[enumerate]{leftmargin=1.8em, itemsep=0.25em, topsep=0.3em}

\titleformat{\section}{\Large\bfseries\color{blue!35!black}}{}{0em}{}[\vspace{-0.4em}\rule{\textwidth}{0.5pt}]
\titleformat{\subsection}{\large\bfseries\color{black}}{}{0em}{}
\titleformat{\subsubsection}{\normalsize\bfseries\color{black}}{}{0em}{}

\definecolor{boxbg}{HTML}{F4F7FB}
\definecolor{boxbar}{HTML}{2B5B84}

\newenvironment{calloutbox}{%
  \par\vspace{0.5em}\noindent
  \setlength{\fboxsep}{8pt}%
  \begin{minipage}{\dimexpr\textwidth-2\fboxsep\relax}%
  \small
}{%
  \end{minipage}\par\vspace{0.5em}%
}

\begin{document}
"""


def escape_tex_text(s: str) -> str:
    """Escape LaTeX special characters in plain prose (outside math/code)."""
    # Replace backslashes first only if literal
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(ch, rep)
    # Safe Unicode math / symbol mappings for Fandol font compatibility
    for ch, rep in [
        ("×", r"$\times$"),
        ("±", r"$\pm$"),
        ("→", r"$\rightarrow$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("≠", r"$\ne$"),
        ("≈", r"$\approx$"),
        ("Δ", r"$\Delta$"),
        ("λ", r"$\lambda$"),
        ("ρ", r"$\rho$"),
        ("τ", r"$\tau$"),
        ("ε", r"$\epsilon$"),
        ("θ", r"$\theta$"),
        ("①", "(1)"),
        ("②", "(2)"),
        ("③", "(3)"),
        ("④", "(4)"),
        ("⑤", "(5)"),
        ("–", "--"),
        ("·", r"$\cdot$"),
    ]:
        s = s.replace(ch, rep)
    return s


def escape_code(s: str) -> str:
    """Escape inline code inside \\texttt{...}."""
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(ch, rep)
    for ch, rep in [
        ("×", r"$\times$"),
        ("±", r"$\pm$"),
        ("→", r"$\rightarrow$"),
        ("Δ", r"$\Delta$"),
        ("λ", r"$\lambda$"),
        ("ρ", r"$\rho$"),
        ("–", "--"),
        ("·", r"$\cdot$"),
    ]:
        s = s.replace(ch, rep)
    return s


def convert_inline(text: str) -> str:
    """Convert markdown inline syntax (code, math, links, bold, italic) to LaTeX."""
    tokens = []

    def stash(kind: str, val: str) -> str:
        idx = len(tokens)
        tokens.append((kind, val))
        return f"@@TOK{idx}@@"

    # 1. Stash inline code `...`
    text = re.sub(r"`([^`]+)`", lambda m: stash("code", m.group(1)), text)

    # 2. Stash inline math $...$ (single-line, not empty)
    text = re.sub(r"\$(?!\s)([^\$\n]+?)(?<!\s)\$", lambda m: stash("math", m.group(1)), text)

    # 3. Stash markdown links [label](url)
    def _link(m):
        label, url = m.group(1), m.group(2)
        if url.startswith("http://") or url.startswith("https://"):
            return stash("url", (label, url))
        return stash("code", label)

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, text)

    # 4. Handle escaped asterisk \*
    text = text.replace(r"\*", "@@STAR@@")

    # 5. Stash bold+italic, bold, italic
    text = re.sub(r"\*\*\*([^\*]+)\*\*\*", lambda m: stash("bi", m.group(1)), text)
    text = re.sub(r"\*\*([^\*]+)\*\*", lambda m: stash("b", m.group(1)), text)
    text = re.sub(r"(?<!\*)\*([^\*\n]+)\*(?!\*)", lambda m: stash("i", m.group(1)), text)

    # 6. Escape remaining plain text
    text = escape_tex_text(text)
    text = text.replace("@@STAR@@", "*")

    # 7. Restore stashed tokens (in reverse order so nested tokens inside bold/italic resolve!)
    for idx in range(len(tokens) - 1, -1, -1):
        kind, val = tokens[idx]
        if kind == "code":
            rep = r"\texttt{" + escape_code(val) + "}"
        elif kind == "math":
            rep = "$" + val.replace("–", "--").replace("—", "---") + "$"
        elif kind == "url":
            lbl, url = val
            rep = r"\href{" + url.replace("#", r"\#").replace("%", r"\%") + "}{" + escape_tex_text(lbl) + "}"
        elif kind == "b":
            rep = r"\textbf{" + convert_inline_inner(val, tokens) + "}"
        elif kind == "i":
            rep = r"\textit{" + convert_inline_inner(val, tokens) + "}"
        elif kind == "bi":
            rep = r"\textbf{\textit{" + convert_inline_inner(val, tokens) + "}}"
        else:
            rep = str(val)
        text = text.replace(f"@@TOK{idx}@@", rep)

    return text


def convert_inline_inner(s: str, tokens) -> str:
    """Escape text inside bold/italic while preserving already-stashed tokens."""
    parts = re.split(r"(@@TOK\d+@@|@@STAR@@)", s)
    out = []
    for p in parts:
        if re.fullmatch(r"@@TOK\d+@@", p):
            out.append(p)
        elif p == "@@STAR@@":
            out.append("*")
        else:
            out.append(escape_tex_text(p))
    return "".join(out)


def parse_table(lines, caption=None):
    rows = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        cells = [c.strip() for c in s.split("|")]
        rows.append(cells)

    if len(rows) < 2:
        return ""

    header = rows[0]
    align_row = rows[1]
    ncols = len(header)
    col_spec = []
    for i in range(ncols):
        a = align_row[i].strip() if i < len(align_row) else ""
        if a.startswith(":") and a.endswith(":"):
            col_spec.append("c")
        elif a.endswith(":"):
            col_spec.append("r")
        else:
            col_spec.append("l")
    spec_str = "".join(col_spec)

    body_lines = []
    for r in rows[2:]:
        # Pad or trim to ncols
        padded = (r + [""] * ncols)[:ncols]
        tex_cells = [convert_inline(c) for c in padded]
        body_lines.append(" & ".join(tex_cells) + r" \\")

    head_line = " & ".join(r"\textbf{" + convert_inline(h) + "}" for h in header) + r" \\"

    out = [r"\begin{table}[htbp]", r"\centering"]
    if caption:
        out.append(r"\caption{" + convert_inline(caption) + "}")
    use_resize = ncols >= 6
    if use_resize:
        out.append(r"\resizebox{\textwidth}{!}{%")
    else:
        out.append(r"\small")
    out.append(r"\begin{tabular}{" + spec_str + "}")
    out.append(r"\toprule")
    out.append(head_line)
    out.append(r"\midrule")
    out.extend(body_lines)
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    if use_resize:
        out.append("}")
    out.append(r"\end{table}")
    out.append("")
    return "\n".join(out)


def build():
    raw_lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    out = [PREAMBLE]

    title = ""
    meta_lines = []
    i = 0
    n = len(raw_lines)

    # Extract title and top metadata blockquote
    while i < n and not raw_lines[i].strip():
        i += 1
    if i < n and raw_lines[i].startswith("# "):
        title = raw_lines[i][2:].strip()
        i += 1
    while i < n and (not raw_lines[i].strip() or raw_lines[i].startswith("> ")):
        if raw_lines[i].startswith("> "):
            meta_lines.append(raw_lines[i][2:].strip())
        i += 1

    out.append(r"\begin{center}")
    out.append(r"{\LARGE\bfseries " + convert_inline(title) + r"}\\[0.6em]")
    if meta_lines:
        for ml in meta_lines[:2]:
            out.append(r"{\small\color{black!70} " + convert_inline(ml) + r"}\\")
    out.append(r"\end{center}")
    out.append(r"\vspace{0.4em}")

    pending_caption = None

    while i < n:
        ln = raw_lines[i]
        s = ln.strip()

        if not s or s == "---":
            i += 1
            continue

        # Display math block $$ ... $$
        if s == "$$":
            i += 1
            math_buf = []
            while i < n and raw_lines[i].strip() != "$$":
                math_buf.append(raw_lines[i])
                i += 1
            i += 1  # skip closing $$
            out.append(r"\[")
            out.extend(math_buf)
            out.append(r"\]")
            continue

        # Single-line display math
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            out.append(r"\[" + s[2:-2] + r"\]")
            i += 1
            continue

        # Headings
        if s.startswith("## "):
            h = s[3:].strip()
            tex_h = convert_inline(h)
            if "摘要" in h:
                # Collect abstract paragraphs until next --- or ##
                i += 1
                abs_lines = []
                while i < n and not raw_lines[i].strip().startswith("## ") and raw_lines[i].strip() != "---":
                    if raw_lines[i].strip():
                        abs_lines.append(convert_inline(raw_lines[i].strip()))
                    i += 1
                out.append(r"\begin{abstract}")
                out.append("\n\n".join(abs_lines))
                out.append(r"\end{abstract}")
                continue
            out.append(r"\section*{" + tex_h + "}")
            out.append(r"\addcontentsline{toc}{section}{" + tex_h + "}")
            i += 1
            continue

        if s.startswith("### "):
            h = s[4:].strip()
            tex_h = convert_inline(h)
            out.append(r"\subsection*{" + tex_h + "}")
            out.append(r"\addcontentsline{toc}{subsection}{" + tex_h + "}")
            i += 1
            continue

        if s.startswith("#### "):
            h = s[5:].strip()
            out.append(r"\subsubsection*{" + convert_inline(h) + "}")
            i += 1
            continue

        # Image line ![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            alt, img_path = m_img.group(1), m_img.group(2)
            stem = Path(img_path).stem
            pdf_rel = f"figures/{stem}.pdf"
            if (FIG_DIR / f"{stem}.pdf").exists():
                use_path = pdf_rel
            else:
                use_path = img_path
            out.append(r"\begin{figure}[htbp]")
            out.append(r"\centering")
            out.append(r"\includegraphics[width=0.98\textwidth]{" + use_path + "}")
            out.append(r"\caption{" + convert_inline(alt) + "}")
            out.append(r"\end{figure}")
            i += 1
            continue

        # Standalone bold table caption immediately before a markdown table
        if s.startswith("**表") and s.endswith("**") and i + 1 < n:
            j = i + 1
            while j < n and not raw_lines[j].strip():
                j += 1
            if j < n and raw_lines[j].strip().startswith("|"):
                pending_caption = s[2:-2].strip()
                i += 1
                continue

        # Markdown table block
        if s.startswith("|"):
            tlines = []
            while i < n and raw_lines[i].strip().startswith("|"):
                tlines.append(raw_lines[i])
                i += 1
            out.append(parse_table(tlines, caption=pending_caption))
            pending_caption = None
            continue

        # Blockquote > ... (supports display math $$ ... $$ inside blockquotes!)
        if s.startswith(">"):
            qlines = []
            while i < n and raw_lines[i].strip().startswith(">"):
                qtxt = raw_lines[i].strip()[1:].strip()
                if qtxt == "$$":
                    i += 1
                    mbuf = []
                    while i < n and raw_lines[i].strip().startswith(">"):
                        inner = raw_lines[i].strip()[1:].strip()
                        i += 1
                        if inner == "$$":
                            break
                        mbuf.append(inner)
                    qlines.append("\\[\n" + "\n".join(mbuf) + "\n\\]")
                    continue
                if qtxt:
                    qlines.append(convert_inline(qtxt))
                i += 1
            out.append(r"\noindent\fcolorbox{boxbar}{boxbg}{\begin{minipage}{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}\small")
            out.append("\n\n".join(qlines))
            out.append(r"\end{minipage}}\par\vspace{0.5em}")
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", s):
            items = []
            while i < n and re.match(r"^[-*]\s+", raw_lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", raw_lines[i].strip()))
                i += 1
            out.append(r"\begin{itemize}")
            for it in items:
                out.append(r"\item " + convert_inline(it))
            out.append(r"\end{itemize}")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < n:
                cur = raw_lines[i].strip()
                if re.match(r"^\d+\.\s+", cur):
                    items.append(re.sub(r"^\d+\.\s+", "", cur))
                    i += 1
                elif cur.startswith("$$"):
                    # Break list cleanly before display math
                    break
                elif cur and (raw_lines[i].startswith("   ") or raw_lines[i].startswith("\t")) and not cur.startswith("|"):
                    items[-1] += " " + cur
                    i += 1
                else:
                    break
            out.append(r"\begin{enumerate}")
            for it in items:
                out.append(r"\item " + convert_inline(it))
            out.append(r"\end{enumerate}")
            continue

        # Normal paragraph
        plines = []
        while i < n:
            cur = raw_lines[i].strip()
            if (
                not cur
                or cur == "---"
                or cur.startswith("#")
                or cur.startswith("|")
                or cur.startswith(">")
                or cur.startswith("$$")
                or cur.startswith("![")
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
            ):
                break
            plines.append(cur)
            i += 1
        out.append(convert_inline(" ".join(plines)) + "\n")

    out.append(r"\end{document}")
    OUT_TEX.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({OUT_TEX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()
