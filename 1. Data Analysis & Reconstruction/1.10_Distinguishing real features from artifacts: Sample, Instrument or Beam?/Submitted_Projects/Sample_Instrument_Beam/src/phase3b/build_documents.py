"""Build the research paper and the two-page paper (PDF + DOCX) and run the document checks.

Usage::

    python -m src.phase3b.build_documents

Requires ``requirements-docs.txt`` (pypandoc_binary, pypdf, python-docx) plus Chromium (PDF rendering) and
LibreOffice (independent page count of the DOCX). Outputs in ``docs/``:

* ``FINAL_RESEARCH_PAPER.pdf`` / ``.docx`` from ``FINAL_RESEARCH_PAPER.md``
* ``TWO_PAGE_RESEARCH_SUMMARY.docx`` (editable two-column Word source) and ``.pdf`` (LibreOffice export of that
  DOCX), both from ``src/phase3b/build_two_page_paper.py``

Checks (the build fails if any fails):

* the two-page paper (DOCX rendered by LibreOffice, which is also the committed PDF) has exactly 2 pages;
* every numbered citation ``[n]`` in the paper and the two-page paper exists in its reference list, and every listed
  reference is cited;
* no reference list contains a year before 2022, and every DOI listed is in the verified bibliography
  (``docs/references/verified_references.json``, 2022-2026 window).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from pypdf import PdfReader

from src.phase3b.config import ROOT

DOCS = ROOT / "docs"
BUILD = DOCS / "build"
CHROMIUM = shutil.which("chromium") or "/snap/bin/chromium"
SOFFICE = shutil.which("libreoffice") or shutil.which("soffice") or "/snap/bin/libreoffice"

PAPER_CSS = """
@page { size: A4; margin: 17mm 17mm 17mm 17mm; }
body { font-family: 'DejaVu Serif', Georgia, serif; font-size: 10pt; line-height: 1.38; color: #191919; max-width: none; margin: 0; padding: 0; }
header#title-block-header { text-align: center; margin-bottom: 10pt; }
h1.title { font-size: 16pt; line-height: 1.25; margin: 0 0 4pt 0; }
p.subtitle { font-size: 11pt; margin: 0 0 4pt 0; color: #444; }
p.author, p.date { font-size: 9.5pt; margin: 1pt 0; color: #444; }
h1 { font-size: 12.5pt; margin: 14pt 0 5pt 0; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h2 { font-size: 11pt; margin: 10pt 0 4pt 0; }
p { margin: 4pt 0; text-align: justify; }
table { border-collapse: collapse; margin: 6pt auto; font-size: 8.6pt; page-break-inside: avoid; }
th, td { border-bottom: 0.6px solid #bbb; padding: 2.2pt 5pt; vertical-align: top; }
th { border-bottom: 1.2px solid #555; text-align: left; }
figure { margin: 8pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.6pt; color: #444; margin-top: 2pt; text-align: left; }
code { font-size: 8.6pt; }
ol li, ul li { margin: 1.5pt 0; }
"""

# --------------------------------------------------------------------------- builders
def _html(md: Path, css: str, out: Path) -> None:
    css_file = BUILD / (out.stem + ".css")
    css_file.write_text(css, encoding="utf-8")
    pypandoc.convert_file(str(md), "html5", outputfile=str(out),
                          extra_args=["--standalone", "--embed-resources", f"--css={css_file}",
                                      f"--resource-path={md.parent}", "--metadata=lang:en"])


def _pdf(html: Path, pdf: Path) -> None:
    subprocess.run([CHROMIUM, "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    "--print-to-pdf-no-header", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, capture_output=True, timeout=180)


def _reference_docx(path: Path, body_pt: float, margin_cm: float, heading_pt: tuple[float, float]) -> None:
    default = pypandoc.convert_text("", "docx", format="md", outputfile=str(path))  # noqa: F841
    doc = Document(str(path))
    for section in doc.sections:
        section.page_height, section.page_width = Cm(29.7), Cm(21.0)
        section.top_margin = section.bottom_margin = Cm(margin_cm)
        section.left_margin = section.right_margin = Cm(margin_cm)
    styles = {s.name: s for s in doc.styles}
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Table", "Image Caption", "Caption",
                 "Abstract", "Bibliography"):
        if name in styles:
            st = styles[name]
            st.font.size = Pt(body_pt)
            st.font.name = "DejaVu Sans" if body_pt < 9.5 else "DejaVu Serif"
            pf = st.paragraph_format
            pf.space_before, pf.space_after = Pt(0), Pt(2 if body_pt < 9.5 else 4)
            pf.line_spacing = 1.08 if body_pt < 9.5 else 1.15
    for name, size in (("Title", heading_pt[0] + 3), ("Subtitle", heading_pt[1]), ("Heading 1", heading_pt[0]),
                       ("Heading 2", heading_pt[1]), ("Author", body_pt), ("Date", body_pt)):
        if name in styles:
            st = styles[name]
            st.font.size = Pt(size)
            st.font.color.rgb = RGBColor(0x19, 0x19, 0x19) if name != "Heading 1" else RGBColor(0x1A, 0x4F, 0x8F)
            st.paragraph_format.space_before = Pt(4 if body_pt < 9.5 else 10)
            st.paragraph_format.space_after = Pt(1 if body_pt < 9.5 else 3)
    if "Verbatim Char" in styles:  # inline code: same size as body text, monospace
        styles["Verbatim Char"].font.size = Pt(body_pt - 0.4)
        styles["Verbatim Char"].font.name = "DejaVu Sans Mono"
    doc.save(str(path))


def _docx(md: Path, out: Path, reference: Path) -> None:
    pypandoc.convert_file(str(md), "docx", outputfile=str(out),
                          extra_args=[f"--reference-doc={reference}", f"--resource-path={md.parent}"])
    _shrink_docx_tables(out, 8.5)


def _shrink_docx_tables(path: Path, pt: float) -> None:
    doc = Document(str(path))
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.space_after = Pt(0)
                    for run in para.runs:
                        run.font.size = Pt(pt)
    doc.save(str(path))


def _pages(pdf: Path) -> int:
    return len(PdfReader(str(pdf)).pages)


def _docx_pages(docx: Path) -> int:
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(docx)], check=True,
                       capture_output=True, timeout=240)
        pdf = Path(tmp) / (docx.stem + ".pdf")
        shutil.copy(pdf, BUILD / (docx.stem + "_docx_render.pdf"))
        return _pages(pdf)


# --------------------------------------------------------------------------- checks
def check_citations(md: Path, verified_dois: set[str]) -> list[str]:
    text = md.read_text(encoding="utf-8")
    body, _, refs = text.partition("\n# References")
    if not refs:
        body, _, refs = text.partition("\n# Selected references")
    problems = []
    listed = {int(m.group(1)) for m in re.finditer(r"^\s*(\d+)\.\s", refs, flags=re.M)}
    cited = set()
    for group in re.findall(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", body):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[–-]", part):
                a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
                cited.update(range(a, b + 1))
            else:
                cited.add(int(part))
    if cited - listed:
        problems.append(f"{md.name}: cited but not listed {sorted(cited - listed)}")
    if listed - cited:
        problems.append(f"{md.name}: listed but never cited {sorted(listed - cited)}")
    for year in re.findall(r"\b(1[89]\d\d|20[01]\d|202[01])\b", refs):
        problems.append(f"{md.name}: reference list contains pre-2022 year {year}")
    for doi in re.findall(r"https://doi\.org/(\S+)", refs):
        if doi.rstrip(".").lower() not in verified_dois:
            problems.append(f"{md.name}: DOI {doi} is not in the verified 2022-2026 bibliography")
    return problems


def main() -> None:
    from src.phase3b import build_two_page_paper as two_page

    BUILD.mkdir(exist_ok=True)
    verified = json.loads((DOCS / "references" / "verified_references.json").read_text(encoding="utf-8"))
    assert all(r["verified"] and r["in_2022_2026_window"] for r in verified), "unverified reference present"
    dois = {r["doi"].lower() for r in verified if r.get("doi")}

    problems = check_citations(DOCS / "FINAL_RESEARCH_PAPER.md", dois)
    if problems:
        raise SystemExit("citation check failed:\n  " + "\n  ".join(problems))

    paper_ref = BUILD / "reference_paper.docx"
    _reference_docx(paper_ref, 10.0, 1.8, (12.5, 11.0))
    md = DOCS / "FINAL_RESEARCH_PAPER.md"
    html = BUILD / "FINAL_RESEARCH_PAPER.html"
    _html(md, PAPER_CSS, html)
    _pdf(html, DOCS / "FINAL_RESEARCH_PAPER.pdf")
    _docx(md, DOCS / "FINAL_RESEARCH_PAPER.docx", paper_ref)
    results = {"FINAL_RESEARCH_PAPER": {"pdf_pages": _pages(DOCS / "FINAL_RESEARCH_PAPER.pdf"),
                                        "docx_pages_libreoffice": _docx_pages(DOCS / "FINAL_RESEARCH_PAPER.docx")}}
    print("FINAL_RESEARCH_PAPER", results["FINAL_RESEARCH_PAPER"])

    two_page.build()
    pages = two_page.export_pdf()
    results["TWO_PAGE_RESEARCH_SUMMARY"] = {"docx_rendered_and_exported_pdf_pages": pages}
    print("TWO_PAGE_RESEARCH_SUMMARY", results["TWO_PAGE_RESEARCH_SUMMARY"])
    if pages != 2:
        raise SystemExit(f"two-page paper is not exactly two pages: {pages}")
    problems = two_page.audit(dois)
    if problems:
        raise SystemExit("two-page paper citation audit failed:\n  " + "\n  ".join(problems))
    (BUILD / "document_checks.json").write_text(json.dumps({"pages": results, "citation_problems": problems,
                                                           "verified_references": len(verified)}, indent=2))
    print("document checks passed")


if __name__ == "__main__":
    main()
