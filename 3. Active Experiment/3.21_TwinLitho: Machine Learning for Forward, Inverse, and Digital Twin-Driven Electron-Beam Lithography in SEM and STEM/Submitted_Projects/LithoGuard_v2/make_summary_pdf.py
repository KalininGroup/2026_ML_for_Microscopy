"""Render RESEARCH_SUMMARY.md to LithoGuard_v2_Research_Summary.pdf (A4) with reportlab.
Supports the small Markdown subset used in the summary: #/## headings, paragraphs,
'- ' bullets, numbered lines, pipe tables, images, **bold**, `code`."""
import re
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, ListFlowable, ListItem

ROOT = Path(__file__).parent
SRC, OUT = ROOT / "RESEARCH_SUMMARY.md", ROOT / "LithoGuard_v2_Research_Summary.pdf"
INK, MUTED, RULE = colors.HexColor("#191919"), colors.HexColor("#5c5c5c"), colors.HexColor("#d9d9d9")
base = ParagraphStyle("b", fontName="Helvetica", fontSize=7.9, leading=9.9, textColor=INK, spaceAfter=2.6)
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=12.5, leading=15, spaceAfter=3)
h2 = ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=9.2, leading=11.5, spaceBefore=3.5, spaceAfter=1.5,
                    textColor=colors.HexColor("#1b64be"))
cell = ParagraphStyle("c", parent=base, fontSize=7.2, leading=8.6, spaceAfter=0)


def inline(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![*\w])\*(?!\*)(.+?)\*(?!\*)", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
    return t


def build():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    story, i, W = [], 0, A4[0] - 28 * mm
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln:
            i += 1; continue
        if ln.startswith("# "):
            story.append(Paragraph(inline(ln[2:]), title))
        elif ln.startswith("## "):
            story.append(Paragraph(inline(ln[3:]), h2))
        elif ln.startswith("!["):
            path = ROOT / re.search(r"\((.+?)\)", ln).group(1)
            img = Image(str(path)); scale = (W * 0.78) / img.imageWidth
            img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
            story += [Spacer(1, 2), img, Spacer(1, 2)]
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append([Paragraph(inline(c), cell) for c in cells])
                i += 1
            widths = [0.2, 0.12, 0.13, 0.12, 0.17, 0.26]
            t = Table(rows, colWidths=[w * W for w in widths], repeatRows=1)
            t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), .6, INK), ("LINEBELOW", (0, 1), (-1, -1), .3, RULE),
                                   ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]))
            story += [t, Spacer(1, 3)]
            continue
        elif ln.startswith("- ") or re.match(r"^\d+\. ", ln):
            items, numbered = [], not ln.startswith("- ")
            while i < len(lines) and (lines[i].startswith("- ") or re.match(r"^\d+\. ", lines[i])):
                txt = re.sub(r"^(- |\d+\. )", "", lines[i])
                items.append(ListItem(Paragraph(inline(txt), base), leftIndent=9))
                i += 1
            story.append(ListFlowable(items, bulletType="1" if numbered else "bullet", start="1" if numbered else None,
                                      bulletFontSize=7, leftIndent=9, bulletFontName="Helvetica"))
            continue
        else:
            story.append(Paragraph(inline(ln), base))
        i += 1

    def footer(c, d):
        c.setFont("Helvetica", 6.8); c.setFillColor(MUTED)
        c.drawString(14 * mm, 8 * mm, "LithoGuard v2 · synthetic simulation only · AI-assisted (Claude Code) · TwinLitho upstream (MIT)")
        c.drawRightString(A4[0] - 14 * mm, 8 * mm, f"{d.page}")
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=11 * mm,
                            bottomMargin=13 * mm, title="LithoGuard v2 research summary")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    from reportlab.lib.utils import ImageReader  # noqa: F401
    print("wrote", OUT, "pages:", doc.page)


if __name__ == "__main__":
    build()
