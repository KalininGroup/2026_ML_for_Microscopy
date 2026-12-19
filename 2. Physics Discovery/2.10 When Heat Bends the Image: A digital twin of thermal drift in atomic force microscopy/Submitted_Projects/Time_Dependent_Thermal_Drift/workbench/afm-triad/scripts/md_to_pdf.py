"""Minimal Markdown -> PDF renderer (ReportLab, Times New Roman embedded) for execution reports."""
from __future__ import annotations
import re, sys
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONTS = {"normal": (r"C:\Windows\Fonts\times.ttf", "TNR"), "bold": (r"C:\Windows\Fonts\timesbd.ttf", "TNR-Bold"),
         "italic": (r"C:\Windows\Fonts\timesi.ttf", "TNR-Italic"), "bolditalic": (r"C:\Windows\Fonts\timesbi.ttf", "TNR-BoldItalic")}
for k, (path, name) in FONTS.items():
    try:
        pdfmetrics.registerFont(TTFont(name, path))
    except Exception:
        pass
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-BoldItalic")

S = {
    "h1": ParagraphStyle("h1", fontName="TNR-Bold", fontSize=17, leading=21, spaceAfter=7, textColor=colors.black),
    "h2": ParagraphStyle("h2", fontName="TNR-Bold", fontSize=13, leading=16, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#0b2545")),
    "h3": ParagraphStyle("h3", fontName="TNR-Bold", fontSize=11, leading=14, spaceBefore=7, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="TNR", fontSize=9.6, leading=13.0, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", fontName="TNR", fontSize=9.6, leading=13.0, leftIndent=12, bulletIndent=3, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName="TNR", fontSize=8.2, leading=10.3),
    "cellb": ParagraphStyle("cellb", fontName="TNR-Bold", fontSize=8.2, leading=10.3, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.0, leading=10.0, backColor=colors.HexColor("#f3f5f8"), leftIndent=4, rightIndent=4, spaceBefore=4, spaceAfter=6),
}


def inline(s: str) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r"<font face='Courier' size='8.5'>\1</font>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", s)
    return s


def parse_table(lines):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def build(md_path: Path, pdf_path: Path, footer_text: str = "AFM TRIAD · MTC / OpenBot · generated from actual executed evidence"):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                            title=md_path.stem, author="AFM TRIAD / dFRYX LAB")
    story = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            block = []; i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i]); i += 1
            story.append(Preformatted("\n".join(block), S["code"])); i += 1; continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?$", lines[i + 1]):
            tlines = [ln, lines[i + 1]]; i += 2
            while i < len(lines) and lines[i].startswith("|"):
                tlines.append(lines[i]); i += 1
            rows = parse_table(tlines)
            data = []
            for ri, r in enumerate(rows):
                data.append([Paragraph(inline(c), S["cellb"] if ri == 0 else S["cell"]) for c in r])
            ncol = max(len(r) for r in rows)
            avail = doc.width
            if ncol == 2:
                widths = [avail * 0.27, avail * 0.73]
            elif ncol == 3:
                widths = [avail * 0.28, avail * 0.40, avail * 0.32]
            elif ncol == 4:
                widths = [avail * 0.20, avail * 0.27, avail * 0.27, avail * 0.26]
            elif ncol == 5:
                widths = [avail * 0.19, avail * 0.16, avail * 0.17, avail * 0.17, avail * 0.31]
            else:
                widths = [avail / ncol] * ncol
            tbl = Table(data, colWidths=widths, repeatRows=1)
            tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b2545")), ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9aa7b5")),
                                     ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                                     ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                                     ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7fa")])]))
            story.append(tbl); story.append(Spacer(1, 4)); continue
        if ln.startswith("# "):
            story.append(Paragraph(inline(ln[2:]), S["h1"]))
        elif ln.startswith("## "):
            story.append(Paragraph(inline(ln[3:]), S["h2"]))
        elif ln.startswith("### "):
            story.append(Paragraph(inline(ln[4:]), S["h3"]))
        elif ln.strip() == "---":
            story.append(Spacer(1, 4))
        elif re.match(r"^- ", ln):
            story.append(Paragraph(inline(ln[2:]), S["bullet"], bulletText="•"))
        elif re.match(r"^\d+\. ", ln):
            m = re.match(r"^(\d+)\. (.*)", ln); story.append(Paragraph(inline(m.group(2)), S["bullet"], bulletText=m.group(1) + "."))
        elif ln.strip():
            story.append(Paragraph(inline(ln), S["body"]))
        i += 1

    def deco(canv, d):
        canv.saveState(); canv.setFont("TNR", 8); canv.setFillColor(colors.HexColor("#555555"))
        canv.drawString(16 * mm, 9 * mm, footer_text)
        canv.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {canv.getPageNumber()}")
        canv.restoreState()
    doc.build(story, onFirstPage=deco, onLaterPages=deco)


if __name__ == "__main__":
    mdp = Path(sys.argv[1]); pdfp = Path(sys.argv[2]) if len(sys.argv) > 2 else mdp.with_suffix(".pdf")
    build(mdp, pdfp, sys.argv[3] if len(sys.argv) > 3 else "AFM TRIAD · actual executed evidence")
    print("PDF written:", pdfp, pdfp.stat().st_size)
