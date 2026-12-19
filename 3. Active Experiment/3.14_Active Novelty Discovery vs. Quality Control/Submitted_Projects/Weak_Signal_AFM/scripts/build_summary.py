"""Build docs/summary-draft.pdf from the Markdown draft and the two checked-in figures.

Run with --rebuild-maps to replay the cAFM example first. See docs/rebuild-summary.md.
"""
import argparse
from io import BytesIO
from pathlib import Path
import re
from urllib.parse import urljoin
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
import reportlab
from reportlab.pdfbase.pdfmetrics import registerFont, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "summary-draft.md"
BASE = "https://github.com/en-shuo-zhang/mic-hackathon-3/blob/main/docs/"
INK, TEAL, MUTED = "#132D43", "#006F6B", "#42596B"
LEFT, WIDTH, HEIGHT = 40, 532, 792
# These fonts ship with ReportLab and are embedded in the output.
FONTS = Path(reportlab.__file__).parent / "fonts"
BOLD = "VeraBold"
registerFont(TTFont(BOLD, str(FONTS / "VeraBd.ttf")))
registerFont(TTFont("Vera", str(FONTS / "Vera.ttf")))


def inline(text):
    """Resolve Markdown links for readers opening the PDF away from GitHub."""
    def link(match):
        label, target = match.groups()
        return f'<a color="{TEAL}" href="{urljoin(BASE, target)}">{label}</a>'

    return re.sub(r'\[([^]]+)\]\(([^)]+)\)', link, escape(text))


def paragraph(text, size, color=INK):
    style = ParagraphStyle("body", fontName="Vera", fontSize=size,
                           leading=1.24 * size, textColor=HexColor(color))
    return Paragraph(inline(text), style)


def line(canvas, y):
    canvas.setStrokeColor(HexColor("#C9D8DD"))
    canvas.setLineWidth(0.6)
    canvas.line(LEFT, y, LEFT + WIDTH, y)


def table(canvas, y, block, widths):
    rows = [r.strip("|").split("|") for r in block.splitlines() if not r.startswith("|---")]
    for index, row in enumerate(rows):
        bold = index == 0 or row[0].strip() == "All strategies"
        font = BOLD if bold else "Vera"
        y -= 18
        if bold:
            canvas.setFillColor(HexColor("#EAF4F3"))
            canvas.rect(LEFT, y, WIDTH, 18, fill=1, stroke=0)
        canvas.setFont(font, 9.6)
        canvas.setFillColor(HexColor(TEAL if bold else INK))
        x = LEFT
        for cell, width in zip(row, widths, strict=True):
            if stringWidth(cell.strip(), font, 9.6) > width - 12:
                raise ValueError(f"Table cell too wide: {cell}")
            canvas.drawString(x + 6, y + 5, cell.strip())
            x += width
        line(canvas, y)
    return y


def render_page(canvas, number, title, authors, blocks, scale):
    """Follow the draft's block order. Reserve a footer and fit each page independently."""
    canvas.setFont(BOLD, 10)
    canvas.setFillColor(HexColor(TEAL))
    canvas.drawString(LEFT, 757, "MICROSCOPY HACKATHON 3    /    CHALLENGE 3.14")
    canvas.setFillColor(HexColor(MUTED))
    canvas.drawRightString(572, 757, f"UC    /    {number:02d}")
    line(canvas, 745)
    line(canvas, 44)
    footer = paragraph(authors, 9.6)
    _, h = footer.wrap(WIDTH, 30)
    footer.drawOn(canvas, LEFT, 34 - h)

    y = 732
    if number == 1:
        size = min(25, WIDTH / stringWidth(title, BOLD, 1))
        canvas.setFont(BOLD, size)
        canvas.setFillColor(HexColor(INK))
        canvas.drawString(LEFT, y - size, title)
        y -= size + 12

    gap = (9 if number == 1 else 7.5) * scale
    caption = False
    for i, block in enumerate(blocks):
        if block.startswith("## "):
            size = (18 if i == 0 else 14) * scale
            if stringWidth(block[3:], BOLD, size) > WIDTH:
                raise ValueError(f"Heading too wide: {block}")
            y -= size + (4 if i else 0)
            canvas.setFont(BOLD, size)
            canvas.setFillColor(HexColor(INK))
            canvas.drawString(LEFT, y, block[3:])
        elif block.startswith("|"):
            widths = (194, 98, 118, 122) if number == 1 else (134, 105, 145, 148)
            y = table(canvas, y, block, widths)
        elif block.startswith("!["):
            path = SOURCE.parent / re.fullmatch(r'!\[.*?\]\((.+)\)', block).group(1)
            w = (524 if number == 1 else 500) * scale
            # Let ReportLab derive the object ID from pixels, independent of checkout path.
            image = ImageReader(str(path))
            width, height = image.getSize()
            h = w * height / width
            y -= h
            canvas.drawImage(image, (612 - w) / 2, y, w, h)
        else:
            size = (9.3 if caption else 10.2) * scale
            body = paragraph(block, size, MUTED if caption else INK)
            _, h = body.wrap(WIDTH, HEIGHT)
            y -= h
            body.drawOn(canvas, LEFT, y)
        caption = block.startswith(("![", "|"))
        y -= gap
    return y + gap


def build_pdf():
    # Keep the matched experiment on page one and the persistent loss example on page two.
    blocks = re.split(r"\n\s*\n", SOURCE.read_text(encoding="utf-8").strip())
    title, authors = blocks[0].removeprefix("# "), blocks[1]
    split = blocks.index("## When nearby readings agree for the wrong reason")
    output = BytesIO()
    canvas = Canvas(output, pagesize=(612, HEIGHT), invariant=True)
    canvas.setTitle(title)
    canvas.setAuthor(authors.split(" · ")[0])
    for number, page in enumerate((blocks[2:split], blocks[split:]), 1):
        for pct in range(100, 89, -1):
            probe = Canvas(BytesIO(), pagesize=(612, HEIGHT))
            if render_page(probe, number, title, authors, page, pct / 100) >= 53:
                break
        else:
            raise ValueError(f"Shorten page {number} to keep the summary legible.")
        render_page(canvas, number, title, authors, page, pct / 100)
        canvas.showPage()
    canvas.save()
    SOURCE.with_suffix(".pdf").write_bytes(output.getvalue())
    print("Wrote docs/summary-draft.pdf (2 pages)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-maps", action="store_true", help="Regenerate the three-map figure first.")
    if parser.parse_args().rebuild_maps:
        from summary_maps import build_maps
        build_maps()
    build_pdf()
