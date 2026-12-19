"""Markdown -> styled HTML -> PDF (headless Chromium). Numbered headings, table of contents, A4, page numbers in the footer.
Usage: python scripts/build_report_pdf.py docs/final_submission/FINAL_RESEARCH_REPORT.md docs/final_submission/FINAL_RESEARCH_REPORT.pdf
Requires the python 'markdown' package and a Chromium/Chrome binary (CHROME env var or 'chromium')."""
import os, re, subprocess, sys, tempfile
from pathlib import Path
import markdown

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
text = src.read_text()
title_block, body = text.split("<!-- BODY -->", 1) if "<!-- BODY -->" in text else ("", text)
# number ## and ### headings; collect TOC
n2 = n3 = 0; toc = []; lines = []
for ln in body.splitlines():
    m = re.match(r"^(##|###) (.*)", ln)
    if m and not m.group(2).startswith(("References", "Appendix")) or (m and m.group(1) == "###"):
        if m.group(1) == "##":
            n2 += 1; n3 = 0; num = f"{n2}"
        else:
            n3 += 1; num = f"{n2}.{n3}"
        anchor = f"s{num.replace('.', '-')}"
        toc.append((m.group(1), num, m.group(2), anchor))
        ln = f'{m.group(1)} <a id="{anchor}"></a>{num} {m.group(2)}'
    elif m:
        anchor = "s-" + re.sub(r"\W+", "-", m.group(2).lower())
        toc.append((m.group(1), "", m.group(2), anchor)); ln = f'{m.group(1)} <a id="{anchor}"></a>{m.group(2)}'
    lines.append(ln)
toc_html = "<div class='toc'><h2>Contents</h2>" + "".join(
    f"<div class='toc{1 if h == '##' else 2}'><a href='#{a}'>{(n + ' ') if n else ''}{t}</a></div>" for h, n, t, a in toc) + "</div>"
# python-markdown needs a blank line before a list that follows a paragraph line
fixed = []
for ln in lines:
    ln = re.sub(r"^ {2,3}(- |\d+\. )", r"    \1", ln)
    if re.match(r"^\s*(- |\d+\. )", ln) and fixed and fixed[-1].strip() and not re.match(r"^\s*(- |\d+\. )", fixed[-1]) and not fixed[-1].startswith("|"):
        fixed.append("")
    fixed.append(ln)
lines = fixed
md = markdown.Markdown(extensions=["tables", "fenced_code", "attr_list"])
html_body = md.convert("\n".join(lines))
title_html = markdown.markdown(title_block, extensions=["tables", "attr_list"])
css = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; @bottom-center { content: "Page " counter(page) " of " counter(pages); font-size: 8pt; color: #555; }
        @top-right { content: "Team Kim · Project 1.17 · Grain Segmentation in HfO₂-Based Thin Films Using SDM"; font-size: 7.5pt; color: #777; } }
@page :first { @bottom-center { content: none; } @top-right { content: none; } }
body { font-family: "DejaVu Serif", "Liberation Serif", Georgia, serif; font-size: 10pt; line-height: 1.42; color: #1a1a1a; }
h1 { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 20pt; margin: 0 0 6pt 0; }
h2 { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 13.5pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; margin-top: 18pt; page-break-after: avoid; }
h3 { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 11pt; margin-top: 12pt; page-break-after: avoid; }
p { text-align: justify; margin: 4pt 0 6pt 0; }
table { border-collapse: collapse; width: 100%; font-family: "DejaVu Sans", Arial, sans-serif; font-size: 7.6pt; margin: 6pt 0 2pt 0; page-break-inside: avoid; }
th { background: #eef1f5; border-top: 1.2px solid #333; border-bottom: 0.8px solid #333; padding: 2.5pt 3pt; text-align: left; }
td { border-bottom: 0.4px solid #ccc; padding: 2pt 3pt; vertical-align: top; }
img { max-width: 100%; max-height: 8.5cm; display: block; margin: 6pt auto 2pt auto; page-break-inside: avoid; }
.caption, p.caption { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 8.2pt; color: #333; text-align: left; margin: 2pt 0 10pt 0; }
code { font-size: 8.5pt; background: #f4f4f4; padding: 0 2pt; }
pre { font-size: 8pt; background: #f6f6f6; padding: 5pt; white-space: pre-wrap; page-break-inside: avoid; }
.title { text-align: center; padding-top: 55mm; page-break-after: always; }
.title p { text-align: center; }
.toc { page-break-after: always; } .toc a { color: #1a1a1a; text-decoration: none; } .toc1 { font-weight: bold; margin-top: 4pt; } .toc2 { margin-left: 14pt; font-size: 9pt; }
.box { border: 1px solid #999; background: #f7f7f7; padding: 6pt 9pt; margin: 8pt 0; }
"""
html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body><div class='title'>{title_html}</div>{toc_html}{html_body}</body></html>"
tmp = src.parent / "_report_build.html"
tmp.write_text(html)
chrome = os.environ.get("CHROME", "chromium")
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}", tmp.as_uri()], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
tmp.unlink()
print("wrote", out)
