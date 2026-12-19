"""Two-page summary: Markdown -> two-column A4 HTML -> PDF (headless Chromium). Usage: build_summary_pdf.py MD PDF [font_pt]"""
import os, re, subprocess, sys
from pathlib import Path
import markdown
src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); fs = float(sys.argv[3]) if len(sys.argv) > 3 else 8.2
head, cols = src.read_text().split("<!-- COLS -->")
def conv(t):
    fixed = []
    for ln in t.splitlines():
        ln = re.sub(r"^ {2,3}(- |\d+\. )", r"    \1", ln)
        if re.match(r"^\s*(- |\d+\. )", ln) and fixed and fixed[-1].strip() and not re.match(r"^\s*(- |\d+\. )", fixed[-1]):
            fixed.append("")
        fixed.append(ln)
    return markdown.markdown("\n".join(fixed), extensions=["tables", "md_in_html"])
css = f"""@page {{ size: A4; margin: 10mm 11mm 10mm 11mm; @bottom-center {{ content: "Team Kim · Project 1.17 · 17 December 2026 · page " counter(page) " of 2"; font-size: 6.5pt; color: #666; }} }}
body {{ font-family: "DejaVu Sans", Arial, sans-serif; font-size: {fs}pt; line-height: 1.28; color: #1a1a1a; margin: 0; }}
h1 {{ font-size: 13.2pt; margin: 0 0 3pt 0; line-height: 1.15; color: #12355b; }}
.head p {{ text-align: left; margin: 1pt 0 3pt 0; font-size: {fs - 0.4}pt; }}
.note {{ border-left: 3px solid #d9822b; background: #fbf3ea; padding: 3pt 6pt; margin: 3pt 0 4pt 0; font-size: {fs - 0.4}pt; }}
.abstract {{ border-left: 3px solid #12355b; background: #f1f4f8; padding: 3pt 6pt; margin: 3pt 0 4pt 0; font-size: {fs - 0.3}pt; text-align: justify; }}
.cols {{ column-count: 2; column-gap: 7mm; }}
.span {{ column-span: all; margin: 3pt 0 3pt 0; break-inside: avoid; }} .span .cap {{ text-align: center; margin-bottom: 2pt; }} .cap {{ break-inside: avoid; }} .keep {{ break-inside: avoid; }}
h2 {{ font-size: {fs + 1.6}pt; color: #12355b; margin: 5pt 0 2pt 0; border-bottom: 0.8px solid #9ab; break-after: avoid; }}
p {{ margin: 2pt 0 3pt 0; text-align: justify; }} ul, ol {{ margin: 1pt 0 3pt 0; padding-left: 12pt; }} li {{ margin: 0 0 1.5pt 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: {fs - 1.2}pt; margin: 3pt 0 1pt 0; break-inside: avoid; }}
th {{ background: #eef1f5; border-top: 1px solid #333; border-bottom: 0.7px solid #333; padding: 1.5pt 2pt; text-align: left; }} td {{ border-bottom: 0.4px solid #ccc; padding: 1.2pt 2pt; }}
img {{ width: 100%; display: block; margin: 2pt 0; break-inside: avoid; }}
.cap {{ font-size: {fs - 1.2}pt; color: #333; margin: 0 0 4pt 0; text-align: left; }} .refs {{ font-size: {fs - 1.5}pt; text-align: left; }}
code {{ font-size: {fs - 1}pt; }}"""
html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body><div class='head'>{conv(head)}</div><div class='cols'>{conv(cols)}</div></body></html>"
tmp = src.parent / "_summary_build.html"; tmp.write_text(html)
subprocess.run([os.environ.get("CHROME", "chromium"), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}", tmp.as_uri()], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
tmp.unlink(); print("wrote", out)
