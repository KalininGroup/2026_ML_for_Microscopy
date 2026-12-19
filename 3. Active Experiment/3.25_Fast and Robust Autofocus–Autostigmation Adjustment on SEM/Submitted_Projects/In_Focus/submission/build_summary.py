"""Builds submission/summary.pdf from summary.md.

    python submission/build_summary.py

Needs the `markdown` Python package and Google Chrome (used headless to print the page).
"""
import re
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: A4; margin: 14mm 15mm; }
body { font-family: Charter, Georgia, "Times New Roman", serif; font-size: 10pt; line-height: 1.33; color: #111; margin: 0; }
.by { color: #333; margin: 0 0 6pt 0; }
.foot { font-size: 9pt; color: #333; margin-top: 6pt; }
h1 { font-size: 15.5pt; margin: 0 0 3pt 0; line-height: 1.2; }
h3 { font-size: 11.2pt; margin: 9pt 0 2pt 0; }
p { margin: 3.5pt 0; }
ul { margin: 3pt 0; padding-left: 14pt; }
li { margin: 1.5pt 0; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0; font-size: 9pt; }
th, td { border-bottom: 0.5pt solid #bbb; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { border-bottom: 1pt solid #191919; }
.figs { display: flex; justify-content: space-between; align-items: center; margin: 5pt 0 2pt 0; }
em { color: #444; }
a { color: #1a4f9c; text-decoration: none; }
"""

body = markdown.markdown((HERE / "summary.md").read_text(), extensions=["tables"])
body = re.sub(r"(?<![\"'>=])(https://[^\s<·]+[^\s<·.,])", r'<a href="\1">\1</a>', body)
html = f"<!doctype html><html><head><meta charset='utf-8'><title>What is in focus? SEM-FASTGym 3.25 summary</title><style>{CSS}</style></head><body>{body}</body></html>"
(HERE / "summary.html").write_text(html)
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={HERE / 'summary.pdf'}", f"file://{HERE / 'summary.html'}"],
               check=True, stderr=subprocess.DEVNULL)
pages = len(re.findall(rb"/Type\s*/Page[^s]", (HERE / "summary.pdf").read_bytes()))
print(f"wrote {HERE / 'summary.pdf'} ({pages} pages)")
