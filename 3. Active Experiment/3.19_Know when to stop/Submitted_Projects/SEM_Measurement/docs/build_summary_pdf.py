"""Render docs/SUMMARY.md to docs/SUMMARY.pdf (A4) with headless Edge or Chrome.

Usage: python docs/build_summary_pdf.py   (needs `pip install markdown` and Edge or Chrome installed)
Prints the page count; the challenge asks for at most 2 pages.
"""
import re
import subprocess
import tempfile
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
CSS = """
@page { size: A4; margin: 12mm 14mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.8pt; line-height: 1.3; color: #111; }
h1 { font-size: 13pt; margin: 0 0 4px; }
h2 { font-size: 10.5pt; margin: 8px 0 3px; border-bottom: 1px solid #ccc; }
p { margin: 3px 0; }
ul, ol { margin: 2px 0 2px 16px; padding: 0; }
li { margin: 1px 0; }
table { border-collapse: collapse; margin: 4px 0; font-size: 8.2pt; }
th, td { border: 1px solid #bbb; padding: 1.5px 5px; }
th { background: #f0f0f0; }
code { font-family: Consolas, monospace; font-size: 8pt; }
"""
BROWSERS = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]


def normalise(md: str) -> str:
    """GitHub-style lists -> python-markdown: blank line before a list, 4-space nesting."""
    out, prev = [], ""
    for line in md.splitlines():
        m = re.match(r"^( *)([-*]|\d+\.) ", line)
        if m:
            line = " " * (2 * len(m.group(1))) + line.lstrip(" ")
            if prev.strip() and not re.match(r"^ *([-*]|\d+\.) ", prev):
                out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def main():
    body = markdown.markdown(normalise((DOCS / "SUMMARY.md").read_text(encoding="utf-8")), extensions=["tables", "sane_lists"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    out = DOCS / "SUMMARY.pdf"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "summary.html"
        src.write_text(html, encoding="utf-8")
        exe = next(b for b in BROWSERS if b.exists())
        subprocess.run([str(exe), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={Path(td) / 'profile'}",
                        f"--print-to-pdf={out}", src.as_uri()], check=True, capture_output=True, timeout=120)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", out.read_bytes()))
    print(f"wrote {out} ({pages} pages)")


if __name__ == "__main__":
    main()
