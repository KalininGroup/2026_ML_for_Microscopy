"""Render docs/summary.md to docs/summary.pdf (A4) via HTML + headless Chrome/Edge.

Supports the markdown subset used in summary.md: #/## headings, paragraphs, '*' bullets,
pipe tables, **bold**, *italic*, `code`, links, HTML comments (dropped).
"""

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium", "chromium-browser"]

CSS = """
@page { size: A4; margin: 13mm 14mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.3pt; line-height: 1.32; color: #191919; }
h1 { font-size: 14.5pt; margin: 0 0 4px 0; }
h2 { font-size: 11pt; color: #1c5fae; margin: 9px 0 3px 0; border-bottom: 1px solid #ddd; }
p { margin: 3px 0 4px 0; }
ul { margin: 2px 0 4px 0; padding-left: 16px; }
li { margin: 1px 0; }
table { border-collapse: collapse; margin: 4px 0 5px 0; font-size: 8.6pt; }
th, td { border-bottom: 1px solid #ddd; padding: 1.5px 6px; text-align: left; }
th { background: #f2f4f7; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f4f4f4; padding: 0 2px; }
em.meta { color: #555; }
figure { margin: 5px 0; } figure img { width: 100%; }
figcaption { font-size: 8.3pt; color: #444; margin-top: 2px; }
"""


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = s.replace("\\*", "&#42;")
    s = re.sub(r"(?<![\w*])\*(\S.*?)\*(?!\w)", r"<i>\1</i>", s)
    s = re.sub(r"(https?://[^\s<,)]+[^\s<,).])", r'<a href="\1">\1</a>', s)
    return s


def convert(md):
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    out, para, lst, table = [], [], [], []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()
        if lst:
            out.append("<ul>" + "".join("<li>" + inline(x) + "</li>" for x in lst) + "</ul>")
            lst.clear()
        if table:
            rows = [r for r in table if not re.match(r"^\|[\s\-|]+\|$", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            h = "<tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells[0]) + "</tr>"
            b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f"<table>{h}{b}</table>")
            table.clear()

    for line in md.splitlines():
        if not line.strip():
            flush()
        elif re.match(r"^!\[.*\]\(.+\)$", line.strip()):
            flush()
            cap, path = re.match(r"^!\[(.*)\]\((.+)\)$", line.strip()).groups()
            uri = (ROOT / "docs" / path).resolve().as_uri()
            out.append(f"<figure><img src='{uri}'><figcaption>{inline(cap)}</figcaption></figure>")
        elif line.startswith("# "):
            flush(); out.append(f"<h1>{inline(line[2:])}</h1>")
        elif line.startswith("## "):
            flush(); out.append(f"<h2>{inline(line[3:])}</h2>")
        elif line.startswith("|"):
            if para or lst:
                flush()
            table.append(line.strip())
        elif line.startswith("* "):
            if para or table:
                flush()
            lst.append(line[2:])
        elif line.startswith("  ") and lst:
            lst[-1] += " " + line.strip()
        else:
            para.append(line.strip())
    flush()
    return "\n".join(out)


def main():
    src = ROOT / "docs" / "summary.md"
    page = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{convert(src.read_text(encoding='utf-8'))}</body></html>"
    tmp = ROOT / "docs" / "summary.html"
    tmp.write_text(page, encoding="utf-8")
    exe = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if exe is None:
        sys.exit("no Chrome/Edge found; open docs/summary.html and print to PDF")
    pdf = ROOT / "docs" / "summary.pdf"
    subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, capture_output=True, timeout=120)
    n = len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))
    print(f"wrote {pdf} ({n} pages)")


if __name__ == "__main__":
    main()
