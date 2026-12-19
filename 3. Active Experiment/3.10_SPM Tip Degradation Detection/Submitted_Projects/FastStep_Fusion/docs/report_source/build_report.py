# -*- coding: utf-8 -*-
"""Build Final_Report.pdf from report_template.html + figures, then verify.

- copies report_template.html -> report.html
- prints with headless Chromium (US Letter; margins from report.css)
- checks: exactly 2 pages, 612x792 pt, word count, text/image bounds, font sizes
- renders both pages at 150 dpi to render/page1.png, render/page2.png
- copies the PDF to DELIVERY/02_Challenge_3.10/Final_Report.pdf
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
CHROME = r"C:/Users/daybr/AppData/Local/ms-playwright/chromium-1234/chrome-win64/chrome.exe"
DELIVERY = Path(r"D:\Microscopy Hackathon 3\DELIVERY\02_Challenge_3.10\Final_Report.pdf")
RENDER = HERE / "render"
RENDER.mkdir(exist_ok=True)

(HERE / "report.html").write_text((HERE / "report_template.html").read_text(encoding="utf-8"), encoding="utf-8")

pdf = HERE / "Final_Report.pdf"
if pdf.exists():
    pdf.unlink()
url = "file:///" + str(HERE / "report.html").replace("\\", "/").replace(" ", "%20")
cmd = [
    CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
    "--no-pdf-header-footer", "--print-to-pdf-no-header",
    f"--print-to-pdf={pdf}", "--virtual-time-budget=12000", url,
]
r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
print("chromium rc", r.returncode)
if r.stderr:
    print(r.stderr.strip()[-400:])
if not pdf.exists():
    sys.exit("PDF not produced")

doc = fitz.open(pdf)
print("PAGE COUNT:", doc.page_count)

total_words = 0
all_sizes = []
for i, page in enumerate(doc):
    w, h = page.rect.width, page.rect.height
    print(f"--- page {i+1}: {w:.1f} x {h:.1f} pt ({w/72:.2f} x {h/72:.2f} in)")
    assert abs(w - 612) < 0.6 and abs(h - 792) < 0.6, (w, h)
    words = page.get_text("words")
    total_words += len(words)
    blocks = page.get_text("blocks")
    d = page.get_text("dict")
    sizes = []
    for b in d["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln["spans"]:
                if sp["text"].strip():
                    sizes.append(round(sp["size"], 2))
    all_sizes.extend(sizes)
    infos = page.get_image_info()
    print(f"  text blocks: {len(blocks)}; images: {len(infos)}; words: {len(words)}")
    # bounds
    ymax = max([b[3] for b in blocks] + [im["bbox"][3] for im in infos])
    ymin = min([b[1] for b in blocks] + [im["bbox"][1] for im in infos])
    xmin = min([b[0] for b in blocks] + [im["bbox"][0] for im in infos])
    xmax = max([b[2] for b in blocks] + [im["bbox"][2] for im in infos])
    print(f"  content bbox pt: x {xmin:.1f}..{xmax:.1f}, y {ymin:.1f}..{ymax:.1f}  (page 612x792)")
    for b in blocks:
        if b[3] > 792 - 25 or b[1] < 25 or b[0] < 30 or b[2] > 612 - 30:
            txt = b[4].strip().replace("\n", " ")[:60]
            print(f"    edge block: x {b[0]:.1f}..{b[2]:.1f} y {b[1]:.1f}..{b[3]:.1f} | {txt}")
    for im in infos:
        x0, y0, x1, y1 = im["bbox"]
        print(f"    image: x {x0:.1f}..{x1:.1f} ({x1-x0:.1f}pt = {(x1-x0)/72:.2f}in) y {y0:.1f}..{y1:.1f} ({y1-y0:.1f}pt = {(y1-y0)/72:.2f}in)")
    pix = page.get_pixmap(dpi=150)
    out = RENDER / f"page{i+1}.png"
    pix.save(out)
    print("  rendered", out, f"{pix.width}x{pix.height}")

print("TOTAL WORDS (pymupdf):", total_words)
from collections import Counter
cnt = Counter(all_sizes)
print("font sizes (pt -> spans):", dict(sorted(cnt.items())))
small = [s for s in all_sizes if s < 7.4]
print("spans below 7.4 pt:", len(small), sorted(set(small)))
doc.close()

assert doc.page_count == 2, doc.page_count
if DELIVERY.parent.exists():
    shutil.copyfile(pdf, DELIVERY)
    print("copied ->", DELIVERY)
