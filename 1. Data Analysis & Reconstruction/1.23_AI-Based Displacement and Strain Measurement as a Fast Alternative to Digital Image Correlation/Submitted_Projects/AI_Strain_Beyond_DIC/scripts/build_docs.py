"""Build docs/summary.pdf (pandoc + xelatex) and docs/slides.pdf (beamer)."""
import os, shutil, subprocess, sys
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
os.environ["PATH"] = r"D:\TexLive\texlive\2026\bin\windows" + os.pathsep + os.environ["PATH"]

# summary: <= 2 pages
pypandoc.convert_file(str(DOCS / "summary.md"), "pdf", outputfile=str(DOCS / "summary.pdf"),
                      extra_args=["--pdf-engine=xelatex", "-V", "geometry:margin=1.4cm", "-V", "fontsize=9pt",
                                  "-V", "documentclass=extarticle", "-V", "mainfont=Calibri", "-V", "colorlinks=true",
                                  "--resource-path=."], cworkdir=str(DOCS))
# slides
sd = DOCS / "slides"
subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "slides.tex"], cwd=sd, check=True,
               stdout=subprocess.DEVNULL)
shutil.copy(sd / "slides.pdf", DOCS / "slides.pdf")
try:
    from pypdf import PdfReader
    for f in ["summary.pdf", "slides.pdf"]:
        print(f, len(PdfReader(DOCS / f).pages), "pages")
except ImportError:
    pass
