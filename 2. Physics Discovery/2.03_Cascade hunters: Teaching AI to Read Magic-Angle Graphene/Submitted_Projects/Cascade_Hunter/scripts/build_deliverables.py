"""Build every submission deliverable from the repository: the Excalidraw pipeline figure, the data panels,
the pitch deck (PPTX + PDF) and the two-page write-up (DOCX + PDF).

    python scripts/build_deliverables.py            # needs the dataset (downloads on first use)

Requires python-pptx, python-docx, matplotlib, cairosvg, fonttools; LibreOffice for the PDFs; Google Chrome or
Chromium for the hand-drawn figure (cairosvg is the fallback). Fonts: Inter and Comic Neue.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deliverables import deck, figure, panels, writeup  # noqa: E402


def to_pdf(path: Path) -> Path:
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        print(f"LibreOffice not found: {path.name} not converted to PDF")
        return path
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([office, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pdf",
                        "--outdir", str(path.parent), str(path)], check=True, capture_output=True, timeout=300)
    return path.with_suffix(".pdf")


def main() -> None:
    print("figure:", figure.build(DOCS))
    figs = panels.build(DOCS / "figures")
    print("panels:", ", ".join(p.name for p in figs.values()))
    print("deck:", to_pdf(deck.build(DOCS / "Cascade_Hunter_Project_Presentation.pptx", figs)))
    print("write-up:", to_pdf(writeup.build(DOCS / "Cascade_Hunter_Project_Write-Up.docx", figs)))


if __name__ == "__main__":
    main()
