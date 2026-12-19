"""Build every submission deliverable from the result files of the pipeline.

    python scripts/build_deliverables.py                      # reads results/
    python scripts/build_deliverables.py --results path/to/results   # e.g. results downloaded from Kaggle

Writes to docs/: the two Excalidraw method figures (.excalidraw, editable on excalidraw.com, plus .svg/.png), the
pitch deck (PPTX + PDF, no speaker notes) and the two-page write-up (DOCX + PDF). Presenter material (the deck with
speaker notes, a recording PDF with each slide above its script, the two-minute script and the form answers) goes to --helpers, outside the
repository. Every number comes from the result files; anything missing is shown as "pending" and listed at the end,
so rerun this after the full run.

Requires python-pptx, python-docx, matplotlib, cairosvg, fonttools; LibreOffice for the PDFs; Chrome or Chromium
for the hand-drawn figures (cairosvg is the fallback). Fonts: Inter and Comic Neue.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
for p in (ROOT / "src", ROOT / "starter" / "src", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

from deliverables import deck, figure, numbers, panels, texts, writeup  # noqa: E402

STEM = "Can_We_Trust_The_Atoms"


def _ms_office_pdf(path: Path) -> Path | None:
    """Fallback on Windows without LibreOffice: export with Word or PowerPoint through COM."""
    if sys.platform != "win32" or not shutil.which("powershell"):
        return None
    src, dst = str(path.resolve()), str(path.resolve().with_suffix(".pdf"))
    if path.suffix == ".docx":   # 17 = wdFormatPDF
        ps = (f"$w = New-Object -ComObject Word.Application; $d = $w.Documents.Open('{src}', $false, $true); "
              f"$d.SaveAs([ref]'{dst}', [ref]17); $d.Close($false); $w.Quit()")
    elif path.suffix == ".pptx":   # 32 = ppSaveAsPDF
        ps = (f"$p = New-Object -ComObject PowerPoint.Application; $d = $p.Presentations.Open('{src}', $true, $false, "
              f"$false); $d.SaveAs('{dst}', 32); $d.Close(); $p.Quit()")
    else:
        return None
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                       text=True, timeout=300)
    return Path(dst) if r.returncode == 0 and Path(dst).exists() else None


def to_pdf(path: Path) -> Path:
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        pdf = _ms_office_pdf(path)
        if pdf is None:
            print(f"LibreOffice not found: {path.name} not converted to PDF")
        return pdf or path
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([office, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pdf",
                        "--outdir", str(path.parent), str(path)], check=True, capture_output=True, timeout=300)
    return path.with_suffix(".pdf")


def recording_pdf(slides_pdf: Path, N: dict, out: Path, width: int = 1920) -> Path:
    """Recording copy: every page is the exact slide (top 1920 × 1080, crop this in OBS) with its script below.

    All pages have the same size, so the OBS crop stays valid from the first slide to the last."""
    from PIL import Image, ImageDraw, ImageFont
    height = width * 9 // 16
    notes_h = 640
    font_dir = Path("/usr/share/fonts/opentype/inter")

    def font(name, size):
        try:
            return ImageFont.truetype(str(font_dir / name), size)
        except OSError:
            return ImageFont.load_default()

    def wrap(draw, text, f, w):
        lines, line = [], ""
        for word in text.split():
            t = f"{line} {word}".strip()
            if draw.textlength(t, font=f) <= w:
                line = t
            else:
                lines.append(line)
                line = word
        return lines + [line]

    notes, wpm, t0 = texts.notes(N), 150.0, 0.0
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(width), "-scale-to-y", str(height), str(slides_pdf),
                        f"{tmp}/s"], check=True)
        shots = sorted(Path(tmp).glob("s-*.png"))
        for k, (shot, note) in enumerate(zip(shots, notes)):
            dur = len(note.split()) / wpm * 60
            page = Image.new("RGB", (width, height + notes_h), "white")
            page.paste(Image.open(shot).convert("RGB").resize((width, height)), (0, 0))
            d = ImageDraw.Draw(page)
            d.rectangle([0, height, width, height + 6], fill="#1F7AE0")  # crop line: everything above is the slide
            head = (f"Slide {k + 1} / {len(notes)}  ·  {int(t0 // 60)}:{int(t0 % 60):02d} - "
                    f"{int((t0 + dur) // 60)}:{int((t0 + dur) % 60):02d}  ·  {len(note.split())} words")
            d.text((50, height + 30), head, font=font("Inter-SemiBold.otf", 30), fill="#5B6B7F")
            d.text((50, height + 78), "Point at: " + texts.cues(N)[k], font=font("Inter-Regular.otf", 28),
                   fill="#C77700")
            for size in (40, 37, 34, 31, 28):
                f = font("Inter-Regular.otf", size)
                lines = wrap(d, note, f, width - 100)
                if len(lines) * size * 1.35 <= notes_h - 150:
                    break
            y = height + 135
            for ln in lines:
                d.text((50, y), ln, font=f, fill="#0B1F3A")
                y += int(size * 1.35)
            pages.append(page)
            t0 += dur
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=150, quality=95)
    return out


def presenter_page(slides_pdf: Path, N: dict, out: Path) -> Path:
    """Full-screen presenter page (start.sh): slide at 1440 × 810 top left (crop this in OBS), script on the
    right, timer below. → / Space: next (the first press starts the timer), ←: back, R: reset."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("slide-*.png"):
        old.unlink()
    subprocess.run(["pdftoppm", "-png", "-scale-to-x", "1440", "-scale-to-y", "810", str(slides_pdf),
                    str(out / "slide")], check=True)
    for f in out.glob("slide-*.png"):  # pdftoppm pads page numbers (slide-01) when there are 10 or more
        f.rename(out / f"slide-{int(f.stem.split('-')[1])}.png")
    bold = re.compile(r"(?<![\w.])(\d(?:[\d.,]*\d)?\s*(?:percent|times|px|pixel|scenes|images)?)(?![\w])")
    rows, t0 = [], 0.0
    for k, note in enumerate(texts.notes(N)):
        t1 = t0 + len(note.split()) / 150.0 * 60
        mmss = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
        rows.append([texts.SLIDE_TITLES[k], round(t1), f"{mmss(t0)}–{mmss(t1)}", bold.sub(r"<b>\1</b>", note),
                     texts.cues(N)[k]])
        t0 = t1
    html = (Path(__file__).parent / "deliverables" / "presenter_template.html").read_text()
    html = (html.replace("__SLIDES__", json.dumps(rows, ensure_ascii=False, indent=1))
            .replace("__TITLE__", "Can we trust the atoms").replace("__N__", str(len(rows))))
    (out / "index.html").write_text(html)
    sh = out / "start.sh"
    sh.write_text('#!/usr/bin/env bash\n# Ouvre la page presentateur en plein ecran (quitter : Alt+F4).\n'
                  'cd "$(dirname "$0")"\n'
                  'exec google-chrome --kiosk --new-window --user-data-dir=/tmp/atoms-presenter-profile \\\n'
                  '  --no-first-run --disable-translate "file://$PWD/index.html"\n')
    sh.chmod(0o755)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=None,
                    help="the pipeline's results folder (default: results/, else reports/final, else the latest "
                         "reports/run*)")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="data folder (for the title image only)")
    ap.add_argument("--helpers", type=Path, default=ROOT.parent / f"{ROOT.name}_presenter",
                    help="folder outside the repository for the deck with notes, the script and the form answers")
    a = ap.parse_args()
    if a.results is None:
        runs = sorted((ROOT / "reports").glob("run*"))
        if (ROOT / "reports" / "final" / "freeze.json").exists():
            runs.append(ROOT / "reports" / "final")
        a.results = ROOT / "results" if (ROOT / "results" / "freeze.json").exists() or not runs else runs[-1]
    print("results:", a.results)
    N = numbers.collect(a.results.resolve())
    method_figs = figure.build(DOCS)
    print("figures:", ", ".join(p.name for p in method_figs.values()))
    figs = panels.build(DOCS / "figures", method_figs, a.data)
    figs.update(panels.results_panels(N, DOCS / "figures"))
    print("deck:", to_pdf(deck.build(DOCS / f"{STEM}_Presentation.pptx", N, figs, [])))
    print("write-up:", to_pdf(writeup.build(DOCS / f"{STEM}_Write-Up.docx", N, figs)))
    # presenter material stays outside the repository: deck with speaker notes, notes pages, script, form answers
    a.helpers.mkdir(parents=True, exist_ok=True)
    deck.build(a.helpers / f"{STEM}_Presentation_with_Notes.pptx", N, figs, texts.notes(N))
    recording_pdf(DOCS / f"{STEM}_Presentation.pdf", N, a.helpers / f"{STEM}_Presentation_with_Notes.pdf")
    presenter_page(DOCS / f"{STEM}_Presentation.pdf", N, a.helpers / "presenter")
    (a.helpers / f"{STEM}_2min_Pitch.md").write_text(texts.pitch_md(N), encoding="utf-8")
    miss = numbers.missing(N)
    (a.helpers / "SUBMISSION_FORM.md").write_text(texts.form_md(N, miss), encoding="utf-8")
    print("presenter material (not in the repository):", a.helpers)
    if miss:
        print("\nStill pending (rerun after the full run):\n  - " + "\n  - ".join(miss))


if __name__ == "__main__":
    main()
