"""Build the abstract for submission from docs/ABSTRACT.md (the source that is edited).

    python scripts/build_abstract.py

Writes docs/abstract/Beyond_Vision_Abstract.docx (upload to Google Drive and open with Google Docs),
.html and, when Google Chrome is installed, .pdf (printed from the HTML, A4, to check the page count).
Needs pandoc on the PATH. Presentation only: the text is not changed apart from dropping the code
formatting of trace names. Figure 1 (docs/abstract/fig1_heldout_accuracy.png) is drawn first, from
the summary result reports/locked_eval.json alone.
"""
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/ABSTRACT.md"
OUT = ROOT / "docs/abstract"
NAME = "Beyond_Vision_Abstract"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
CSS = """@page { size: A4; margin: 18mm 19mm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 10.5pt; line-height: 1.32; color: #191919; }
h1 { font-size: 14.5pt; line-height: 1.25; margin: 0 0 4pt; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt; }
p { margin: 0 0 5pt; } ul { margin: 0 0 5pt; padding-left: 16pt; } li { margin-bottom: 2pt; }
table { border-collapse: collapse; margin: 4pt 0 6pt; font-size: 9.5pt; width: 100%; }
th, td { border: 0.6pt solid #999; padding: 2.5pt 5pt; text-align: left; }
img { display: block; width: 86%; margin: 5pt auto 2pt; }
"""
FIGURE = OUT / "fig1_heldout_accuracy.png"
COLOUR = {"gpt0": "#257de0", "gpt1": "#f47230", "gpt2": "#00b894"}


def figure() -> None:
    """Held-out top-1 with Wilson intervals, chance and the organisers' example reward; numbers from the summary result."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((ROOT / "reports/locked_eval.json").read_text())["rows"]
    ink, muted = "#191919", "#666666"
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8.5}):
        fig, ax = plt.subplots(figsize=(6.0, 1.75))
        for k, trace in enumerate(COLOUR):
            model, base = rows[trace][f"{trace}/selected"], rows[trace]["baseline/mean-max"]
            y = k * 2.5
            ax.barh(y, model["top1"], height=0.9, color=COLOUR[trace])
            ax.plot(model["top1_wilson95"], [y, y], color=ink, linewidth=1.4, solid_capstyle="round")
            ax.text(model["top1_wilson95"][1] + 0.012, y, f"{model['top1_hits']}/30 = {model['top1'] * 100:.0f}%", va="center", fontweight="bold", color=ink)
            ax.barh(y + 1.0, base["top1_hits"] / 30, height=0.9, color="#b0b0b0")
            ax.text(max(base["top1_hits"] / 30, 0.05) + 0.012, y + 1.0, f"{base['top1_hits']}/30", va="center", color=ink)
        ax.axvline(0.05, color=ink, linewidth=1.1, linestyle=(0, (4, 3)))
        ax.text(0.056, -0.95, "chance 5%", va="center", color=ink)
        ax.set_yticks([0, 1.0, 2.5, 3.5, 5.0, 6.0], ["gpt0 · frozen model", "organisers' example reward", "gpt1 · frozen model",
                                                      "organisers' example reward", "gpt2 · frozen model", "organisers' example reward"])
        ax.set_ylim(6.7, -1.45)
        ax.set_xlim(0, 0.82)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "20%", "40%", "60%", "80%"])
        ax.set_xlabel("top-1 accuracy on 30 held-out decisions", color=muted)
        ax.tick_params(length=0, colors=ink)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        fig.savefig(FIGURE, dpi=300, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    print(f"wrote docs/abstract/{FIGURE.name}")


def reference_docx(folder: Path) -> Path:
    """pandoc's default reference document with smaller type and margins, so the .docx fits two pages."""
    ref = folder / "reference.docx"
    ref.write_bytes(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], check=True, capture_output=True).stdout)
    out = folder / "reference_small.docx"
    size = {"Title": 30, "Heading1": 30, "Heading2": 23}                     # half-points
    with zipfile.ZipFile(ref) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                text = data.decode()
                text = re.sub(r'(<w:docDefaults>.*?<w:rPr>)', r'\1<w:sz w:val="21"/><w:szCs w:val="21"/>', text, count=1, flags=re.S)
                for style, half_points in size.items():
                    def shrink(match, hp=half_points):
                        return re.sub(r'<w:sz w:val="\d+"\s*/>', f'<w:sz w:val="{hp}"/>', match.group(0))
                    text = re.sub(rf'<w:style [^>]*w:styleId="{style}".*?</w:style>', shrink, text, flags=re.S)
                data = text.encode()
            elif item.filename == "word/document.xml":
                data = re.sub(r'<w:pgMar [^>]*/>', '<w:pgMar w:top="1020" w:right="1077" w:bottom="1020" w:left="1077" '
                              'w:header="567" w:footer="567" w:gutter="0"/>', data.decode()).encode()
            zout.writestr(item, data)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure()
    text = re.sub(r"`([^`]+)`", r"\1", SOURCE.read_text())                  # trace names as plain words
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "abstract.md").write_text(text)
        (tmp / "style.css").write_text(CSS)
        subprocess.run(["pandoc", str(tmp / "abstract.md"), "-f", "gfm", "-o", str(OUT / f"{NAME}.docx"), "--resource-path", str(SOURCE.parent),
                        "--reference-doc", str(reference_docx(tmp))], check=True)
        subprocess.run(["pandoc", str(tmp / "abstract.md"), "-f", "gfm", "-s", "--embed-resources", "--resource-path", str(SOURCE.parent), "-c", str(tmp / "style.css"),
                        "--metadata", "pagetitle=Beyond Vision - Decision-Making Forensics", "-o", str(OUT / f"{NAME}.html")], check=True)
    print(f"wrote docs/abstract/{NAME}.docx and .html ({len(text.split())} whitespace-separated tokens in the source)")
    if CHROME.exists():
        with tempfile.TemporaryDirectory() as profile:
            subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                            f"--print-to-pdf={OUT / (NAME + '.pdf')}", (OUT / f"{NAME}.html").as_uri()],
                           check=True, capture_output=True, timeout=120)
        pages = len(re.findall(rb"/Type\s*/Page[^s]", (OUT / f"{NAME}.pdf").read_bytes()))
        print(f"wrote docs/abstract/{NAME}.pdf: {pages} page(s), A4")
    else:
        print("Google Chrome not found: no PDF written; print the .html or export from Google Docs instead")


if __name__ == "__main__":
    main()
