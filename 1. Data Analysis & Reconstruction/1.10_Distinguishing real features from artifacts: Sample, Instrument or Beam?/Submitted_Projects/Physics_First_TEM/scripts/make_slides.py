"""Video slides (HTML + PDF) and the summary PDF.

    python scripts/make_slides.py
      -> docs/video/slides.html (animated GIF on slide 1), docs/video/slides.pdf (16:9, one slide per page),
         docs/summary.pdf (A4), with page counts checked.
PDFs are printed with headless Microsoft Edge (or Chrome).
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import markdown
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "video"
AUTHORS = ("Jesús Ortiz Perona, Jorge Reig Calatayud, Carmen Vidal Amorós, Luis Álvarez Mira, Miguel Baeza Sánchez, "
           "José Francisco Cánovas Cerezo")
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
REPO = "github.com/Jesus-OP/tem-sample-instrument-beam"

CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', 'DejaVu Sans', sans-serif; color: #191919; background: #fff; }
.slide { width: 13.333in; height: 7.5in; padding: 0.45in 0.6in; page-break-after: always; display: flex;
         flex-direction: column; overflow: hidden; }
h1 { font-size: 40pt; margin: 0 0 0.1in 0; font-weight: 600; letter-spacing: -0.5px; }
h2 { font-size: 27pt; margin: 0 0 0.12in 0; font-weight: 600; }
.sub { font-size: 16pt; color: #666; margin: 0 0 0.15in 0; }
.fig { flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }
.fig img { max-width: 100%; max-height: 5.75in; object-fit: contain; }
.row .fig img { max-height: 6.0in; max-width: 8.4in; }
.row { overflow: hidden; }
.foot { font-size: 11pt; color: #666; margin-top: 0.08in; }
.row { display: flex; gap: 0.35in; flex: 1; min-height: 0; align-items: center; }
.big { font-size: 64pt; font-weight: 700; color: #257de0; line-height: 1; }
.num { font-size: 18pt; margin: 0.06in 0; }
pre { font-family: Consolas, monospace; font-size: 16pt; line-height: 1.45; background: #f5f7fa; padding: 0.15in 0.2in; border-radius: 6px;
      white-space: pre-wrap; margin: 0; }
.tag { color: #257de0; font-weight: 600; }
ul { font-size: 19pt; line-height: 1.45; margin: 0.1in 0; padding-left: 0.35in; }
"""


def slide(inner: str) -> str:
    return f'<section class="slide">{inner}</section>'


def trace_block() -> str:
    r = json.loads((ROOT / "results/agent_traces/claude-sonnet-5-5_medium_v2sim_r2_sim/case-011.json").read_text(encoding="utf8"))
    lines = []
    for t in r["trace"]:
        if "tool" not in t:
            continue
        if t["tool"] == "simulate_hypothesis":
            mm = [v for k, v in t["output"].items() if k.startswith("mismatch")][0]
            i = t["input"]
            lines.append(f'<span class="tag">simulate_hypothesis</span>({i["hypothesis"]}, onset {i.get("onset")}, '
                         f'magnitude {i.get("magnitude")})  →  mismatch {mm[0]:.2f} / {mm[1]:.2f}')
        else:
            lines.append(f'<span class="tag">{t["tool"]}</span>()')
    v = r["verdict"]
    lines.append(f'\nsubmit_verdict: <b>{v["label"]}</b>, {v["artifact_kind"]}, onset {v["onset_frame"]}, '
                 f'confidence {v["confidence"]}')
    return "<pre>" + "\n".join(lines) + "</pre>"


def page(slides: list[str]) -> str:
    return f'<!doctype html><html><head><meta charset="utf-8"><title>Slides</title><style>{CSS}</style></head><body>{"".join(slides)}</body></html>'


def title_slide(src: str) -> str:
    return (
        slide(f'<h1>Sample, instrument or beam?</h1><div class="sub">Five TEM frames, 2 s apart: what changed, and why? '
              f'· MicHackathon 3, challenge 1.10</div><div class="fig"><img src="{src}" style="max-height:4.8in"></div>'
              f'<div class="foot">Team MicroSapiens: {AUTHORS}</div>'))


def build_html(anim: bool) -> str:
    F = "../../figures/"
    slides = [
        title_slide(F + ("series_animation.gif" if anim else "series_still.png")),
        slide(f'<h2>Voltage and dose already identify the beam cases</h2>'
              f'<div class="sub">With the specimen name: 10 of 10 labelled beam cases, no false alarm, no pixel read.</div>'
              f'<div class="fig"><img src="{F}metadata_beam.png"></div>'),
        slide(f'<h2>Decide like a microscopist</h2><div class="sub">Six checks; every answer carries its reason.</div>'
              f'<div class="fig"><img src="{F}decision_moves.png"></div>'),
        slide(f'<h2>Undo the stage move, then a Poisson null test</h2>'
              f'<div class="sub">Limits: 99% quantiles of 7,000 simulated series.</div>'
              f'<div class="fig"><img src="{F}chi2_per_step.png"></div>'),
        slide(f'<h2>Results on the 30 labelled cases</h2><div class="row">'
              f'<div style="flex:0 0 3.3in"><div class="big">89.0</div><div class="num">physics-first rules (submitted)</div>'
              f'<div class="num" style="color:#666">51.2 public baseline<br>69.6 same rules without the dose principle'
              f'</div><div class="num" style="margin-top:0.25in"><b>16 of 20</b> on sample vs instrument,<br>where the images decide</div></div>'
              f'<div class="fig"><img src="{F}scoreboard_video.png"></div></div>'),
        slide(f'<h2>A Claude agent with the same tools, and the simulator</h2>'
              f'<div class="sub">86.9 vs 89.0: indistinguishable on 30 cases. Same measurements and dose rule, plus a reason in words.</div>'
              f'<div class="row"><div style="flex:1">{trace_block()}</div></div>'
              f'<div class="foot">Dev case-011 (unlogged drift, missed by the rules). Simulations help here, but only 49% of the time overall.</div>'),
        slide(f'<h2>Distillation: trained on simulation only</h2>'
              f'<div class="sub">Student 82, teacher 72: three cases gained, one lost. Promising, not proven.</div>'
              f'<div class="fig"><img src="{F}distillation.png"></div>'),
        slide(f'<h2>Honest limits, open science</h2><ul>'
              f'<li>30 labelled cases: ±15-point intervals, and the dose principle came after seeing errors on them</li><li>Known weak spot: some unchanged crystals are called instrument; we expect less than 89 on the test</li>'
              f''
              f'<li>Pre-registration, traces, code and two issues for the organizers are public</li></ul>'
              f'<div class="fig"><div class="big" style="font-size:30pt">{REPO}</div></div>'),
    ]
    return page(slides)


SUMMARY_CSS = """
@page { size: A4; margin: 1.5cm 1.6cm; }
body { font-family: 'Segoe UI', 'DejaVu Sans', sans-serif; font-size: 10.5pt; line-height: 1.3; color: #191919; }
img { display: block; width: 74%; margin: 4pt auto; }
h1 { font-size: 15pt; margin: 0 0 4pt 0; } h2 { font-size: 11.5pt; margin: 9pt 0 3pt 0; color: #257de0; }
p, li { margin: 2pt 0; } ul, ol { margin: 2pt 0; padding-left: 16pt; }
table { border-collapse: collapse; margin: 4pt 0; font-size: 10pt; } td, th { border-bottom: 1px solid #ddd; padding: 2pt 8pt; text-align: left; }
a { color: #257de0; text-decoration: none; }
"""


def browser() -> str:
    for b in BROWSERS:
        if Path(b).exists():
            return b
    raise SystemExit("no Edge/Chrome found")


def print_pdf(src: Path, dst: Path):
    subprocess.run([browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={dst}",
                    src.resolve().as_uri()], check=True, capture_output=True, timeout=120)
    return len(PdfReader(str(dst)).pages)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "slides.html").write_text(build_html(True), encoding="utf8")
    tmp = OUT / "_slides_print.html"
    tmp.write_text(build_html(False), encoding="utf8")
    n = print_pdf(tmp, OUT / "slides.pdf")
    tmp.unlink()
    print("slides.pdf pages:", n)
    md = (ROOT / "docs" / "summary.md").read_text(encoding="utf8")
    body = markdown.markdown(md, extensions=["tables"])
    sh = ROOT / "docs" / "_summary_print.html"
    sh.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{SUMMARY_CSS}</style></head><body>{body}</body></html>', encoding="utf8")
    n = print_pdf(sh, ROOT / "docs" / "summary.pdf")
    sh.unlink()
    print("summary.pdf pages:", n)
    if n > 2:
        sys.exit("summary.pdf is longer than 2 pages")


if __name__ == "__main__":
    main()
