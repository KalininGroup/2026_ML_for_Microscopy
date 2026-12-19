"""Build the ~2 min submission video: slides + English narration + subtitles.

Slides are HTML rendered by headless Chrome; the voice is Microsoft Edge TTS
(``uvx edge-tts``, needs network); ffmpeg assembles the MP4 and burns nothing:
subtitles ship as a separate .srt and as a soft track in the MP4.

Usage (from automatic_alignment/):
    python submissions/titan-l1/video/build_video.py
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
BUILD = HERE / "build"
VOICE = "en-US-AndrewNeural"
RATE = "+4%"
NAME = "tilcayos-titan-column-L1"

CSS = """
body { margin:0; width:1920px; height:1080px; font-family:'DejaVu Sans',Arial,sans-serif;
       background:#ffffff; color:#14202e; overflow:hidden; }
.bar { height:14px; background:linear-gradient(90deg,#1f5fa8,#e07b20); }
.wrap { padding:56px 96px 0 96px; }
h1 { font-size:62px; margin:0 0 18px 0; color:#1f5fa8; line-height:1.1; }
h2 { font-size:34px; margin:0 0 26px 0; color:#555; font-weight:normal; }
ul { font-size:36px; line-height:1.45; margin:0; padding-left:44px; }
li { margin-bottom:12px; }
b { color:#c0392b; }
.row { display:flex; gap:56px; align-items:center; }
.row > div { flex:1; }
img { max-width:100%; }
.foot { position:absolute; bottom:26px; left:96px; right:96px; font-size:24px; color:#777;
        display:flex; justify-content:space-between; }
.big { font-size:120px; font-weight:bold; color:#1f5fa8; }
.chip { display:inline-block; padding:8px 22px; border-radius:30px; background:#eef3fa;
        font-size:30px; margin:6px 8px 6px 0; }
"""

SLIDES = [
    {
        "html": """
<h1 style="font-size:66px;margin-top:120px">Reverse-engineering a Titan TEM column<br>from 37 images</h1>
<h2 style="font-size:40px">Challenge 2.4 · Titan column, level 1 · 18 hidden parameters</h2>
<div><span class="chip">4 projection lenses: position · field width · gain</span>
<span class="chip">2 image deflectors: position · gain · rotation</span></div>
<p style="font-size:44px;margin-top:60px;margin-bottom:14px">Team <b style="color:#1f5fa8">Tilcayos</b> · ML in Microscopy Hackathon 3</p>
<p style="font-size:27px;color:#444;line-height:1.45;margin:0">Diego Hernan Loza Fernandez · Félix Ugarte Cejas · José Omar Arzabe Maure ·
José Luis Fernández Miranda<br>Laura Andrea Nina Peñaloza · Nancy Ninoska Tapias Pozo · Oscar Contreras Carrasco ·
Sergio Cespedes Montaño</p>
""",
        "text": "Team Tilcayos, Challenge 2.4: the Titan column, level one. "
                "A Titan TEM column hides the true position, field width and strength "
                "of four projection lenses and two image deflectors: eighteen numbers. "
                "We may only move one element at a time and photograph a 463 nanometre grating.",
    },
    {
        "html": """
<h1>Five physical observables per image</h1>
<img src="FIG/fig_images.png" style="width:1500px;display:block;margin:0 auto 20px auto">
<ul>
<li>beam centre · magnification (grating period) · disc radius · grating rotation</li>
<li>Organisers' design: <b>37 settings = 37 of 3000 acquisitions</b>; Fisher: all 18 identifiable</li>
</ul>
""",
        "text": "From each image we extract five physical observables: the beam centre, "
                "the magnification from the grating period, the radius of the illuminated disc, "
                "and the grating rotation. We use the organisers' design of 37 settings, "
                "only 37 of 3000 acquisitions. Its Fisher information says all eighteen "
                "parameters are identifiable in principle.",
    },
    {
        "html": """
<h1>Physics model, no black box</h1>
<ul style="font-size:40px">
<li>Calibrate the bias of our <b>own image analysis</b> on images simulated by the public model</li>
<li>Fit the public column model (Gauss-Newton, prior box ±2.5σ)</li>
<li><b>4 fits</b> that differ only in blind choices → component-wise <b>median</b></li>
<li><b>Shrink</b> towards the design: the model fit overshoots</li>
<li>Claimed uncertainty: 0.5 prior σ · <b>no hidden truth</b> ever used in inference</li>
</ul>
""",
        "text": "The method is a physics model, not a black box. We calibrate the bias "
                "of our own image analysis on simulated images, fit the public column model, "
                "run four fits that differ only in blind choices, and take the median. "
                "Then we shrink it towards the design, because the model fit overshoots. "
                "The hidden truth is never used.",
    },
    {
        "html": """
<h1>The answer is in the data — one image blocks the way</h1>
<div class="row"><div style="flex:1.1"><img src="FIG/fig_barrier.png"></div>
<div><ul style="font-size:36px">
<li>Truth has <b>lower cost</b> than our estimate (114 vs 229)</li>
<li>Along the path the cost rises <b>54×</b></li>
<li><b>82 %</b> from one image: projector 2 = 1.10, grating period 2.9 px</li>
<li>Delete it: projector 2 is lost. Keep it: the ridge stays.</li>
</ul></div></div>
""",
        "text": "Our key finding: the data contain the answer. The hidden truth has a lower "
                "cost than our estimate, but along the path between them the cost rises "
                "fifty-four times, and eighty-two percent of that comes from a single image: "
                "projector two at 1.1, where the grating period is under three pixels. "
                "Deleting it loses projector two; keeping it creates the ridge.",
    },
    {
        "html": """
<h1>Results: same frozen protocol, three practice seeds</h1>
<div class="row"><div style="flex:1.2"><img src="FIG/fig_results.png"></div>
<div><ul style="font-size:36px">
<li>Seed 3: <b>0.578</b> (official scorer), nominal 0.414</li>
<li>Seeds 777 and 5: <b>below</b> the nominal</li>
<li>Mean 0.461 vs 0.427: <b>not significant</b></li>
<li>Without shrinkage: worse than doing nothing</li>
</ul></div></div>
""",
        "text": "Results, with the same frozen protocol on three practice seeds. "
                "Seed three scores 0.578 with the official scorer, against 0.414 for the "
                "design. But on seeds 777 and 5 we stay below the design. The mean, 0.46 "
                "against 0.43, is not significant, and we say so. Without shrinkage the "
                "method would be worse than doing nothing.",
    },
    {
        "html": """
<h1>Identifiability, robustness, next step</h1>
<div class="row" style="align-items:flex-start"><div style="flex:1.5">
<ul style="font-size:36px">
<li>Lenses: <b>well</b> · deflector position and gain: <b>coarse</b><br>
<span style="font-size:28px;color:#555">a deflector shifts the beam by gain × lever arm</span></li>
<li>Every rule passed a multi-seed gate; 5 ideas rejected; 2 own bugs found and fixed</li>
<li>Next: lens excitation ladders, deflector steps with the specimen out</li>
</ul>
<p style="font-size:38px;margin-top:40px;color:#1f5fa8">github.com/fznumber/automatic_alignment</p>
</div><div style="flex:1"><img src="FIG/fig_errors.png" style="height:760px"></div></div>
""",
        "text": "Our identifiability map: the lenses are well determined, but deflector "
                "position and gain only coarsely, because a deflector shifts the beam by gain "
                "times lever arm. Every rule had to pass a multi-seed test. Next, lens "
                "excitation ladders and deflector steps with the specimen out would break "
                "these degeneracies. Code, tests and provenance are open on GitHub.",
    },
]


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def duration(path: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", str(path)]).strip())


def stamp(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    segments, cues, t0 = [], [], 0.0
    for i, slide in enumerate(SLIDES, 1):
        html = BUILD / f"slide{i}.html"
        body = slide["html"].replace("FIG/", FIG.as_uri() + "/")
        html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}"
                        f"</style></head><body><div class='bar'></div><div class='wrap'>"
                        f"{body}</div><div class='foot'><span>Tilcayos · Challenge 2.4 "
                        f"Titan column L1</span><span>{i}/{len(SLIDES)}</span></div>"
                        f"</body></html>")
        png = BUILD / f"slide{i}.png"
        run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars",
             "--window-size=1920,1080", f"--screenshot={png}", html.as_uri()])
        mp3 = BUILD / f"voice{i}.mp3"
        run(["uvx", "edge-tts", "--voice", VOICE, f"--rate={RATE}",
             "--text", slide["text"], "--write-media", str(mp3)])
        seconds = duration(mp3) + 0.6
        seg = BUILD / f"seg{i}.mp4"
        run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-i", str(mp3),
             "-af", "apad=pad_dur=0.6", "-t", f"{seconds:.3f}",
             "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "30",
             "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(seg)])
        segments.append(seg)

        sentences = [s for s in re.split(r"(?<=[.:;])\s+", slide["text"]) if s]
        total = sum(len(s) for s in sentences)
        speech = seconds - 0.6
        t = t0
        for s in sentences:
            dt = speech * len(s) / total
            cues.append((t, t + dt, s))
            t += dt
        t0 += seconds

    listing = BUILD / "concat.txt"
    listing.write_text("".join(f"file '{s}'\n" for s in segments))
    srt = HERE / f"{NAME}.srt"
    srt.write_text("".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text}\n\n"
                           for n, (a, b, text) in enumerate(cues, 1)))
    plain = BUILD / "plain.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", str(plain)])
    out = HERE / f"{NAME}.mp4"
    run(["ffmpeg", "-y", "-i", str(plain), "-i", str(srt), "-map", "0", "-map", "1",
         "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", str(out)])
    (HERE / "script.md").write_text(
        "# Video narration (English)\n\n" + "\n\n".join(
            f"**Slide {i}.** {s['text']}" for i, s in enumerate(SLIDES, 1)) + "\n")
    print(json.dumps({"video": str(out), "seconds": round(duration(out), 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
