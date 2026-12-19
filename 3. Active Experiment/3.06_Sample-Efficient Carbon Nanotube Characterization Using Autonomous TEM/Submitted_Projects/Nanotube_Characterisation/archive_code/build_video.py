"""Build the ~2-minute submission video: output/CNT_3_6_video.mp4.

One slide per figure (14 figures plus a title and a closing slide), each with a
short on-screen message and a voice-over made with the macOS `say` command.
Requires macOS (for `say`) and the imageio-ffmpeg package (bundled ffmpeg).
"""
from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "output" / "visualisations"
OUT = ROOT / "output" / "CNT_3_6_video.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H = 1920, 1080
GREEN = (42, 90, 58)
INK = (30, 30, 30)
GREY = (110, 110, 110)
PALE = (238, 244, 239)
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
BOLD = str(FONT_DIR / "Arial Bold.ttf")
REG = str(FONT_DIR / "Arial Unicode.ttf")
VOICE, RATE = "Samantha", 192
PAUSE_S = 0.45

SLIDES = [
    dict(title="Autonomous TEM characterisation of carbon nanotubes",
         caption="Microscopy Hackathon 3 \u00b7 Challenge 3.6\nDinesh Krishnakumar \u00b7 Sritej Kumbar \u00b7 TU Darmstadt",
         say="Autonomous T E M characterisation of carbon nanotubes, challenge 3 point 6. "
             "By Dinesh Krishnakumar and Sritej Kumbar, TU Darmstadt."),
    dict(title="1. The data: diameter follows the catalyst", image="method_01_specimen_rule.png",
         caption="Main diameter = 0.85 \u00d7 catalyst size in all 58 specimens. "
                 "18 of 25 evaluation runs are hotter than any training run.",
         say="First, the data. In all 58 specimens, the main tube diameter is 0.85 times the catalyst size. "
             "But most evaluation runs were grown hotter than any training run."),
    dict(title="2. The agent: survey, zoom, measure", image="method_03_survey_target.png",
         caption="Survey at 3.3 nm/pixel \u2192 zoom on a target \u2192 diameter = spacing of the two wall dips.",
         say="Our agent surveys at low magnification, zooms onto a candidate tube, "
             "and measures the gap between its two dark walls."),
    dict(title="3. Every detection gets a confidence score", image="08_tube_detections.png",
         caption="76 detections, 37 used. Confidence rises with the visible length of the tube.",
         say="Every detection gets a confidence score. Short glimpses of a tube are usually rejected; "
             "long, clear segments are trusted."),
    dict(title="4. Tube lengths from survey frames", image="rec_05_length.png",
         caption="Orange: the tube runs off the frame, so its length is only a lower bound.",
         say="Survey frames also give tube lengths. Most traced segments are under one hundred nanometres, "
             "and some run off the edge of the frame."),
    dict(title="5. First result: imaging helped a weak prior", image="01_wasserstein_vs_time.png",
         caption="Original prior, one seed: error 1.70 \u2192 1.50 nm with active imaging. The fixed grid barely moves.",
         say="With our original prior, active imaging cut the mean error from 1.70 to 1.50 nanometres "
             "within about twenty seconds."),
    dict(title="6. More accurate and cheaper than a fixed grid", image="03_policy_summary.png",
         caption="Active imaging: 1.50 nm in 20.9 s. Fixed grid: 1.70 nm in 36.8 s.",
         say="It also beat a fixed grid of zoomed-in fields, while using forty three percent less instrument time."),
    dict(title="7. The gain came from a few wide-tube specimens", image="02_per_specimen_w1.png",
         caption="Large improvements on S15, S24 and S9; most specimens are unchanged.",
         say="Most of that gain came from a few specimens with wide tubes, such as specimens 15 and 24."),
    dict(title="8. Measured tubes pulled the estimate upward", image="04_diameter_distributions_examples.png",
         caption="Solid: after imaging. Dashed: old prior. Measured wide tubes raise the upper part of the distribution.",
         say="In those specimens, the measured tubes pulled the estimate towards larger diameters, "
             "which the old prior had underestimated."),
    dict(title="9. A better prior from the catalyst rule", image="rec_01_prior_comparison.png",
         caption="New mixture prior: 0.44 nm against 1.70 nm for the old prior, before taking a single frame.",
         say="Then we rebuilt the prior around the catalyst rule. At zero instrument time, "
             "the error fell from 1.70 to 0.44 nanometres."),
    dict(title="10. What the reactor log cannot predict", image="method_02_prior_cases.png",
         caption="Left: near-perfect. Middle: hidden thick population. Right: spread too wide. Shaded gap = error.",
         say="The remaining error comes from hidden second populations and unusual spreads, "
             "which nothing in the reactor log predicts."),
    dict(title="11. The detector misses most tubes", image="rec_04_detector_recall.png",
         caption="Recall 12.2% overall (78 of 641 tubes): 6% for 4\u20136 nm tubes, 21% above 6 nm.",
         say="Checked against simulator truth, the detector finds only twelve percent of the tubes in view, "
             "and mid-sized tubes least often."),
    dict(title="12. \u2026and reads them too narrow", image="rec_04_width_bias.png",
         caption="Median width error from \u22120.20 nm (under 2 nm) to \u22121.38 nm (over 6 nm). A fitted correction is applied.",
         say="It also reads widths too small, by up to 1.4 nanometres for wide tubes. We correct for this by diameter."),
    dict(title="13. Headline: with a strong prior, imaging adds no significant gain", image="rec_06_multiseed.png",
         caption="3 seeds \u00d7 25 specimens. Bayesian update 0.417 vs prior 0.437 nm (95% CI of the difference "
                 "\u22120.074 to +0.025). Blended update is worse: 0.470 nm.",
         say="The headline. Across three seeds, imaging with a Bayesian update scores 0.42, against 0.44 for the "
             "prior alone. That difference is not significant."),
    dict(title="14. Next step: correct for what the detector misses", image="09_physics_benchmark.png",
         caption="Same detections, re-weighted by detection probability: 1.500 \u2192 1.444 nm "
                 "(old prior; CI includes zero).",
         say="Our most promising next step is correcting for the tubes the detector misses. Offline, it lowered "
             "the error from 1.50 to 1.44, though not yet significantly."),
    dict(title="Takeaway",
         caption="Read the reactor log before you image: it alone gives 0.44 nm.\n"
                 "Imaging needs a better detector before it can add value.\n"
                 "github.com/sqldinosaur/3.6_ML4M_TEM_CNT",
         say="Bottom line: read the reactor log before you image. To add value, imaging needs a better detector. "
             "The code, report and data are on GitHub."),
]


def wrap(draw, text, font, width):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if draw.textlength(trial, font=font) <= width:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def render(slide, idx, n_figs, path):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title_font = ImageFont.truetype(BOLD, 50)
    cap_font = ImageFont.truetype(REG, 38)
    small = ImageFont.truetype(REG, 24)

    if "image" not in slide:  # title or closing slide
        d.rectangle([0, 0, W, H], fill=GREEN)
        big = ImageFont.truetype(BOLD, 76 if idx == 0 else 90)
        y = 330
        for line in wrap(d, slide["title"], big, 1600):
            d.text((W / 2, y), line, font=big, fill="white", anchor="mm")
            y += 100
        y += 40
        body = ImageFont.truetype(REG, 46)
        for line in wrap(d, slide["caption"], body, 1650):
            d.text((W / 2, y), line, font=body, fill=(225, 238, 228), anchor="mm")
            y += 68
        img.save(path)
        return

    d.rectangle([0, 0, W, 112], fill=GREEN)
    d.text((60, 56), slide["title"], font=title_font, fill="white", anchor="lm")
    d.text((W - 60, 56), f"{idx} / {n_figs}", font=small, fill=(210, 230, 215), anchor="rm")

    fig = Image.open(VIS / slide["image"]).convert("RGB")
    box_w, box_h, top = 1820, 690, 132
    scale = min(box_w / fig.width, box_h / fig.height)
    fig = fig.resize((int(fig.width * scale), int(fig.height * scale)), Image.LANCZOS)
    img.paste(fig, ((W - fig.width) // 2, top + (box_h - fig.height) // 2))

    lines = wrap(d, slide["caption"], cap_font, 1740)
    cap_top = 845
    d.rectangle([40, cap_top, W - 40, H - 40], fill=PALE, outline=GREEN, width=3)
    y = cap_top + (H - 40 - cap_top) / 2 - (len(lines) - 1) * 26
    for line in lines:
        d.text((W / 2, y), line, font=cap_font, fill=INK, anchor="mm")
        y += 52
    img.save(path)


def run(*args):
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    n_figs = sum("image" in s for s in SLIDES)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts, total = [], 0.0
        for i, slide in enumerate(SLIDES):
            png, aiff, wav, mp4 = (tmp / f"s{i:02d}{ext}" for ext in (".png", ".aiff", ".wav", ".mp4"))
            render(slide, i, n_figs, png)
            run("say", "-v", VOICE, "-r", str(RATE), "-o", str(aiff), slide["say"])
            run(FFMPEG, "-y", "-i", str(aiff), "-af", f"apad=pad_dur={PAUSE_S}", "-ar", "44100", "-ac", "1", str(wav))
            with wave.open(str(wav)) as w:
                dur = w.getnframes() / w.getframerate()
            total += dur
            run(FFMPEG, "-y", "-loop", "1", "-framerate", "25", "-i", str(png), "-i", str(wav),
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "25",
                "-c:a", "aac", "-b:a", "160k", "-t", f"{dur:.3f}", str(mp4))
            parts.append(mp4)
            print(f"slide {i:2d}  {dur:5.1f} s  {slide['title']}")
            (ROOT / "output" / "video_frames").mkdir(exist_ok=True)
            Image.open(png).save(ROOT / "output" / "video_frames" / f"slide_{i:02d}.png")
        listing = tmp / "parts.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        run(FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
            "-movflags", "+faststart", str(OUT))
    print(f"total {total:.1f} s -> {OUT}")


if __name__ == "__main__":
    main()
