"""One labelled region at 9.2 mW from each published movie (frames 76-80, 19-20 s of playback).
Reads the frame map to confirm the frame is a 9.2 mW frame; extracts frame 78 with ffmpeg; measures the
scale bar from the image; marks a region of layered fringes and estimates its fringe spacing by FFT;
prints the model temperature range next to it (a prediction, not a measurement)."""
import csv
import glob
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
MOVIES = {  # movie id: (glob for the mp4 in uploads or ./data, scale-bar label nm, region box x0,y0,x1,y1, label)
    "S1": ("*nn1c00571_si_002*.mp4", 5.0, (420, 190, 600, 290), "Region A: edge-on layers"),
    "S2": ("*nn1c00571_si_003*.mp4", 10.0, (440, 80, 676, 230), "Region B: lattice fringes"),
}
FRAME = 78


def find_movie(pattern):
    for base in (HERE / "data", Path("/mnt/user-data/uploads")):
        hit = sorted(glob.glob(str(base / pattern)))
        if hit:
            return hit[0]
    return None


def bar_nm_per_px(im, nm):
    g = np.asarray(im.convert("L"))
    best = 0
    for y in range(g.shape[0] - 70, g.shape[0] - 5):
        row = g[y, :260] >= 250
        run = mx = 0
        for v in row:
            run = run + 1 if v else 0
            mx = max(mx, run)
        best = max(best, mx)
    return nm / best, best


def fringe_spacing(im, box, nm_px):
    x0, y0, x1, y1 = box
    p = np.asarray(im.convert("L"), float)[y0:y1, x0:x1]
    p = p - p.mean()
    w = np.hanning(p.shape[0])[:, None] * np.hanning(p.shape[1])[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2(p * w, s=(512, 512)))) ** 2
    fr = np.fft.fftshift(np.fft.fftfreq(512))
    fy, fx = np.meshgrid(fr, fr, indexing="ij")
    d = 1 / np.maximum(np.hypot(fx, fy) / nm_px, 1e-9)
    mask = (d > 0.4) & (d < 1.6)
    return float(d.flat[np.argmax(np.where(mask, F, 0))])


def make(res):
    import json as _json
    if not (OUT / "fem_results.json").exists():
        print("fem_results.json missing: run fem_study.py first (or run_all.py); skipping movie panels")
        return
    fem = _json.load(open(OUT / "fem_results.json"))["mc"]["both"]
    fem_q = {"S1": fem["graphene_mean"], "S2": fem["mose2_10ms_mean"]}   # hole-mean rise above 298 K at 9.2 mW, 10 ms
    rows = list(csv.DictReader(open(HERE / "data" / "movie-frame-pulse-map.csv")))
    cases = {c["name"][:2]: c for c in res["cases"]}
    panels, info = [], {}
    font = ImageFont.load_default(size=22)
    for mid, (pat, bar_nm, box, label) in MOVIES.items():
        r = next(x for x in rows if x["movie_id"] == mid and int(x["frame_index_0_based"]) == FRAME)
        assert float(r["power_label_mW"]) == 9.2, "frame is not a 9.2 mW frame"
        mp4 = find_movie(pat)
        if mp4 is None:
            print(f"movie {mid} not found, skipping")
            continue
        tmp = OUT / f"_frame_{mid}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", f"select=eq(n\\,{FRAME})",
                        "-vframes", "1", str(tmp)], check=True)
        im = Image.open(tmp).convert("RGB")
        s, barpx = bar_nm_per_px(im, bar_nm)
        d = fringe_spacing(im, box, s)
        c = cases[mid]
        dr = ImageDraw.Draw(im)
        dr.rectangle(box, outline=(255, 210, 0), width=4)
        lx = min(box[0], 678 - 270)
        dr.rectangle((lx, box[3] + 4, lx + 270, box[3] + 32), fill=(0, 0, 0))
        dr.text((lx + 6, box[3] + 6), label, fill=(255, 210, 0), font=font)
        q = fem_q[mid]
        strip = Image.new("RGB", (678, 120), (0, 0, 0))
        sd = ImageDraw.Draw(strip)
        sd.text((10, 6), f"Movie {mid}, frame {FRAME} (t = {float(r['playback_time_s']):.2f} s), {bar_nm:.0f} nm scale bar", fill=(255, 255, 255), font=font)
        sd.text((10, 34), f"9.2 mW, 10 ms | fringe spacing in box ~{d:.2f} nm (FFT)", fill=(255, 210, 0), font=font)
        sd.text((10, 62), f"FEM prediction: {298+q['p50']:.0f} K ({298+q['p05']:.0f}-{298+q['p95']:.0f} K), end of pulse", fill=(255, 210, 0), font=font)
        sd.text((10, 90), f"lumped model: {c['range_K']['p05']:.0f}-{c['range_K']['p95']:.0f} K (not a measurement)", fill=(200, 200, 200), font=font)
        full = Image.new("RGB", (678, 678 + 120))
        full.paste(im, (0, 0)); full.paste(strip, (0, 678))
        im = full
        panels.append(im)
        info[mid] = dict(frame=FRAME, playback_s=float(r["playback_time_s"]), nm_per_px=s, scale_bar_px=barpx,
                         box=box, fringe_spacing_nm=d, model_range_K=[c["range_K"]["p05"], c["range_K"]["p95"]],
                         fem_median_K=298 + q["p50"], fem_range_K=[298 + q["p05"], 298 + q["p95"]])
        tmp.unlink()
    if panels:
        sheet = Image.new("RGB", (678 * len(panels) + 20 * (len(panels) - 1), 798), "white")
        for i, p in enumerate(panels):
            sheet.paste(p, (i * 698, 0))
        sheet.save(OUT / "movie_regions_9p2mW.png")
    import json
    json.dump(info, open(OUT / "movie_regions.json", "w"), indent=1)
