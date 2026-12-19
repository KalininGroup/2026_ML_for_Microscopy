"""Silent animation of a replay run of the closed loop (python -m ours.loop), for the 2-minute video.

    .venv/Scripts/python.exe -I scripts/make_loop_video.py      # CPU, about a minute; writes results/loop/

Three fields go through ours.loop.run_session with the replay microscope and the cached maps, exactly as
`python -m ours.loop --from-cache` runs them: a held-out field the three trainings agree on at the fast scan,
a held-out field that needs the slow scan, and the first field of the other microscopes (in file order) on
which the loop gives no answer. The totals on the last card come from the loop's own replay of the 12 held-out
fields. Every number shown is read from those runs; none is typed in. Labels, reference fractions and errors
are never read here: the no-answer field shows only its images and the trainings' readings.

Writes results/loop/loop_replay.mp4 (1920 x 1080, 25 frames/s, MPEG-4 Part 2 through OpenCV, no sound) and
three stills: loop_still_1_accept.png, loop_still_2_slow_scan.png, loop_still_3_no_answer.png.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ours import agreement, loop  # noqa: E402

OUT = ROOT / "results" / "loop"
W, H, FPS = 1920, 1080, 25
ACCEPT_AT_ONCE = "Q980_0h_WC_Detail_Vilella"
NEEDS_SLOW = "Q980_9h_AC_Detail_Nital"
MAX_BYTES = 10 * 1024 * 1024
GOP = 50  # a key frame every 2 s: the default (12) makes the file about twice as large

PAGE, SURFACE, INK, INK2, RULE = "#f6f6f4", "#ffffff", "#191919", "#5f5f5f", "#d9d9d6"
BLUE, ORANGE, VERMILION, GREY = "#0072B2", "#B26A00", "#D55E00", "#9A9A9A"
SEED_COLOURS = ("#0072B2", "#E69F00", "#009E73")
FONTS = Path(__import__("matplotlib").__file__).parent / "mpl-data" / "fonts" / "ttf"
_font_cache = {}


def font(size: int, bold: bool = False, mono: bool = False):
    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    key = (name, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(FONTS / name), size)
    return _font_cache[key]


# ------------------------------------------------------------------ the runs


class Recording:
    """A microscope wrapper that keeps every scan the loop takes (for the frames)."""

    def __init__(self, scope):
        self.scope, self.scans = scope, {}

    def beam(self, field, view):
        return self.scope.beam(field, view)

    def acquire(self, field, view):
        scan = self.scope.acquire(field, view)
        self.scans[(field, view)] = scan
        return scan


def session(fields: dict, names, args, scope=None):
    scope = scope or loop.ReplayScope(fields)
    read = loop.CachedMaps(fields, args.data, args.cache_root, args.other_cache)
    return loop.run_session(scope, read, names, fold_of=lambda f: fields[f].fold, say=lambda line: None), scope


def runs(args):
    heldout = loop.heldout_fields(args.data)
    other = loop.other_sem_fields(args.manifest, args.other_images)
    all12, _ = session(heldout, list(heldout), args)
    other_run, _ = session(other, list(other), args)
    no_answer = next(r["field"] for r in other_run["fields"] if r["decision"] == "no answer")
    fields = {**heldout, **other}
    rec = Recording(loop.ReplayScope(fields))
    three, _ = session(fields, [ACCEPT_AT_ONCE, NEEDS_SLOW, no_answer], args, scope=rec)
    kinds = [(r["decision"], r["slow_scan"]) for r in three["fields"]]
    if kinds != [("accept", False), ("accept", True), ("no answer", True)]:
        raise SystemExit(f"the three fields did not take the three paths: {kinds}")
    return three, rec.scans, fields, all12


# ------------------------------------------------------------------ drawing


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def text(d, xy, s, size, fill=INK, bold=False, anchor="la", mono=False):
    d.text(xy, s, font=font(size, bold, mono), fill=fill, anchor=anchor)


def text_width(s, size, bold=False) -> float:
    return font(size, bold).getlength(s)


def fitted(s, size, max_px, bold=False) -> int:
    """The largest size up to size at which s fits in max_px."""
    while size > 12 and text_width(s, size, bold) > max_px:
        size -= 1
    return size


def sem_tile(image, side: int) -> Image.Image:
    a = np.asarray(image)
    if a.dtype != np.uint8:
        a = (a / max(1, int(a.max())) * 255).astype(np.uint8)
    small = cv2.resize(a, (side, side), interpolation=cv2.INTER_AREA)
    return Image.fromarray(small).convert("RGB")


def marker(d, x, y, k, r=13):
    c = SEED_COLOURS[k]
    if k == 0:
        d.ellipse((x - r, y - r, x + r, y + r), fill=c, outline=SURFACE, width=2)
    elif k == 1:
        d.rectangle((x - r, y - r, x + r, y + r), fill=c, outline=SURFACE, width=2)
    else:
        d.polygon([(x, y - r - 2), (x - r - 1, y + r - 1), (x + r + 1, y + r - 1)], fill=c, outline=SURFACE)


def readings_block(d, x, y, title, values, tau, alpha_vals, alpha_verdict, verdict_words):
    """Title, the three readings with their markers, a strip (markers on a pp scale, the spread bracket
    and a bar as long as the limit) and the verdict."""
    text(d, (x, y), title, 31, bold=True)
    if alpha_vals <= 0:
        return
    vals = [100 * float(v) for v in values]
    cx = x
    for k, v in enumerate(vals):
        marker(d, cx + 14, y + 74, k, 12)
        text(d, (cx + 36, y + 52), f"{v:.1f} %", 42, bold=True)
        cx += 250
    # strip: 40 px per pp, centred on the mean
    px_per_pp, left, width = 40, x + 10, 760
    mid = left + width / 2
    mean = sum(vals) / 3
    ax_y = y + 156
    d.line((left, ax_y, left + width, ax_y), fill=RULE, width=3)
    xs = [mid + (v - mean) * px_per_pp for v in vals]
    lo, hi = min(xs), max(xs)
    spread = max(vals) - min(vals)
    if hi - lo >= 16:  # the bracket of the spread, where it is wide enough to see
        d.line((lo, ax_y - 34, hi, ax_y - 34), fill=INK, width=3)
        d.line((lo, ax_y - 42, lo, ax_y - 26), fill=INK, width=3)
        d.line((hi, ax_y - 42, hi, ax_y - 26), fill=INK, width=3)
    text(d, (max(hi, lo + 16) + 14, ax_y - 34), f"spread {spread:.2f} pp", 27, anchor="lm")
    d.rectangle((lo, ax_y + 20, lo + tau * px_per_pp, ax_y + 34), fill=GREY)
    text(d, (lo + tau * px_per_pp + 14, ax_y + 27), f"limit {tau:g} pp", 27, fill=INK2, anchor="lm")
    for k in sorted(range(3), key=lambda k: -abs(xs[k] - mid)):
        marker(d, xs[k], ax_y, k, 12)
    if alpha_verdict > 0:
        words, colour = verdict_words
        text(d, (x, y + 214), words, 31, fill=colour, bold=True)


def decision_box(d, x, y, words, sub, colour, sub_colour=INK2):
    d.rounded_rectangle((x, y, x + 820, y + 104), radius=16, fill=colour)
    text(d, (x + 32, y + 52), words, 54, fill="white", bold=True, anchor="lm")
    if sub:
        text(d, (x, y + 124), sub, 30, fill=sub_colour, bold=sub_colour != INK2)


def header(d, field_i, n, name, about):
    d.rectangle((0, 0, W, 92), fill=SURFACE)
    d.line((0, 92, W, 92), fill=RULE, width=2)
    text(d, (60, 46), "Closed loop: scan slowly only when three models disagree", 38, bold=True, anchor="lm")
    text(d, (W - 60, 46), "replay of saved SEM images", 26, fill=INK2, anchor="rm")
    if name:
        text(d, (960, 128), f"FIELD {field_i} OF {n}", 26, fill=INK2, bold=True)
        text(d, (960, 162), name, fitted(name, 44, 900, bold=True), bold=True)
        text(d, (960, 218), about, fitted(about, 27, 900), fill=INK2)


# ------------------------------------------------------------------ timeline


def field_plan(res, slow: bool) -> list:
    """(time, event) within one field."""
    if not slow:
        return [(0.0, "ask_fast"), (0.55, "fast"), (1.0, "read1"), (1.5, "verdict1"), (1.9, "decision"), (3.3, "end")]
    return [(0.0, "ask_fast"), (0.55, "fast"), (1.0, "read1"), (1.5, "verdict1"), (2.0, "ask_slow"), (2.5, "slow"),
            (3.0, "read2"), (3.5, "verdict2"), (3.9, "decision"), (5.6, "end")]


def build_timeline(three):
    segments, t = [("title", 0.0, 2.0)], 2.0
    for i, r in enumerate(three["fields"]):
        plan = field_plan(r, r["slow_scan"])
        length = plan[-1][0] + (0.4 if i == 2 else 0.0)
        segments.append((("field", i, plan), t, t + length))
        t += length
    segments.append(("end", t, t + 2.8))
    return segments, t + 2.8


def display(fields, name) -> tuple:
    """(title, plain words) of a field: a held-out field by its name; an other-microscope field by the
    dataset field it shows, with its instrument and file numbers."""
    f = fields[name]
    if f.kind == "heldout":
        return name, "dataset microscope; a specimen the models never saw"
    sem, roi, files = f.about.split(", ")
    return roi, f"another microscope: {sem}, {files}"


def draw_field(img, d, i, plan, local, three, scans, fields, beam_scale):
    r = three["fields"][i]
    name = r["field"]
    reached = {ev for t0, ev in plan if local >= t0}
    since = {ev: local - t0 for t0, ev in plan}
    header(d, i + 1, len(three["fields"]), *display(fields, name))
    tau = agreement.NAMED_TAU

    # image panel
    side, ix, iy = 780, 60, 176
    fast_tile = sem_tile(scans[(name, "bse_low")].image, side)
    slow_tile = sem_tile(scans[(name, "bse_high")].image, side) if r["slow_scan"] else None
    d.rectangle((ix - 2, iy - 2, ix + side + 1, iy + side + 1), outline=RULE, width=2)
    fast_beam, slow_beam = r["steps"][0]["beam_s"], (r["steps"][1]["beam_s"] if r["slow_scan"] else None)
    if "fast" not in reached:
        d.rectangle((ix, iy, ix + side, iy + side), fill="#e4e4e1")
        text(d, (ix + side / 2, iy + side / 2), "asking the microscope for", 34, fill=INK2, anchor="mm")
        text(d, (ix + side / 2, iy + side / 2 + 50), "the FAST BSE scan ...", 34, fill=INK2, bold=True, anchor="mm")
        label = "waiting for the scan"
    else:
        tile = fast_tile
        a = ease(since["fast"] / 0.3)
        if a < 1:
            tile = Image.blend(Image.new("RGB", (side, side), "#e4e4e1"), fast_tile, a)
        label = f"FAST BSE SCAN   beam {fast_beam:.2f} s"
        if "slow" in reached:
            a = ease(since["slow"] / 0.35)
            tile = Image.blend(fast_tile, slow_tile, a)
            label = f"SLOW BSE SCAN   beam {slow_beam:.2f} s"
        img.paste(tile, (ix, iy))
        if "ask_slow" in reached and "slow" not in reached:
            veil = Image.new("RGB", (side, side), PAGE)
            img.paste(Image.blend(tile, veil, 0.72), (ix, iy))
            text(d, (ix + side / 2, iy + side / 2), "asking the microscope for", 34, fill=INK, anchor="mm")
            text(d, (ix + side / 2, iy + side / 2 + 50), "the SLOW BSE scan ...", 34, fill=INK, bold=True, anchor="mm")
    text(d, (ix, iy - 40), label, 30, bold=True, anchor="lm")

    # readings
    rx = 960
    fast_vals = r["fast_fractions"]
    s1 = r["steps"][0]
    if s1["decision"] == "accept":
        v1 = (f"within the {tau:g} pp limit: accept", BLUE)
    else:
        v1 = (f"above the {tau:g} pp limit: ask for the slow scan", ORANGE)
    readings_block(d, rx, 280, "1  Fast BSE scan: three models read it", fast_vals, tau,
                   1.0 if "read1" in reached else 0.0, 1.0 if "verdict1" in reached else 0.0, v1)
    y_dec = 560
    if r["slow_scan"]:
        s2 = r["steps"][1]
        v2 = (f"within the {tau:g} pp limit: accept", BLUE) if s2["decision"] == "accept" else \
            (f"still above the {tau:g} pp limit: no answer", VERMILION)
        if "ask_slow" in reached:
            readings_block(d, rx, 560, "2  Slow BSE scan, fused with the fast scan", r["fused_fractions"], tau,
                           1.0 if "read2" in reached else 0.0, 1.0 if "verdict2" in reached else 0.0, v2)
        y_dec = 840
    if "decision" in reached:
        if r["decision"] == "accept":
            mean_words = ("mean of the three fused readings" if r["slow_scan"] else
                          "mean of the three readings; no slow scan needed")
            decision_box(d, rx, y_dec, f"ACCEPT   {100 * r['answer']:.1f} %", mean_words, BLUE)
        else:
            decision_box(d, rx, y_dec, "NO ANSWER", "next: a person marks 100 dots on this field", VERMILION, INK)

    # beam meter (left, under the image)
    used_before = sum(x["beam_s"] for x in three["fields"][:i])
    always_before = sum(x["always_slow_s"] for x in three["fields"][:i])
    used = used_before
    if "fast" in reached:
        used += fast_beam * ease(since["fast"] / 0.3)
    if "slow" in reached:
        used += slow_beam * ease(since["slow"] / 0.5)
    always = always_before + (r["always_slow_s"] * ease(since["fast"] / 0.5) if "fast" in reached else 0.0)
    return used, always


def frame(t, segments, three, scans, fields, all12) -> Image.Image:
    img = Image.new("RGB", (W, H), PAGE)
    d = ImageDraw.Draw(img)
    beam_scale = sum(r["always_slow_s"] for r in three["fields"])
    for seg, t0, t1 in segments:
        if not (t0 <= t < t1):
            continue
        if seg == "title":
            draw_title(d)
        elif seg == "end":
            draw_end(d, three, all12)
        else:
            _, i, plan = seg
            used, always = draw_field(img, d, i, plan, t - t0, three, scans, fields, beam_scale)
            draw_beam(d, used, always, beam_scale)
        break
    return img


def draw_beam(d, used, always, scale):
    """Beam so far (blue) against always scanning slowly (grey), under the image column."""
    x, y, full = 60, 1022, 780
    text(d, (x, y - 30), "beam so far", 26, fill=INK2, anchor="ls")
    used_words, always_words = f"{used:.1f} s used", f"always slow: {always:.1f} s"
    text(d, (x + 190, y - 30), used_words, 26, fill=BLUE, bold=True, anchor="ls")
    text(d, (x + full, y - 30), always_words, 26, fill=INK2, anchor="rs")
    d.rectangle((x, y - 18, x + full, y + 10), fill="#e4e4e1")
    if always > 0:
        d.rectangle((x, y - 18, x + full * always / scale, y + 10), fill="#c9c9c5")
    if used > 0:
        d.rectangle((x, y - 18, x + full * used / scale, y + 10), fill=BLUE)


def draw_title(d):
    text(d, (W / 2, 300), "The stop rule as a closed loop", 70, bold=True, anchor="mm")
    lines = ["Three trained models read the fast BSE scan.",
             "They agree within 2.5 percentage points: accept the mean.",
             "They disagree: the loop asks the microscope for the slow scan, fuses, checks again.",
             "Still no agreement: no answer, and a person marks 100 dots."]
    for k, s in enumerate(lines):
        text(d, (W / 2, 450 + 70 * k), s, 38, anchor="mm")
    text(d, (W / 2, 860), "Replay of saved SEM images: each image is served only when the loop asks for it.", 30,
         fill=INK2, anchor="mm")


def draw_end(d, three, all12):
    text(d, (W / 2, 230), "What the loop did", 64, bold=True, anchor="mm")
    rows = [
        (380, f"This replay: {len(three['fields'])} fields, {three['accepted']} answers, {three['no_answer']} sent to "
              "a person.", 38, INK, False),
        (440, f"Beam {three['beam_s']:.1f} s; scanning every field slowly: {three['always_slow_s']:.1f} s.", 38, INK,
         False),
        (560, f"All {all12['n']} held-out fields: {all12['accepted']} answers, {all12['slow_scans']} slow scans.", 40,
         INK, True),
        (622, f"Beam {all12['beam_x_fast']:.2f} x the fast scans; scanning every field slowly: "
              f"{all12['always_x_fast']:.2f} x.", 40, INK, True),
        (770, "The loop never reads a label. Your microscope: python -m ours.loop --folder ...", 32, INK2, False),
    ]
    for y, s, size, colour, bold in rows:
        text(d, (W / 2, y), s, fitted(s, size, W - 160, bold), fill=colour, bold=bold, anchor="mm")


# ------------------------------------------------------------------ output


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--cache-root", default=str(ROOT / "cache" / "probs"))
    ap.add_argument("--other-cache", default=str(ROOT / "cache" / "other_sem"))
    ap.add_argument("--manifest", default=str(ROOT / "results" / "other_sem" / "manifest.csv"))
    ap.add_argument("--other-images", default=str(ROOT / "data" / "other_sem" / "raw" / "Images"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    three, scans, fields, all12 = runs(a)
    segments, total = build_timeline(three)
    video = out / "loop_replay.mp4"
    tmp = video.with_name(video.stem + ".part.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H),
                             [cv2.VIDEOWRITER_PROP_GOP_SIZE, GOP])
    if not writer.isOpened():
        raise SystemExit("OpenCV cannot write MPEG-4 video here")
    stills = {}
    want = {}  # still name -> time: each field at its decision, held
    t_field = [(seg, t0, t1) for seg, t0, t1 in segments if isinstance(seg, tuple)]
    for (seg, t0, t1), name in zip(t_field, ("loop_still_1_accept.png", "loop_still_2_slow_scan.png",
                                              "loop_still_3_no_answer.png")):
        want[name] = t1 - 0.5
    n_frames = int(round(total * FPS))
    try:
        for k in range(n_frames):
            t = k / FPS
            img = frame(t, segments, three, scans, fields, all12)
            writer.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
            for name, ts in want.items():
                if name not in stills and t >= ts:
                    stills[name] = img
    finally:
        writer.release()
    os.replace(tmp, video)
    for name, img in stills.items():
        img.save(out / name, optimize=True)
    size = video.stat().st_size
    print(f"wrote {video.as_posix()}: {n_frames} frames, {total:.1f} s, {size / 1e6:.1f} MB")
    for name in stills:
        print(f"wrote {(out / name).as_posix()}")
    if size > MAX_BYTES:
        raise SystemExit(f"{video} is {size / 1e6:.1f} MB, more than {MAX_BYTES / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
