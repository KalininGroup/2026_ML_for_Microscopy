"""Results GIF, drawn with Plotly: one live demo per damage type, in a 2 x 2 grid.

    .\\py.cmd scripts\\make_demo_types.py                 # scan_val_033, 028, 008 and 030
    .\\py.cmd scripts\\make_demo_types.py dark            # for GitHub's dark theme (..._dark.gif)
    .\\py.cmd scripts\\make_demo_types.py scan_val_033 scan_val_028 scan_val_008 scan_val_030

Each panel is a compact version of the live panel in scripts/make_demo_dashboard.py: the image
so far on the left, the two alarms' evidence and the named damage type on the right. Every
scan is streamed through CombinedDetector line by line, exactly as in scoring, and pauses only
on its own alarm line.
Needs plotly and kaleido (requirements-presentation.txt) and Chrome or Edge.
Writes results/figures/demo_types_val[_dark].gif.
"""

import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_demo_gif_plotly import (ALARM, ALARM_MS, BAR, BLOCK, DARK, EVERY, FONT, FRAME_MS, GRID, INK, INK2,
                                  LABEL_BG, NETWORK, ONSET, SPIKE, SURFACE, TEMPLATE, TYPE_LABELS, UNSCANNED,
                                  gif_palette, snapshot)
from tipdet import paths
from tipdet.demo import FLOOR, LiveView, stream
from tipdet.io import CLASS_NAMES, load_manifest

DEFAULT = ["scan_val_033", "scan_val_028", "scan_val_008", "scan_val_030"]   # blunting, fracture, double tip, debris
WIDTH, HEIGHT, HEADER, GAP = 700, 474, 60, 16         # one panel; the GIF is 2 x 2 of them under a header
MARGIN = {"l": 58, "r": 22, "t": 124, "b": 40}
IMAGE_X, EVIDENCE_X, TYPE_X = [0.0, 0.40], [0.50, 1.0], [0.63, 1.0]
IMAGE_Y, EVIDENCE_Y, TYPE_Y = [0.20, 1.0], [0.48, 1.0], [0.0, 0.27]       # the image comes out square
END_MS = 5000
TITLE = "One validation scan per damage type, streamed line by line"
RULE = (48, 54, 61) if DARK else (228, 228, 228)


def short(snap):
    """The status line and its note, cut to fit a panel half as wide."""
    title, note = snap["title"], snap["note"]
    if snap["alarm"] is not None:
        note = note.split("  ·  ", 1)[1]              # drop "Line 512 of 1024"
    elif note.startswith("Damage cannot start"):
        note = "First 10% of the scan: the tip is always healthy here"
    return title, note


def build(view, snap):
    """One scan: image so far (left), evidence and damage type (right)."""
    n, y = view.n, snap["y"]
    fig = go.Figure()
    centres = (np.arange(n // BLOCK) + 0.5) * BLOCK
    fig.add_trace(go.Heatmap(z=snap["image"], x=centres, y=centres, colorscale="gray", zmin=snap["low"],
                             zmax=snap["high"], showscale=False, hoverinfo="skip"))
    fig.add_shape(type="rect", x0=0, x1=n, y0=0, y1=n, fillcolor=UNSCANNED, line={"width": 0}, layer="below")
    marks = []
    if 0 <= view.onset <= y:
        marks.append((view.onset, ONSET, "solid", f"True onset: line {view.onset}", "left", -14))
    if snap["alarm"] is not None:
        marks.append((snap["alarm"], ALARM, "dash", f"Alarm: line {snap['alarm']}", "right", 14))
    for line, colour, dash, text, side, shift in marks:
        fig.add_shape(type="line", x0=0, x1=n, y0=line, y1=line, line={"color": colour, "width": 2, "dash": dash})
        fig.add_annotation(x=8 if side == "left" else n - 8, y=line, yshift=shift, text=text, showarrow=False,
                           xanchor=side, font={"color": colour, "size": 14}, bgcolor=LABEL_BG, borderpad=1)

    evidence = np.clip(snap["evidence"], FLOOR, None)
    lines = np.arange(evidence.shape[0])
    for column, colour, width in ((1, NETWORK, 2.4), (0, SPIKE, 1.4)):
        fig.add_trace(go.Scatter(x=lines, y=evidence[:, column], mode="lines", xaxis="x2", yaxis="y2",
                                 line={"color": colour, "width": width}))
    reference = {"xref": "x2", "yref": "y2"}
    peak = float(np.nanmax(evidence)) if evidence.size else 0.0
    top = max(4.0, peak + 1.5)
    fig.add_shape(type="line", x0=0, x1=n - 1, y0=view.threshold, y1=view.threshold,
                  line={"color": INK2, "width": 1.2, "dash": "dash"}, **reference)
    fig.add_annotation(x=10, y=view.threshold, yshift=11, text="Alarm threshold", showarrow=False, xanchor="left",
                       font={"color": INK2, "size": 13}, **reference)
    if 0 <= view.onset <= y:
        fig.add_shape(type="line", x0=view.onset, x1=view.onset, y0=FLOOR, y1=top,
                      line={"color": ONSET, "width": 2}, **reference)
    if snap["alarm"] is not None:
        fig.add_shape(type="line", x0=snap["alarm"], x1=snap["alarm"], y0=FLOOR, y1=top,
                      line={"color": ALARM, "width": 2, "dash": "dash"}, **reference)
        which = 0 if snap["fired_by"] == "spike" else 1
        fig.add_trace(go.Scatter(x=[snap["alarm"]], y=[evidence[snap["alarm"], which]], mode="markers",
                                 xaxis="x2", yaxis="y2",
                                 marker={"size": 12, "color": SPIKE if which == 0 else NETWORK,
                                         "line": {"color": SURFACE, "width": 2}}))

    probs = snap["type_probs"]
    values = np.zeros(4) if probs is None else probs
    fig.add_trace(go.Bar(x=values, y=TYPE_LABELS, orientation="h", marker={"color": BAR}, xaxis="x3", yaxis="y3",
                         text=["" if probs is None else f"{100 * v:.0f}%" for v in values], textposition="auto",
                         insidetextfont={"color": "white", "size": 14}, outsidetextfont={"color": INK, "size": 14},
                         constraintext="none", width=0.66, cliponaxis=False))
    if probs is None:
        fig.add_annotation(x=0.5, y=1.5, text="No alarm so far", showarrow=False, xref="x3", yref="y3",
                           font={"color": INK2, "size": 15})

    ticks = {"size": 13, "color": INK2}
    fig.update_layout(
        xaxis={"domain": IMAGE_X, "range": [0, n], "showticklabels": False, "showgrid": False, "zeroline": False},
        yaxis={"domain": IMAGE_Y, "range": [n, 0], "showgrid": False, "zeroline": False, "tickfont": ticks,
               "tickvals": [0, 250, 500, 750, 1000]},
        xaxis2={"domain": EVIDENCE_X, "anchor": "y2", "range": [0, n - 1], "showgrid": False, "zeroline": False,
                "showline": True, "linecolor": GRID, "tickfont": ticks, "tickvals": [0, 250, 500, 750, 1000]},
        yaxis2={"domain": EVIDENCE_Y, "anchor": "x2", "range": [FLOOR, top], "gridcolor": GRID, "zeroline": False,
                "tickfont": ticks},
        xaxis3={"domain": TYPE_X, "anchor": "y3", "range": [0, 1.0], "tickvals": [0, 0.5, 1.0],
                "ticktext": ["0%", "50%", "100%"], "gridcolor": GRID, "zeroline": False, "tickfont": ticks},
        yaxis3={"domain": TYPE_Y, "anchor": "x3", "autorange": "reversed", "showgrid": False,
                "tickfont": {"size": 14, "color": INK2}, "ticksuffix": " "})

    title, note = short(snap)
    kind = TYPE_LABELS[view.true_class - 1]
    paper = {"xref": "paper", "yref": "paper", "xanchor": "left", "yanchor": "bottom", "showarrow": False}
    alarmed = snap["alarm"] is not None
    for x, top_of, shift, text, size, colour in (
            (0, 1.0, 92, f"<b>{kind}</b>  <span style='font-size:15px;color:{INK2}'>{view.entry['scan_id']}, "
                         f"{view.entry['pixel_size_nm']:g} nm per pixel</span>", 22, INK),
            (0, 1.0, 62, f"<b>{title}</b>", 17, ALARM if alarmed else INK),
            (0, 1.0, 38, note, 14, INK2),
            (0, 1.0, 5, "Image so far (scan line)", 15, INK),
            (EVIDENCE_X[0], 1.0, 5, "Evidence of damage, by scan line", 15, INK),
            (EVIDENCE_X[0], TYPE_Y[1], 5, "Damage type", 15, INK)):
        fig.add_annotation(x=x, y=top_of, yshift=shift, text=text, font={"size": size, "color": colour}, **paper)
    fig.update_layout(width=WIDTH, height=HEIGHT, template=TEMPLATE, font={"family": FONT, "color": INK2, "size": 14},
                      plot_bgcolor=SURFACE, paper_bgcolor=SURFACE, margin=MARGIN, showlegend=False, bargap=0.3)
    return fig


def header(width, title=TITLE):
    """The strip above the panels: what the GIF shows, and the key to the lines."""
    strip = Image.new("RGB", (width, HEADER), SURFACE)
    draw = ImageDraw.Draw(strip)
    bold, plain = ImageFont.truetype("arialbd.ttf", 24), ImageFont.truetype("arial.ttf", 17)
    draw.text((MARGIN["l"], 16), title, fill=INK, font=bold)
    x = width - MARGIN["r"]
    for text, colour, dashed in reversed((("Network evidence", NETWORK, False), ("Spike evidence", SPIKE, False),
                                          ("True onset", ONSET, False), ("Alarm", ALARM, True))):
        x -= round(draw.textlength(text, font=plain))
        draw.text((x, 21), text, fill=INK, font=plain)
        x -= 36
        for start in range(0, 28, 10 if dashed else 28):
            draw.line((x + start, 31, x + start + (6 if dashed else 28), 31), fill=colour, width=3)
        x -= 26
    return strip


def render(ids, title=TITLE, stem="demo_types_val", columns=2):
    """Stream the scans and write one GIF with a panel per scan, `columns` panels per row."""
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["val_official_tau"]["tau"]
    entries = {e["scan_id"]: e for split in ("val", "train") for e in load_manifest(split)}
    views = [LiveView(entries[i], tau, figsize=(2, 2), dpi=20) for i in ids]
    hold = round(ALARM_MS / FRAME_MS)
    snaps, ticks = [], []          # per scan: its snapshots, and which snapshot it shows on each tick
    for view, scan_id in zip(views, ids):
        mine, timeline = [], []
        for step in stream(entries[scan_id]):
            fired = view.add(step)
            if fired or step["y"] == view.n - 1 or step["y"] % EVERY == EVERY - 1:
                mine.append(snapshot(view))
                timeline += [len(mine) - 1] * (hold if fired else 1)    # only this scan holds on its alarm
        view.close()
        print(scan_id, CLASS_NAMES[view.true_class], "|", view.verdict())
        snaps.append(mine)
        ticks.append(timeline)
    length = max(len(t) for t in ticks)
    ticks = [t + [t[-1]] * (length - len(t)) for t in ticks]    # a finished scan stays on its last frame
    frames_at, durations = [], []
    for k in range(length):
        key = tuple(t[k] for t in ticks)
        if frames_at and frames_at[-1] == key:
            durations[-1] += FRAME_MS
        else:
            frames_at.append(key)
            durations.append(FRAME_MS)
    durations[-1] += END_MS
    print(f"rendering {sum(len(m) for m in snaps)} panels for {len(frames_at)} frames with plotly ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        figs, files = [], {}
        for r, (view, mine) in enumerate(zip(views, snaps)):
            for k, snap in enumerate(mine):
                figs.append(build(view, snap))
                files[r, k] = str(Path(tmp) / f"panel_{r}_{k:04d}.png")
        pio.write_images(figs, list(files.values()), width=WIDTH, height=HEIGHT, scale=1)
        rows = -(-len(ids) // columns)
        size = (columns * WIDTH + (columns - 1) * GAP, HEADER + rows * HEIGHT + (rows - 1) * GAP)
        base = Image.new("RGB", size, SURFACE)
        base.paste(header(size[0], title), (0, 0))
        for c in range(1, columns):
            x = c * (WIDTH + GAP) - GAP // 2
            base.paste(RULE, (x - 1, HEADER + 20, x + 1, size[1] - 20))
        for r in range(1, rows):
            y = HEADER + r * (HEIGHT + GAP) - GAP // 2
            base.paste(RULE, (30, y - 1, size[0] - 30, y + 1))
        frames = []
        for key in frames_at:
            frame = base.copy()
            for r, k in enumerate(key):
                frame.paste(Image.open(files[r, k]).convert("RGB"),
                            ((r % columns) * (WIDTH + GAP), HEADER + (r // columns) * (HEIGHT + GAP)))
            frames.append(frame)
        palette = gif_palette(frames[-1], [NETWORK, SPIKE, ONSET, ALARM, BAR])
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        out = paths.FIGURES / f"{stem}{'_dark' if DARK else ''}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


def main():
    ids = [a for a in sys.argv[1:] if a != "dark"] or DEFAULT
    if len(ids) != 4:
        raise SystemExit("give four scan ids, or none for the default four")
    render(ids)


if __name__ == "__main__":
    main()
