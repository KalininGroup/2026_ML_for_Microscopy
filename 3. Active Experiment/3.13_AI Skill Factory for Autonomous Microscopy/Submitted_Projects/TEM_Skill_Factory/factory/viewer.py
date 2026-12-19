"""Run viewer for find_particles: one HTML page with, per experiment / skill attempt and seed, what the program did
(the setup before it, every setting change and picture in order, the printout) and, for skill attempts, where the
true particles are and where the skill said they are. Reads only files; no twin, no LLM.

    python factory/viewer.py                # -> generated_skills/_attempts/viewer_find_particles.html
    python factory/viewer.py --logs DIR --frames DIR --out FILE.html

The pictures and steps come from recorder.py (generated_skills/_attempts/frames/<run>_seed<seed>/timeline.json and
frame_NNN.npz); runs recorded without it show only the log. Thumbnails (PNG) are written next to the frames once.

Stage map:

How it works: the true particles are rebuilt offline from the seed, as the bench does (same random numbers for the
start position and the query, same specimen model), so the logs do not need to store them. The returned positions
come from the log's "returned" field; the runner cuts that field at 1500 characters, so a page can show only the
first few dozen positions of a long answer (the page says so).

Reading the map: green rings = wanted particles, small dots = all other particles (coloured by material), blue = a
returned position that hits a wanted particle (bench rule: within half its diameter + 5 nm), red = a miss.
The small "error" plot shows, for each returned position, the offset to the nearest true particle of any kind:
a tight cluster at the centre = good; a cluster away from the centre = a constant offset; a wide cloud = the
positions are wrong (rotation, scale or detection noise)."""
import argparse
import ast
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT  # noqa: E402  (also puts the mlm3 bench on sys.path)
from mlm3 import skills  # noqa: E402

SAMPLE = "MgO_Au_ZnO_powder"
MAT_COLOUR = {"Au": "#c9a227", "MgO": "#9aa0a6", "ZnO": "#6fa8dc"}
MAP_PX, ERR_PX, ERR_NM = 420, 170, 300.0


def seed_setup(seed):
    """Start position (nm) and query of find_particles for this seed, rebuilt like the bench's prepare()."""
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(-2e-6, 2e-6) * 1e9, rng.uniform(-2e-6, 2e-6) * 1e9
    lo = float(rng.choice([10, 20, 40]))
    aspect = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
    return (cx, cy), {"size_nm": [lo, lo * 3], "aspect": aspect}


def parse_positions(returned: str):
    """The positions in the log's 'returned' text (a repr of the skill's dict, maybe cut short)."""
    s = re.sub(r"np\.float\d+\(([^)]*)\)", r"\1", returned or "")
    try:
        d = ast.literal_eval(s)
        return [(float(x), float(y)) for x, y in d.get("positions_nm", [])], False
    except Exception:
        num = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
        return [(float(a), float(b)) for a, b in re.findall(r"[\[(]\s*" + num + r"\s*,\s*" + num + r"\s*[\])]", s)], True


def match(found, wanted):
    """The bench's greedy matching; returns one flag per returned position."""
    used, hit = set(), []
    for x, y in found:
        ok = False
        for i, p in enumerate(wanted):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); ok = True
                break
        hit.append(ok)
    return hit


def card(log: dict, name: str) -> str:
    seed = log["seed"]
    (cx, cy), query = seed_setup(seed)
    params = log.get("params") or query
    allp = skills._particles(SAMPLE, cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    wanted = [p for p in allp if lo <= p["equivalent_diameter_nm"] <= hi and alo <= skills._aspect(p) <= ahi]
    if isinstance(log.get("positions_nm"), list):          # newer logs keep all positions
        found, cut = [(float(x), float(y)) for x, y in log["positions_nm"]], False
    else:
        found, cut = parse_positions(log.get("returned", ""))
    hits = match(found, wanted)
    k = MAP_PX / 6000.0                                           # px per nm; stage y up = page up

    def xy(x, y):
        return (x - cx + 3000) * k, (3000 - (y - cy)) * k

    s = [f'<svg width="{MAP_PX}" height="{MAP_PX}" class="map"><rect width="100%" height="100%" fill="#fff"/>']
    for p in allp:
        X, Y = xy(p["x_nm"], p["y_nm"])
        r = max(0.8, 0.5 * p["equivalent_diameter_nm"] * k)
        s.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="{r:.1f}" fill="{MAT_COLOUR.get(p.get("material"), "#999")}" opacity="0.55"/>')
    for p in wanted:
        X, Y = xy(p["x_nm"], p["y_nm"])
        s.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="{max(2.5, (0.5 * p["equivalent_diameter_nm"] + 5) * k):.1f}" '
                 f'fill="none" stroke="#1a9850" stroke-width="1"/>')
    for (x, y), h in zip(found, hits):
        X, Y = xy(x, y)
        c = "#2b6cd4" if h else "#d73027"
        s.append(f'<path d="M{X-3:.1f},{Y-3:.1f}L{X+3:.1f},{Y+3:.1f}M{X-3:.1f},{Y+3:.1f}L{X+3:.1f},{Y-3:.1f}" '
                 f'stroke="{c}" stroke-width="1.4"/>')
    s.append("</svg>")

    # offsets to the nearest true particle (any kind)
    e = [f'<svg width="{ERR_PX}" height="{ERR_PX}" class="err"><rect width="100%" height="100%" fill="#fafafa"/>',
         f'<line x1="{ERR_PX/2}" y1="0" x2="{ERR_PX/2}" y2="{ERR_PX}" stroke="#ccc"/>',
         f'<line x1="0" y1="{ERR_PX/2}" x2="{ERR_PX}" y2="{ERR_PX/2}" stroke="#ccc"/>']
    P = np.array([[p["x_nm"], p["y_nm"]] for p in allp]) if allp else np.zeros((0, 2))
    offs = []
    for x, y in found:
        if len(P):
            d = P - (x, y)
            i = int(np.argmin((d ** 2).sum(1)))
            offs.append(-d[i])                                    # returned minus true
    ke = ERR_PX / (2 * ERR_NM)
    for dx, dy in offs:
        if abs(dx) < ERR_NM and abs(dy) < ERR_NM:
            e.append(f'<circle cx="{ERR_PX/2 + dx*ke:.1f}" cy="{ERR_PX/2 - dy*ke:.1f}" r="1.6" fill="#d73027" opacity="0.6"/>')
    e.append("</svg>")
    med = np.median(np.hypot(*np.array(offs).T)) if offs else float("nan")
    rnd = 0.5 / math.sqrt(len(allp) / 36e6) if allp else float("nan")   # median nearest distance of random points

    chk = log.get("check", {})
    mats = {}
    for p in wanted:
        mats[p.get("material")] = mats.get(p.get("material"), 0) + 1
    note = (f'<p class="warn">The log keeps only the first {len(found)} of {chk.get("found", "?")} returned positions.</p>'
            if cut or (chk.get("found") and chk["found"] > len(found)) else "")
    return f"""<h4>Result on the stage (skill attempt)</h4>
<p>query: size {lo:g}-{hi:g} nm, aspect {alo:g}-{ahi:g} · F1 {chk.get('f1', float('nan')):.3f} · returned {chk.get('found', len(found))},
matched {chk.get('matched', sum(hits))}, wanted {len(wanted)} ({', '.join(f'{m} {n}' for m, n in sorted(mats.items(), key=str))})</p>{note}
<div class="row">{''.join(s)}<div>{''.join(e)}<p class="small">offset to the nearest true particle (±{ERR_NM:.0f} nm)<br>
median {med:.0f} nm · random points: ~{rnd:.0f} nm</p></div></div>"""


# ---------------------------------------------------------------- timeline (recorder.py output)
def thumbnail(npz: Path) -> Path:
    """frame_NNN.npz -> frame_NNN.png (contrast stretched between the 1st and 99th percentile), made once."""
    from recorder import frame_png
    png = npz.with_suffix(".png")
    if not png.exists() or png.stat().st_mtime < npz.stat().st_mtime:
        png.write_bytes(frame_png(npz))
    return png


def fmt_state(s: dict) -> str:
    if not s:
        return ""
    st = s.get("stage_nm")
    st = f"stage ({st[0]:.0f}, {st[1]:.0f}) nm, z {st[2] / 1000:.2f} µm" if isinstance(st, list) else f"stage {st}"
    mag = s.get("magnification")
    mag = f"{mag / 1000:g} kx" if isinstance(mag, (int, float)) else mag
    df = s.get("defocus_um")
    df = f"{df:+.2f} µm" if isinstance(df, (int, float)) else df
    it = s.get("intensity")
    it = f"{it:.3f}" if isinstance(it, (int, float)) else it
    return f"{mag} · focus {df} · intensity {it} · {st}"


CLAUDE_ONLY = False                                               # set by --claude-only


def timeline_html(folder: Path, page_dir: Path) -> str:
    doc = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
    shown = {}
    if (folder / "shown_to_claude.json").exists():           # written by the factory: what Claude got to see
        shown = {s["frame"]: s for s in json.loads((folder / "shown_to_claude.json").read_text(encoding="utf-8"))}
    rows = []
    for i, e in enumerate(doc["events"], 1):
        if CLAUDE_ONLY and not (e["kind"] == "picture" and e["frame"] in shown):
            continue                                              # --claude-only: just the pictures Claude got
        what = html.escape(e["path"].removeprefix("m."))
        if e["kind"] == "picture":
            png = thumbnail(folder / e["frame"])
            rel = png.relative_to(page_dir).as_posix()
            px = e.get("pixel_nm")
            field = f"{px * e['size_px'] / 1000:.2f} µm field, {px:.2f} nm/px" if px else ""
            s = shown.get(e["frame"])
            badge = (f'<br><span class="sent">sent to Claude{" (chosen with SHOW)" if s["chosen_by_program"] else ""}'
                     f'</span><br><span class="small">label Claude got: {html.escape(s["label"])}</span>') if s else ""
            rows.append(f"""<tr{' class="shown"' if s else ''}><td>{i}</td><td>{e['t']:.1f} s</td><td><b>picture</b> {e['size_px']} px, exposure
{e.get('exposure_s')} s ({e['dt']:.1f} s)<br><span class="small">{fmt_state(e.get('state'))}<br>{field} · mean {e['mean']:.0f},
noise {e['noise']:.1f} (mean/noise {e['mean'] / max(e['noise'], 1e-9):.0f})</span>{badge}</td>
<td><a href="{rel}" target="_blank"><img src="{rel}" loading="lazy" width="200" height="200"></a></td></tr>""")
        else:
            verb = "set" if e["kind"] == "set" else ("note" if e["kind"] == "note" else "call")
            rows.append(f"<tr><td>{i}</td><td>{e['t']:.1f} s</td><td>{verb} <code>{what}</code> "
                        f"{html.escape(str(e['detail']))}</td><td></td></tr>")
    replay = ('<p class="warn">These steps and pictures come from a REPLAY: the same program on the same seed, run '
              'again later with the recorder on. The printout below is from the original run; the replay\'s own printout '
              'is under "replay printout". Pictures differ from the original only by noise.</p>'
              + (f"<details><summary>replay printout</summary><pre>{html.escape(doc['stdout'][-20000:])}</pre></details>"
                 if doc.get("stdout") else "")) if doc.get("replay") else ""
    return replay + (f"<h4>What the program did ({len(doc['events'])} steps, {doc['n_frames']} pictures, "
            f"recorder overhead {doc.get('recorder_overhead_s', 0)} s)</h4>"
            f'<table class="tl"><tr><th>#</th><th>time</th><th>action</th><th>picture</th></tr>{"".join(rows)}</table>')


def setup_html(log: dict) -> str:
    steps = log.get("setup_steps") or []
    if not steps:
        return ""
    parts = []
    for s in steps:
        ck = s.get("check", {})
        val = (f"end {ck['end']:.4f}" if "end" in ck and s["task"] == "center_c2_aperture" else
               f"height {ck['end_um']:+.2f} µm" if "end_um" in ck else
               f"focus {ck['defocus_nm']:+.0f} nm" if "defocus_nm" in ck else "")
        parts.append(f"{'✓' if s['ok'] else '✗'} {s['task']} ({val}, {s['seconds']} s)")
    return "<p><b>Setup before the run</b> (our solved skills, same seed): " + " · ".join(parts) + "</p>"


def run_section(name: str, seed: int, log: dict | None, frames: Path | None, page_dir: Path) -> str:
    kind = "experiment" if "_exp" in name else "skill attempt"
    if log is None:
        status = "no log"
    elif kind == "experiment":
        status = "ran" if not log.get("error") else "error"
    else:
        status = "pass" if log.get("ok") else ("not counted (setup failed)" if log.get("setup_failed") else "FAIL")
    body = []
    if log:
        body.append(setup_html(log))
        q = log.get("params") or {}
        body.append(f"<p>query: {html.escape(json.dumps(q))} · run time {log.get('seconds')} s</p>")
    body.append(timeline_html(frames, page_dir) if frames else
                '<p class="small">No pictures recorded for this run (the recorder was not on).</p>')
    if log:
        if log.get("error"):
            body.append(f'<details><summary class="warn">error</summary><pre>{html.escape(log["error"][-3000:])}</pre></details>')
        if log.get("stdout"):
            body.append(f"<details><summary>printout</summary><pre>{html.escape(log['stdout'][-20000:])}</pre></details>")
        if kind == "skill attempt" and log.get("check") and not name.startswith("find_particles"):
            body.append(f"<p><b>Result (bench check):</b> {html.escape(json.dumps(log['check'], default=float))}</p>")
        if kind == "skill attempt" and name.startswith("find_particles"):
            try:
                body.append(card(log, name))
            except Exception as ex:
                body.append(f'<p class="warn">stage map not drawn: {html.escape(repr(ex))}</p>')
    return (f'<details class="card"><summary><b>{html.escape(name)}</b> · seed {seed} · {kind} · {status}</summary>'
            + "".join(body) + "</details>")


def order_key(name: str):
    m = re.search(r"_(exp|v)(\d+)", name)
    return (0 if m and m.group(1) == "exp" else 1, int(m.group(2)) if m else 0, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="find_particles", choices=["find_particles", "raster_count",
                                                                 "center_c2_aperture", "eucentric_height",
                                                                 "tem_autofocus"])
    ap.add_argument("--logs", default=str(OUT / "_attempts" / "logs"))
    ap.add_argument("--frames", default=str(OUT / "_attempts" / "frames"))
    ap.add_argument("--out", default=None, help="default: generated_skills/_attempts/viewer_<task>.html")
    ap.add_argument("--claude-only", action="store_true", help="show only the pictures that were sent to Claude")
    a = ap.parse_args()
    global CLAUDE_ONLY
    CLAUDE_ONLY = a.claude_only
    a.out = a.out or str(OUT / "_attempts" / f"viewer_{a.task}.html")
    page_dir = Path(a.out).resolve().parent
    runs = {}                                                     # (name, seed) -> [log, frames folder]
    for f in Path(a.logs).glob(f"{a.task}_*_seed*.json"):
        name, seed = f.stem.rsplit("_seed", 1)
        if seed.isdigit():
            runs.setdefault((name, int(seed)), [None, None])[0] = json.loads(f.read_text(encoding="utf-8"))
    fr = Path(a.frames)
    if fr.is_dir():
        for d in fr.glob(f"{a.task}_*_seed*"):
            name, seed = d.name.rsplit("_seed", 1)
            if (d / "timeline.json").exists() and seed.isdigit():
                runs.setdefault((name, int(seed)), [None, None])[1] = d.resolve()
    sections = []
    for (name, seed) in sorted(runs, key=lambda k: (order_key(k[0]), k[1])):
        log, frames = runs[(name, seed)]
        if CLAUDE_ONLY and not (frames and (frames / "shown_to_claude.json").exists()):
            continue
        try:
            sections.append(run_section(name, seed, log, frames, page_dir))
        except Exception as ex:
            sections.append(f'<div class="card"><b>{html.escape(name)} seed {seed}</b>: '
                            f'<span class="warn">could not draw: {html.escape(repr(ex))}</span></div>')
    legend = " ".join(f'<span style="color:{c}">●</span> {m}' for m, c in MAT_COLOUR.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{a.task}: runs</title><style>
body{{font-family:system-ui,sans-serif;margin:20px;color:#222}} .card{{border:1px solid #ddd;border-radius:8px;padding:8px 14px;margin:10px 0}}
summary{{cursor:pointer}} .row{{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}} .map,.err{{border:1px solid #ccc}}
.small{{font-size:12px;color:#555}} .warn{{color:#b35900}} p{{margin:4px 0}} pre{{background:#f6f6f6;padding:8px;white-space:pre-wrap;font-size:12px}}
table.tl{{border-collapse:collapse;font-size:13px}} .tl td,.tl th{{border-bottom:1px solid #eee;padding:3px 8px;vertical-align:top;text-align:left}}
.tl img{{image-rendering:pixelated;border:1px solid #ccc}} tr.shown{{background:#eef6ff}} .sent{{color:#1f5fbf;font-weight:600}}</style></head><body>
<h2>{a.task}: what each experiment and skill attempt did, seed by seed</h2>
<p>Click a run to open it: the setup before it, every setting change and picture in order, the printout, and for skill
attempts the result on the stage. Pictures are contrast-stretched; click one for full size.</p>
<p class="small">Stage map: 6 × 6 µm around the start (stage x right, y up). Particles: {legend} ·
<span style="color:#1a9850">○</span> wanted (ring = the bench's tolerance) · <span style="color:#2b6cd4">✕</span> returned and correct ·
<span style="color:#d73027">✕</span> returned, wrong.</p>
{''.join(sections) if sections else '<p>No runs logged yet.</p>'}
</body></html>"""
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"{len(sections)} run(s) -> {a.out}")


if __name__ == "__main__":
    main()
