"""Report figure: estimated tip beside true tip for four kinds of tip, from the HELD-OUT set of the free-shape network t13
(weights copilot/learned/models/t13_free_shape.pt, the 06:30 network). Per kind the window with the MEDIAN error of that kind is
shown, not the best one; which window and its rank go to fig_tip_gallery.txt beside the figure.

    conda run -n microhack python results/report_grill/make_fig_tip_gallery.py [--cache D:/MicroHack_3_ext/report_grill/gallery.npz]

The held-out windows are made again with the code that scored them (scratches/t13_free_shape.py, scratches/t13_sim.py: same streams,
same seeds); the mean errors of the whole sets are checked against results/track_t/t13_free_shape_heldout.json, so they are the same
windows. Error: the held-out table's (mean |drawn - true| after the best sideways shift, both maps cut at the scene's height range).
Kinds:
- faceted pyramid (family never trained): set "pyramid tips (kind never trained), spikes and pillars" (240 windows);
- double tip / blunted or fractured: set "organisers' damaged tips, their surfaces" (120 windows). The organisers' class is drawn
  again with the same random numbers; a window counts as double tip if its true tip has a second apex, as blunted or fractured if its
  class is gradual_blunting or abrupt_fracture and its true tip is not the delivered one;
- lopsided, demo scene, new tip: set "demo scene, new tips, 128 lines after the alarm" (30 scans, seeds 800-829).
Drawing as track B's figure 3 (make_fig_tip.py): copilot.viewer.tip_body.TipBody, same view, same picture scale, 10 nm bar.
"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scratches"))
sys.path.insert(0, str(ROOT))
import t13_free_shape as T  # noqa: E402
import t13_sim as sim  # noqa: E402
from copilot import contracts as c  # noqa: E402

OUT = Path(__file__).resolve().parent / "fig_tip_gallery.png"
NO_DOUBLE = OUT.with_name("fig_tip_gallery_without_double_tip.png")
NOTE = OUT.with_suffix(".txt")
WEIGHTS = ROOT / "copilot/learned/models/t13_free_shape.pt"
HELDOUT = ROOT / "results/track_t/t13_free_shape_heldout.json"
BIG = (590, 300)
PYRAMID, ORGANISERS, DEMO = "pyramid tips (kind never trained), spikes and pillars", "organisers' damaged tips, their surfaces", \
    "demo scene, new tips, 128 lines after the alarm"
DEMO_LINE = 331                                            # 128 lines after the alarm (T.ALARM 204)


# ---------------------------------------------------------------- the held-out windows again (workers)
_drawn = []


def _draw_tip_recorded(rng, px, family=None, mix=sim.MIX, _orig=sim.draw_tip):
    """sim.draw_tip with the same random numbers; for the organisers' family it also keeps the class and the TipParams."""
    if family != "organisers":
        return _orig(rng, px, family, mix)
    _, tips, _ = sim.datasets._sim(fast=False)
    cls = int(rng.integers(1, 5))
    sched, _ = tips.sample_tip_schedule(tips.CLASSES[cls], seed=int(rng.integers(2 ** 31)) + 7_000_000_000, pixel_size_nm=px, n_lines=1024)
    k = int(rng.integers(512, 1024))
    tp = c.TipParams.from_auburn(sched[k])
    kernel = sim.from_params(tp, px)
    _drawn.append((tips.CLASSES[cls], tp, kernel.astype(np.float16)))
    return kernel, 2


def window_job(job):
    T.low_priority()
    sim.draw_tip = _draw_tip_recorded
    _drawn.clear()
    d = sim.windows(job)
    info = []
    if job[3] == "organisers":                             # windows dropped after the draw: match by the map
        i = 0
        for m in d["map"]:
            while not np.array_equal(_drawn[i][2], m):
                i += 1
            cls, tp, _ = _drawn[i]
            info.append(dict(cls=cls, second_apex=any(b.kind == "apex" for b in tp.lobes), delivered=tp == c.NOMINAL_TIP, tip=repr(tp)))
            i += 1
    return d, info


def demo_job(seed):
    T.low_priority()
    return [r for r in T.demo_job(("new tips", seed, "new")) if r["line"] == DEMO_LINE][0]


def make_sets(workers):
    """{set: dict(x, map, relief, px, after, where, info)}, the held-out windows of the three sets (stream + 100 as in T.make_eval)."""
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, (stream, n, fam, sc) in {PYRAMID: (204, 20, "pyramid", "spikes"), ORGANISERS: (207, 10, "organisers", "organisers")}.items():
            res = list(ex.map(window_job, [(stream, i, 12, fam, sc) for i in range(n)]))
            d = {q: np.concatenate([r[0][q] for r in res if len(r[0]["x"])]) for q in ("x", "map", "relief", "px", "after")}
            d["where"] = np.array([(stream, i, j) for i, r in enumerate(res) for j in range(len(r[0]["x"]))])
            d["info"] = [x for r in res for x in r[1]] or None
            out[name] = d
        rows = list(ex.map(demo_job, range(800, 830)))
    out[DEMO] = dict(x=np.stack([r["x"] for r in rows]), map=np.stack([r["map"] for r in rows]).astype(np.float16),
                     relief=np.array([min(r["relief"], 14.0) for r in rows]), px=np.ones(len(rows)), after=np.full(len(rows), DEMO_LINE - T.CHANGE),
                     where=np.array([(800 + k, DEMO_LINE, 0) for k in range(len(rows))]), info=None)
    return out


# ---------------------------------------------------------------- network and errors
def score(sets):
    import torch
    import torch.nn.functional as F
    from copilot.learned import free_shape as fs
    torch.backends.mha.set_fastpath_enabled(False)
    T.torch, T.F, T.fs = torch, F, fs
    T.DEV = "cuda" if torch.cuda.is_available() else "cpu"
    net = fs.load(WEIGHTS, T.DEV)
    with torch.no_grad():
        for d in sets.values():
            d["T"], d["R"], d["P"] = (torch.from_numpy(np.asarray(d[q], np.float32)).to(T.DEV) for q in ("map", "relief", "px"))
            d["K"] = T.maps_of(net, d["x"], d["px"])
            d["err"] = T.errors(d["K"], d)
    return fs.recentred


def median_pick(err, idx):
    """Of the windows idx: the one whose error is nearest to the median of their errors; (window, rank from 1 = smallest, n, median)."""
    e = err[idx]
    med = float(np.median(e))
    k = int(np.argmin(np.abs(e - med)))
    order = np.argsort(e, kind="stable")
    return int(idx[k]), int(np.flatnonzero(order == k)[0]) + 1, len(idx), med


# ---------------------------------------------------------------- figure
def draw(panels, out=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from copilot.contracts import TipMap
    from copilot.viewer.replay import _font
    from copilot.viewer.session_figure import _BLUE, _DELIVERED_RGB, _INK, _INK2
    from copilot.viewer.tip_body import PX_PER_NM, TipBody

    pics = []
    for p in panels:
        est = TipMap(line=0, first_line=0, pixel_size_nm=p["px"], kernel=p["est"], valid_depth_nm=max(p["relief"], 0.1))
        true = TipMap(line=0, first_line=0, pixel_size_nm=p["px"], kernel=np.maximum(p["true"], -200.0), valid_depth_nm=sim.MAX_DEPTH)
        pair = []
        for tip, colour in ((est, None), (true, _DELIVERED_RGB)):
            body = TipBody()
            body.main = colour
            body.aim(tip, c.NOMINAL_TIP, est.valid_depth_nm)
            body.advance(math.inf)
            pair.append(body.picture(*BIG))
        pics.append(pair)
    def mask(q):
        return (q[..., 3] > 0) & (q[..., :3].min(axis=-1) < 250)
    rows = np.flatnonzero(np.any([mask(q).any(axis=1) for pair in pics for q in pair], axis=0))
    r0, r1 = max(rows[0] - 6, 0), min(rows[-1] + 7, BIG[1])           # one row range for all pictures
    crops = []
    for pair in pics:                                      # columns per pair, so each kind takes only the room it needs
        cols = np.flatnonzero(np.any([mask(q).any(axis=0) for q in pair], axis=0))
        c0, c1 = max(cols[0] - 6, 0), min(cols[-1] + 7, BIG[0])
        crops.append([q[r0:r1, c0:c1] for q in pair])
    ch = r1 - r0

    cm = 1 / 2.54
    W, H = 17 * cm, 3.5 * cm
    n = len(panels)
    slot, gap = W / n, 0.06 * cm                           # inches
    inch = min(0.54 * H / ch, *((0.94 * slot - gap) / (2 * pair[0].shape[1]) for pair in crops))    # inch per picture pixel, same for all
    with matplotlib.rc_context({"font.family": [_font()], "font.size": 8, "text.color": _INK, "text.parse_math": False}):
        fig = plt.figure(figsize=(W, H), dpi=600)
        fig.set_facecolor("white")
        ph = ch * inch / H
        y0 = 0.29
        for k, (p, pair) in enumerate(zip(panels, crops)):
            mid = (k + 0.5) / n
            cw = pair[0].shape[1]
            pw = cw * inch / W
            fig.text(mid, 0.92, p["label"], ha="center", va="center", fontsize=8, weight="semibold")
            for j, (q, word, colour) in enumerate(((pair[0], "estimated", _BLUE), (pair[1], "true", _INK2))):
                x0 = mid - pw - gap / W / 2 if j == 0 else mid + gap / W / 2
                ax = fig.add_axes((x0, y0, pw, ph))
                ax.imshow(q, extent=(0, cw, 0, ch), aspect="equal", interpolation="antialiased")
                ax.set(xlim=(0, cw), ylim=(0, ch))
                ax.set_axis_off()
                fig.text(x0 + pw / 2, y0 - 0.03, word, ha="center", va="top", fontsize=7, color=colour)
                if k == n - 1 and j == 1:
                    bar = 10 * PX_PER_NM
                    ax.plot([cw - bar, cw], [ch * 1.3] * 2, color=_INK, lw=1.0, clip_on=False, solid_capstyle="butt")
                    ax.text(cw - bar - 0.04 * cw, ch * 1.3, "10 nm", ha="right", va="center", fontsize=7, clip_on=False)
            fig.text(mid, 0.075, f"error {p['err']:.1f} nm", ha="center", va="center", fontsize=7.5, color=_BLUE, weight="semibold")
        for k in range(1, n):
            fig.add_artist(plt.Line2D([k / n] * 2, [0.05, 0.98], color="#dddddd", lw=0.5))
        fig.savefig(out, dpi=600, facecolor="white")
        plt.close(fig)


def main():
    cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else None
    if cache and cache.exists():
        sets = json.loads(cache.with_suffix(".json").read_text())
        z = np.load(cache)
        for name, d in sets.items():
            for q in ("map", "relief", "px", "after", "where", "K", "err"):
                d[q] = z[f"{name}|{q}"]
        from copilot.learned.free_shape import recentred
    else:
        sets = make_sets(max(2, (os.cpu_count() or 4) - 4))
        recentred = score(sets)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **{f"{name}|{q}": np.asarray(d[q]) for name, d in sets.items() for q in ("map", "relief", "px", "after", "where", "K", "err")})
            cache.with_suffix(".json").write_text(json.dumps({name: {"info": d["info"]} for name, d in sets.items()}))

    held = json.loads(HELDOUT.read_text())
    lines = [f"Figure fig_tip_gallery.png: estimated beside true tip, held-out set of t13 ({WEIGHTS.relative_to(ROOT).as_posix()}).",
             "Per kind the window nearest to the MEDIAN error of that kind; rank 1 = smallest error. Error: the held-out table's",
             "(mean |drawn - true| after the best sideways shift, both cut at the scene's height range). Made by make_fig_tip_gallery.py.", ""]
    for name, d in sets.items():
        mine, theirs = float(np.mean(d["err"])), held[name]["error_nm"]["network"]
        lines.append(f"set check: {name}: n {len(d['err'])}, mean {mine:.4f} nm, held-out json {theirs:.4f} nm")
        assert len(d["err"]) == held[name]["n"] and abs(mine - theirs) < 2e-3, (name, mine, theirs)
    lines.append("")

    org = sets[ORGANISERS]["info"]
    kinds = [("faceted pyramid (never trained)", PYRAMID, np.arange(len(sets[PYRAMID]["err"])), "all windows of the set"),
             ("double tip", ORGANISERS, np.array([i for i, x in enumerate(org) if x["second_apex"]]), "true tip has a second apex"),
             ("blunted or fractured", ORGANISERS, np.array([i for i, x in enumerate(org) if x["cls"] in ("gradual_blunting", "abrupt_fracture")
                                                            and not x["delivered"] and not x["second_apex"]]), "class gradual_blunting or abrupt_fracture, tip not the delivered one"),
             ("lopsided (demo scene, new tip)", DEMO, np.arange(len(sets[DEMO]["err"])), "all 30 scans, 128 lines after the alarm")]
    panels = []
    for label, name, idx, rule in kinds:
        d = sets[name]
        i, rank, n, med = median_pick(d["err"], idx)
        s, a, b = (int(v) for v in d["where"][i])
        where = f"demo seed {s}, line {a} ({a - T.ALARM + 1} lines after the alarm)" if name == DEMO else f"stream {s}, job {a}, window {b} (sim.windows)"
        extra = "" if d["info"] is None else f"; class {org[i]['cls']}, true tip {org[i]['tip']}"
        e = d["err"][idx]
        lines += [f"{label.replace(chr(10), ' ')}: set '{name}', windows where {rule}: n {n}; errors min {e.min():.2f}, median {med:.2f}, "
                  f"mean {e.mean():.2f}, max {e.max():.2f} nm",
                  f"    shown: {where}; pixel {float(d['px'][i]):g} nm, {int(d['after'][i])} lines since the change, height range {float(d['relief'][i]):.1f} nm"
                  f"{extra}; error {d['err'][i]:.3f} nm, rank {rank} of {n}", ""]
        panels.append(dict(label=label, est=recentred(d["K"][i]), true=np.asarray(d["map"][i], np.float32), px=float(d["px"][i]),
                           relief=float(d["relief"][i]), err=float(d["err"][i])))
    NOTE.write_text("\n".join(lines), "utf-8")
    print("\n".join(lines))
    draw(panels)
    draw([p for p in panels if p["label"] != "double tip"], NO_DOUBLE)                # variant: the users decide
    print(f"wrote {OUT}\nwrote {NO_DOUBLE}\nwrote {NOTE}")
    from PIL import Image
    with Image.open(OUT) as im:
        assert im.size[0] >= 4000, im.size
    print("all checks passed")


if __name__ == "__main__":
    main()
