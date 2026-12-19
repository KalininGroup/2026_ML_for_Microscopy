"""Live tip estimates on the demo surface (our loop, constant 3 Hz, 512 x 512, change at line 200): how far from the true tip?

    conda run -n microhack python results/track_b/live_tip_seeds.py 300 324 > results/track_b/live_tip_seeds_300_323.txt

Per damage type, medians over the seeds [quartiles] of the tip error (`tip_compare.tip_error_nm`, nm) at lines after the
change: track T's `LiveTipMap` beside "the tip is still as delivered". And the image error of the lines from the change to the
end against the true surface (`tip_compare.image_error_nm`, nm, as on the viewer's page "check against the truth"): as recorded,
with the fresh tip
removed from all lines (what one gets without any tip estimate), with track T's maps removed as the viewer does it (`TipRemover`: each 16-line block with its own map), with the true tip removed.
Simulation only. `fracture` is the demo's own damage (radius 2 -> 15 nm); double tips and debris as in damage_kinds.py.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from copilot import contracts as c
KINDS, LINES, CHANGE = ("fracture", "double", "debris", "none"), (143, 191, 207, 223, 255, 303, 351, 399, 495), 200
def job(a):
    kind, seed = a
    import torch; torch.set_num_threads(2)
    from copilot.learned.tip_map import LiveTipMap
    from copilot.mcp.real import spike_surface
    from copilot.samples.scan import sample_world
    from copilot.viewer.replay import _levelled
    from copilot.viewer.scan_view import ScanView
    from copilot.viewer.tip_compare import TipRemover, image_error_nm, tip_error_nm
    from damage_kinds import TIPS
    new = {"fracture": lambda r: c.TipParams(radius_nm=15.0), "none": lambda r: c.NOMINAL_TIP}.get(kind) or TIPS[kind]
    new = new(np.random.default_rng([seed, 9]))
    s = spike_surface((512, 512), 1.0, seed, 1)
    tips = [c.NOMINAL_TIP] * CHANGE + [new] * (512 - CHANGE)
    w = sample_world(s, tips, pixel_size_nm=1.0, line_rate_hz=3.0, scan_seed=seed)
    depth = float(np.ptp(np.percentile(s, [0.1, 99.9])))
    live, view = LiveTipMap(), ScanView(); live.reset(w.header); view.update([w.header])
    while (rec := w.step()) is not None:
        view.update([r for r in (rec, live.step(rec)) if r is not None])
    maps = {m.line: m for m in view.tip_maps}
    err = [(tip_error_nm(maps[k], tips[k], 1.0, depth), tip_error_nm(c.NOMINAL_TIP, tips[k], 1.0, depth)) for k in LINES]
    error = lambda z: image_error_nm(z, s, CHANGE, 512)
    def removed(tip_of_line, events=()):
        v = ScanView(); v.update([w.header]); v.height_trace[:] = view.height_trace; v.lines_done = 512
        v.events, v.tips = list(events), tip_of_line; return error(TipRemover().update(v))
    return kind, seed, err, (error(_levelled(view.height_trace)), removed([c.NOMINAL_TIP] * 512), error(TipRemover().update(view)),
                             removed(tips, [c.TipEvent(line=CHANGE)]))
if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(6) as p: rows = list(p.map(job, [(k, s) for k in KINDS for s in range(a, b)]))
    q = lambda x: "{1:.1f} [{0:.1f}, {2:.1f}]".format(*np.percentile(x, [25, 50, 75]))
    for k in KINDS:
        z = [r for r in rows if r[0] == k]; e = np.array([r[2] for r in z]); h = np.array([r[3] for r in z])
        print(f"{k}, {len(z)} scans: tip error in nm, network map | as delivered | scans where the map is closer")
        for i, line in enumerate(LINES):
            print(f"  line {line}: {q(e[:, i, 0])} | {q(e[:, i, 1])} | {int((e[:, i, 0] < e[:, i, 1]).sum())}")
        print(f"  image error, lines {CHANGE}-511, nm: recorded {q(h[:, 0])} | fresh tip removed {q(h[:, 1])} | maps removed {q(h[:, 2])} (better than the fresh tip in {int((h[:, 2] < h[:, 1]).sum())}) | true tip removed {q(h[:, 3])}")
