"""Demo animation: one validation scan streamed line by line, with the alarm firing.

    .\\py.cmd scripts\\make_demo_gif.py                    # scan_val_042 (abrupt fracture)
    .\\py.cmd scripts\\make_demo_gif.py scan_val_034       # any practice scan id

The scan is streamed through CombinedDetector exactly as in scoring; the frames only
draw what had been scanned at that line. The animation slows down around the alarm.
Needs results/metrics.json (run evaluate.py first) for the threshold.
Writes results/figures/demo_<scan id>.gif and a still of the last frame (.png).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import PillowWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.demo import LiveView, stream
from tipdet.io import load_manifest

EVERY = 16          # lines per frame away from the alarm
NEAR = 6            # every line is a frame this close to the true onset and the alarm
HOLD_ALARM, HOLD_END = 14, 30    # extra frames on the alarm line and on the last line
FPS = 12


def main():
    scan_id = sys.argv[1] if len(sys.argv) > 1 else "scan_val_042"
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["val_official_tau"]["tau"]
    entry = next(e for split in ("val", "train") for e in load_manifest(split) if e["scan_id"] == scan_id)
    onset = entry["label"]["onset_line"]
    view = LiveView(entry, tau, figsize=(10, 5.1), dpi=80)
    writer = PillowWriter(fps=FPS)
    out = paths.FIGURES / f"demo_{scan_id}.gif"
    with writer.saving(view.fig, str(out), dpi=80):
        for step in stream(entry):
            y = step["y"]
            fired = view.add(step)
            near = (onset >= 0 and abs(y - onset) <= NEAR) or (view.alarm is not None and y - view.alarm <= NEAR)
            last = y == view.n - 1
            if not (fired or near or last or y % EVERY == EVERY - 1):
                continue
            view.draw()
            for _ in range(1 + HOLD_ALARM * fired + HOLD_END * last):
                writer.grab_frame()
    view.fig.savefig(out.with_suffix(".png"), dpi=110)
    print(view.verdict())
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
