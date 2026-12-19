"""Both alarm models on track B's demo scene (copilot/mcp/real.py), with the tip change and without it.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d10_demo_scene.py [NAME=MODEL.npz:LEVEL ...]

Seeds 300-323 (track B's table) and 48 others (500-547), scene sizes 512 and 1024, tip 2 -> 15 nm at line 200; the same scans without a change give the false
alarms. A found scan alarms at or after line 200. Alarm only, no planner, constant speed. Writes <data>/d2/d10_demo_scene.md.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import d2_mixed as d  # first: sets the DLL folder
from d2_mixed import np, te

from copilot import contracts as c
from copilot.mcp.real import real_scene

MODELS = {m: (te.MODEL.with_name(f"model_{m}.npz"), te.OLD_LEVELS[f"model_{m}.npz"]) for m in ("v1", "v2")}
for _arg in sys.argv[1:]:  # workers get the same arguments
    _name, _rest = _arg.split("=", 1)
    MODELS[_name] = (d.Path(_rest.rsplit(":", 1)[0]), float(_rest.rsplit(":", 1)[1]))
SETS = {"300-323": range(300, 324), "500-547": range(500, 548)}
CHANGE = 200


def job(key: tuple[int, int, bool]) -> tuple:
    """Final and per-line p of both models on one scan."""
    size, seed, broken = key
    world = real_scene(n_lines=size, n_px=size, change_line=CHANGE if broken else size - 1, seed=seed)(0)
    dets = {}
    for m, (path, _) in MODELS.items():
        dets[m] = te.TipEventDetector({"pixel_size_nm": world.header.pixel_size_nm, "n_columns": size})
        model = te.load_model(path)
        dets[m]._det, dets[m]._cls, dets[m]._smooth = model["det"], model["cls"], model["smooth"]
    p = {m: np.zeros(size) for m in MODELS}
    for y in range(size - 1):  # the unbroken twin changes only on the last line, which is not read
        rec = world.step(c.Action(line=y, line_rate_hz=3.0))
        for m, det in dets.items():
            p[m][y] = det.step(y, rec.height_trace, rec.height_retrace)[0]
    return key, p


def main() -> None:
    keys = [(size, s, b) for size in (512, 1024) for seeds in SETS.values() for s in seeds for b in (True, False)]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, keys))
    first = lambda p, tau: int(np.argmax(p >= tau)) if (p >= tau).any() else -1
    out = ["| Size | seeds | model | level | alarms without a change | too early | missed | found | median delay |", "|---|---|---|---|---|---|---|---|---|"]
    for size in (512, 1024):
        for title, seeds in SETS.items():
            for m, (_, level) in MODELS.items():
                clean = np.array([res[size, s, False][m].max() for s in seeds])
                # second row: level just above all but 1 of 24 clean scans, the same strictness for every model
                for tau, note in ((level, ""), (float(np.nextafter(np.sort(clean)[-1 - len(clean) // 24], 2)), " (1 in 24 clean scans)")):
                    hit = [first(res[size, s, True][m], tau) for s in seeds]
                    good = [h - CHANGE for h in hit if h >= CHANGE]
                    out.append(f"| {size} | {title} | {m} | {tau:.3f}{note} | {(clean >= tau).sum()} of {clean.size} | {sum(0 <= h < CHANGE for h in hit)} | "
                               f"{sum(h < 0 for h in hit)} | {len(good)} of {len(hit)} | {np.median(good) if good else '-'} |")
    (d.OUT / "d10_demo_scene.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
