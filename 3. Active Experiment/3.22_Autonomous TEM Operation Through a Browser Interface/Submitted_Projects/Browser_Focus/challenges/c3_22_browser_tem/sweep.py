"""The measurement made before the loop: does the picture on the screen carry the focus at all?

    python sweep.py measure FOLDER [EXPOSURE_NOTCHES MAG_NOTCHES]    # turn FOCUS from -150 to 150 nm by the label, keep every
                                                                     # picture; writes FOLDER/*.png (about 5 minutes)
    python sweep.py evaluate NAME=FOLDER:NM_PER_PX ...               # writes runs/sweeps.json
"""
import glob
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from focus_image import FocusEye, picture_contrast


def measure(folder, n_exp=0, n_mag=0):
    from agent import find_knob, load_lab
    from agent_image import LAB, open_camera, picture, read_label, read_scale
    from temsee import Sim
    Path(folder).mkdir(parents=True, exist_ok=True)
    sim = Sim(notch_px=120)                                    # even steps: 15 nm per notch
    try:
        load_lab(sim, LAB)
        xy = find_knob(sim, "FOCUS")
        box = open_camera(sim)
        for x, y, n in ((1352, 580, n_exp), (1087, 580, n_mag)):
            if n:
                sim.move(x, y)
                sim.wheel(n)
        print("nm per pixel: %.5f" % read_scale(sim, box))
        sim.move(*xy)
        v = read_label(sim, "FOCUS", xy)
        sim.wheel(1)
        sign = 1 if read_label(sim, "FOCUS", xy) > v else -1
        for target in range(-150, 151, 15):
            while abs(target - (v := read_label(sim, "FOCUS", xy))) > 7:
                sim.wheel(sign * int(np.clip(round((target - v) / 15), -20, 20)))
            cv2.imwrite("%s/f%+05.0f.png" % (folder, v), picture(sim, box, 3.0 * 1.9 ** max(n_exp, 0)))
    finally:
        sim.close()


def evaluate(items):
    out = {}
    for item in items:
        name, rest = item.split("=")
        folder, px = rest.rsplit(":", 1)
        eye, rows = FocusEye(float(px)), []
        for f in glob.glob(folder + "/f[+-]*.png"):
            pic = cv2.imread(f)[:397, :397]
            d, q = eye.defocus(pic)
            rows.append([float(re.search(r"f([+-]\d+)\.png", f).group(1)), round(d, 1), round(q, 3), round(picture_contrast(pic), 4)])
        rows.sort()
        a = np.array([r for r in rows if abs(r[0]) <= 150])
        diff = a[:, 1] - a[:, 0]
        print("%-28s %d settings within 150 nm: picture - label = %.1f nm, scatter %.1f nm (sd), range %.1f to %.1f" % (
            name, len(a), diff.mean(), diff.std(ddof=1), diff.min(), diff.max()))
        out[name] = dict(nm_per_px=float(px), columns=["label nm", "picture nm", "match", "contrast"], rows=rows)
    Path("runs/sweeps.json").write_text(json.dumps(out))


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], *map(int, sys.argv[3:5]))
    else:
        evaluate(sys.argv[2:])
