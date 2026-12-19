"""Helpers for exploratory practice sessions (practice ids only; the guarded client enforces that)."""
import json, re, time
from pathlib import Path

import numpy as np
from PIL import Image

from semhunt.client import connect
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace


def open_run(task, tag="lab", fresh=False, echo=False):
    """Open (or continue) the practice run of ``task``. ``fresh=True`` restarts it with the next seed."""
    c = connect()
    ch = c.challenge(task)
    out = Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + f"-{tag}-" + task)
    tr = Trace(out, echo=echo)
    t0 = time.monotonic()
    if fresh and ch["status"] != "available":
        s = c.restart(task)
    else:
        s = c.start(task)
    ch = c.challenge(task)
    json.dump(ch, open(out / "challenge.json", "w"), indent=1)
    t = Tracked(s, Limits.from_challenge(ch), tr, timing=ch["timing"], t0_wall=t0)
    t.out, t.ch, t.client = out, ch, c
    t.state()
    return t


def preview(img, path, lo=1, hi=99.5, size=None):
    a = img.astype(np.float64)
    p0, p1 = np.percentile(a, [lo, hi])
    b = np.clip((a - p0) / max(p1 - p0, 1) * 255, 0, 255).astype(np.uint8)
    im = Image.fromarray(b)
    if size:
        im = im.resize(size, Image.LANCZOS)
    im.save(path)
    return path


def panel_num(ro, key):
    m = re.search(r"≈\s*([-0-9.]+)", ro["panel"][key])
    return float(m.group(1)) if m else float("nan")
