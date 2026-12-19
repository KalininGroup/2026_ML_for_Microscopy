"""Frames of the organisers' NOMAD set: description and reference image from the 16 patch files of a frame."""
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from mlm3 import hrtem_desc as hd, hrtem_nxs as nx

TEST = "s06027"                                        # this realisation of every specimen is never trained on


def frames(root, test):
    g = defaultdict(list)
    for f in sorted(Path(root).glob("*/*.nxs")):
        g[re.sub(r"_p\d+_\d+$", "", f.stem)].append(f)
    return {k: v for k, v in g.items() if ("_%s_" % TEST in k) == test}


def description(p, full=False):
    """The description of the frame that patch p belongs to; full: with maps and mesoscale image, as a generator gets it."""
    fr, o = p["frame"], p["frame_optics"]
    d = (hd.describe if full else hd.frame_description)(p["spec"], fr["x_nm"], fr["y_nm"], fr["n"], fr["px_nm"], None, o["kv"], o["cs_mm"], o["defocus_nm"])
    d["sample"] = p["sample"]
    return d


def truth(files):
    T, seen = np.full((1024, 1024), np.nan, np.float32), None
    for f in files:
        p = nx.read_patch(f); i, j = p["patch"]["i0"], p["patch"]["j0"]; T[i:i + 256, j:j + 256] = p["atomic"]; seen = p
    assert np.isfinite(T).all(), files[0]
    return T, seen
