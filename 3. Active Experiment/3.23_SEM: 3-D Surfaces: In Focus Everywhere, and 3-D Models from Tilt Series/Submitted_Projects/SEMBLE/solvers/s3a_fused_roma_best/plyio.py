"""ASCII point-cloud PLY, the same layout the twin's own writer gives (team copy: solvers may not import the twin)."""
import numpy as np


def save_ply(path, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                "end_header\n" % len(pts))
        np.savetxt(f, pts, fmt="%.4f")
