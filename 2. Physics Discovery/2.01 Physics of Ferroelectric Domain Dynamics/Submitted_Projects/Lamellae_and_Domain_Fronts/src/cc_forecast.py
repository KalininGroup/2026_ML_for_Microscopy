"""Apply the HH forecast recipe, unchanged, to CC frames 0-38. Training ends when half of the change is done.

Result: it overpredicts the area and does not beat uniform shrinking. Reported in the limits.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter as gf

from lamella_lib import steps
from scipy.ndimage import median_filter as mf

out = Path("cc_forecast")
out.mkdir(exist_ok=True)
d = np.load("CC_raw.npz")
X = np.stack([gf(x, 0.7) for x in d["X"][:39]])[:, 5:-5, 5:-5]
np.savez(out / "HH_cor.npz", X=X, V=d["V"][:39], t=d["t"][:39] / 60, H=d["H"][:39][:, 5:-5, 5:-5] * 1e9)
S = steps(np.stack([mf((x > 0).astype(np.uint8), 3) for x in X]).astype(int))[0]
area = S[:, 6:-6, 6:-6].sum((1, 2))
split = int(np.argmax(area <= (area[0] + area[-1]) / 2)) + 1
env = dict(os.environ, PIXEL_UM=str(4 / 256), TRAIN_FRAMES=str(split))
print("training frames:", split, flush=True)
subprocess.run([sys.executable, str(Path(__file__).with_name("blind_test.py"))], cwd=out, env=env, check=True)
