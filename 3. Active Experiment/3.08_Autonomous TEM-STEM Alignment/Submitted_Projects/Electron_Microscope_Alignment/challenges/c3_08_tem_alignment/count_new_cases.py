"""The count of README, Result 2: submission.corrector as it is, on abTEM series of 3 nm carbon that were never used to tune it.

python robust_submission.py make FOLDER 111 112 ...        images of the film that repeats: ideal, with movement, with a spread of focus (abtem 1.1, no torch)
python independent_test.py make FOLDER wide 111 112 ...    images of the film that does not repeat
python count_new_cases.py FOLDER 111 112 ...               needs torch, coarse8.pt and a GPU; no time limit

Harder conditions, not part of the count: the same command with --only NAME, where NAME is one of MORE below. Images for "focus steps x 1.22":
python robust_submission.py make_steps FOLDER 121 122 ...  the microscope's true focus steps are 1.22 times the ones the program asks for

Prints COUNT | condition | case | error | aligned | unexplained share of the contrast | seconds | error of the network | misfit of each fit tried | error of the ten aberrations.
Error = largest phase error inside 30 mrad in units of pi/4 (below 1 = aligned); the focus is counted from the middle of the film. Noise: counts per pixel of an
evenly lit detector. The truth is read only here, after the corrector has answered."""
import math
import sys
import time
from pathlib import Path

import numpy as np

from independent_test import Images, phase
from robust_submission import noisy

COND = {"ideal": ("rob0", 0), "1000 counts": ("rob0", 1000), "movement 0.3 A": ("rob1", 10000), "focus spread 3 nm": ("rob2", 10000), "not repeating": ("wide", 0)}
MORE = {"300 counts": ("rob0", 300), "10 nm": ("rob4", 0), "focus steps x 1.22": ("steps", 0)}

if __name__ == "__main__":
    import submission as sub
    from ronch_sim import Ronchigram
    mask = Ronchigram("cpu").mask.numpy(); u = np.linspace(-.03, .03, 121); ty, tx = np.meshgrid(u, u, indexing="ij"); inside = np.hypot(tx, ty) <= .03
    err = lambda d: np.abs(phase(d, tx, ty)[inside]).max() / (math.pi / 4)
    args = sys.argv[2:]; i = args.index("--only") if "--only" in args else len(args); only = args[i + 1:]; todo = {k: MORE[k] for k in only} or COND
    for c in map(int, args[:i]):
        for cond, (stem, dose) in todo.items():
            d = np.load(Path(sys.argv[1]) / f"{stem}_{c}.npz"); true = d["p"] + (5. if cond == "10 nm" else 1.5) * np.eye(10)[0]; x = noisy(d["x"], dose, np.random.default_rng(8500 + c))
            sub.BUDGET_S = 1e4; sub.T0 = t = time.time(); log = []
            rough, best, res = sub.corrector(Images(x), log); p = best.cpu().numpy().astype(float)[:10]; sig = np.sqrt(np.clip(x, 0, None))[:, mask].var(1).mean()
            print(f"COUNT|{cond}|{c}|{err(p - true):.2f}|{int(err(p - true) <= 1)}|{res / sig:.3f}|{time.time() - t:.0f}|net {err(rough[0].cpu().numpy().astype(float)[:10] - true):.1f}|"
                  + " ".join(f"{a if isinstance(a, str) else round(a, 2)}:{b / sig:.3f}" for a, b in log) + "|" + str(np.round(p - true, 2).tolist()), flush=True)
