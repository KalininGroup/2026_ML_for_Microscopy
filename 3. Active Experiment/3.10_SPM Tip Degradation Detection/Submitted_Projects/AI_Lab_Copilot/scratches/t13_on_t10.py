"""Track T, t13 on t10's test set, with t10's own code for the windows and the score (`scratches/t10_map.py`, unchanged).

    python scratches/t13_on_t10.py prepare [--workers 2]             # simulate t10's test windows once, to F:/track_t13/t10set (CPU)
    python scratches/t13_on_t10.py score <checkpoint>                # writes results/track_t/t13_on_t10.json

Rule (t10): a second apex counts as found if the drawn map has a separate peak at most 4 nm below the apex with a dip of at least 0.5 nm
on the straight way to it; placed right = within 5 nm of the true shift. Check that the set is t10's: t3 must give t10's step-0 numbers.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if sys.argv[1:2] == ["prepare"] or __name__ != "__main__":
    os.environ["NUMBA_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

import t10_map as t10                                                # noqa: E402
import t9_overnight as t9                                            # noqa: E402
from t13_free_shape import ROOT, low_priority                        # noqa: E402

SET = Path("F:/track_t13/t10set")
TE = ["tune", "tune_sparse", "train", "train_sparse"]


def prepare(workers):
    SET.mkdir(parents=True, exist_ok=True)
    low_priority()
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=low_priority) as ex:
        jobs = [(*j, 12) for j in t10.entries(TE, (3,), "test", 600, 3)]               # as in t10_map.main
        for a in range(0, len(jobs), 50):
            f = SET / f"double_{a:04d}.pt"
            if not f.is_file():
                rows = [r for rs in ex.map(t10.double_windows, jobs[a:a + 50]) for r in rs]
                torch.save(t10.stack(rows, extra=True), f)
            print(f"{a + 50} of {len(jobs)} double-tip scans, {time.time() - t0:.0f} s", flush=True)
        for cls, name in ((0, "tip unchanged"), (1, "blunted"), (2, "fractured"), (4, "debris")):
            rows = [r for rs in ex.map(t10.plain_windows, t10.entries(["tune", "tune_sparse"], (cls,), "test", 80, 10 + cls)) for r in rs]
            torch.save(t10.stack(rows[:600]), SET / f"neg_{name}.pt")
    torch.save(t9.demo_set([6, *range(400, 424)]), SET / "demo.pt")
    print("prepared", flush=True)


class Free(torch.nn.Module):
    """The t13 network with the call t10's score uses: mean with the mirrored window, highest point at the centre, as in LiveFreeShape."""

    def __init__(self, path):
        super().__init__()
        from copilot.learned import free_shape as fs
        self.fs, self.net = fs, fs.load(path, t10.DEV)

    def forward(self, x, px):
        with torch.autocast("cuda", enabled=False):
            k = 0.5 * (self.net(x, px)["kernel"] + self.net(x.flip(3).flip(1), px)["kernel"].flip(2))
        return {"kernel": torch.from_numpy(np.stack([self.fs.recentred(m) for m in k.float().cpu().numpy()]))}


def score(path):
    torch.backends.mha.set_fastpath_enabled(False)
    parts = [torch.load(f, weights_only=False) for f in sorted(SET.glob("double_*.pt"))]
    ev = {"double": {k: (np.concatenate if isinstance(parts[0][k], np.ndarray) else torch.cat)([p[k] for p in parts]) for k in parts[0]},
          "negatives": {n: torch.load(SET / f"neg_{n}.pt", weights_only=False) for n in ("tip unchanged", "blunted", "fractured", "debris")},
          "demo": torch.load(SET / "demo.pt", weights_only=False)}
    del parts
    t3 = t10.TipNetDense().to(t10.DEV)
    sd = torch.load(ROOT / "copilot/learned/models/t3_doubletip.pt", weights_only=True)
    t3.load_state_dict(sd.get("model", sd))
    res = {"about": __doc__, "t3 (check: t10's step 0)": t10.evaluate(t3, ev), "t13 free shape": t10.evaluate(Free(path), ev, final=True)}
    was = json.loads((ROOT / "results/track_t/t10_map.json").read_text())["history"]
    for k in ("separable all", "bulge all", "edge all", "nothing all"):
        assert res["t3 (check: t10's step 0)"][k]["n"] == was[0][k]["n"], k
    (ROOT / "results/track_t/t13_on_t10.json").write_text(json.dumps(res, indent=1))
    for name, r in (("t3 now", res["t3 (check: t10's step 0)"]), ("t10 step 0", was[0]), ("t10 final", was[-1]), ("t13", res["t13 free shape"])):
        print(f"{name}\n    {t10.fmt(r)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2)
    else:
        score(sys.argv[2])
