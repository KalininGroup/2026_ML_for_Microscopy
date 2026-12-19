"""Autofocus probe: which illumination gives a clear contrast dip at true focus at the autofocus start (190000x)?

Uses the truth (allowed for the factory) to set the TRUE defocus, then measures the image contrast (raw std/mean and
smoothed std/mean, which ignores pixel noise) for several intensities and exposures. No LLM.
Run:  python factory_zava/factory/probes/autofocus_probe.py --seeds 525 522
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402,F401  (puts MLM3_Challenges, next to the team repo, on sys.path)
from mlm3 import skills  # noqa: E402
import runner  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402

DFS = (-3000, -1000, -300, 0, 300, 1000, 3000)


def measure(m, exp):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, exp).data.astype(float)[32:-32, 32:-32]
    mu = max(abs(im.mean()), 1e-9)
    return im.mean(), im.std() / mu, gaussian_filter(im, 2).std() / mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[525, 522])
    a = ap.parse_args()
    m = skills.connect(7524)
    t0 = time.time()
    for seed in a.seeds:
        runner.setup(m, "tem_autofocus", seed)
        f = m.optics.focusing.tem
        off = skills.metrics(m)["defocus_nm"] - float(f.defocus) * 1e9
        print(f"seed {seed}: start true defocus {skills.metrics(m)['defocus_nm']:+.0f} nm, "
              f"mag {m.optics.magnification.value.nominal:.0f}x")
        for inten in (0.30, 0.34, 0.36, 0.38, 0.40):
            for exp in (0.1, 0.3):
                m.optics.intensity = inten
                raw, smo, mus = [], [], []
                for d in DFS:
                    f.defocus = (-off + d) * 1e-9
                    mu, r, s = measure(m, exp)
                    raw.append(r); smo.append(s); mus.append(mu)
                smo = np.array(smo)
                edge = 0.5 * (smo[0] + smo[-1])
                best = DFS[int(np.argmin(smo))]
                dip = (edge - smo[3]) / edge * 100
                print(f"  i {inten:.2f} exp {exp:.1f}s  mean {np.mean(mus):6.0f}  smoothed: "
                      + "  ".join(f"{d:+5d}:{v:.4f}" for d, v in zip(DFS, smo))
                      + f"  | min at {best:+d} nm, dip {dip:+.1f} %", flush=True)
    runner.reset_twin(m)
    print(f"time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
