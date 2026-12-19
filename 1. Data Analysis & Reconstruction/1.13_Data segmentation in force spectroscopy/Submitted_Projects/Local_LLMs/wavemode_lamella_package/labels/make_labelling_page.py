"""Make a web page for hand-labelling new patches, so the confidence can be recalibrated.

Usage:  python labels/make_labelling_page.py output_folder new_page.html scan1.nhf [scan2.nhf ...] [--per-scan 2] [--seed 1]

Use 5 µm scans (about 10 nm pixels). Open the page in Chrome or Edge, trace the lamellae, mark each patch finished
and download lamella_labels.json. Then run calibrate_confidence.py on that file.
Change --seed to get different patches. Include scans without lamellae: they teach the calibration what to ignore.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import segment_wavemode as S

SIZE, MARGIN = 96, 16      # labelled square and the context shown around it (pixels)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("output_folder")
    a.add_argument("page")
    a.add_argument("scans", nargs="+")
    a.add_argument("--per-scan", type=int, default=2)
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    rng, view, patches = np.random.default_rng(a.seed), SIZE + 2 * MARGIN, []
    for path in a.scans:
        r = S.segment_maps(S.load_maps(path, "Forward", Path(a.output_folder) / "cache"))
        if r["pixel_nm"] > 20:
            raise SystemExit(f"{path}: {r['pixel_nm']:.0f} nm pixels are too coarse to label. Use a 5 µm scan.")
        topo = S.inpaint(S.fill(r["topo"]), r["mask"])
        channels = {"Slope (cleaned)": r["slope_clean"], "Z-controller": r["zin"], "Topography": topo - gaussian_filter(topo, 25)}
        taken = []
        for _ in range(5000):
            if len(taken) == a.per_scan:
                break
            y, x = (int(v) for v in rng.integers(MARGIN, S.N - SIZE - MARGIN, 2))
            if r["mask"][y:y + SIZE, x:x + SIZE].mean() > 0.2 or any(abs(y - v) < SIZE + MARGIN and abs(x - q) < SIZE + MARGIN for v, q in taken):
                continue
            taken.append((y, x))
            images = {}
            for name, m in channels.items():
                box = np.s_[y - MARGIN:y + SIZE + MARGIN, x - MARGIN:x + SIZE + MARGIN]
                lo, hi = np.percentile(m[box][~r["mask"][box]], [1, 99.5])
                if name.startswith("Slope"):
                    hi = max(hi, lo + 0.08)                # keeps pure noise from being stretched into lines
                images[name] = base64.b64encode((np.clip((m[box] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)[::-1].tobytes()).decode()
            patches.append(dict(id=f"{r['height']:.0f}um_{Path(path).stem[-19:]}_{y}_{x}", scan=Path(path).stem, row=y, col=x, channels=images))
    data = dict(id=f"labels-{a.seed}-{len(patches)}-{patches[0]['id']}", size=SIZE, margin=MARGIN, view=view, patches=[patches[i] for i in rng.permutation(len(patches))])
    page = Path(__file__).with_name("labelling_template.html").read_text(encoding="utf-8")
    Path(a.page).write_text(page.replace("/*DATA*/null", json.dumps(data)), encoding="utf-8")
    print(f"{len(patches)} patches written to {a.page}")


if __name__ == "__main__":
    main()
