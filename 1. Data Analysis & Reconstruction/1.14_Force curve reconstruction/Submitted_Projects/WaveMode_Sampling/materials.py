"""Compare the two phases of each blend, and the files recorded at different settings.

Usage: python materials.py <name> [<name> ...]   (run detect.py for each first)

In every file the curves are split into two groups by how hard the surface holds the tip
(2-means on relative adhesion after ringing removal). The files differ in scan size, speed,
day and settings, not only in temperature, so a temperature effect counts only if it is
larger than the spread between repeats at the same temperature.
"""
import json
import re
import sys

import numpy as np

import detect
from contact import wavemode as W

# local name -> part of the file name in Nanosurf's folder that carries the temperature
FOLDER_NAMES = {"ps_ldpe_104": "_104.875deg", "ps_ldpe_106": "_106.0deg", "ps_ldpe_106b": "_106.0deg",
                "ps_ldpe_106c": "_106.0deg", "ps_ldpe_95a": "_95.41deg", "ps_ldpe_95b": "_95.41deg",
                "ps_ldpe_96": "_96.47deg"}


def name_in_folder(name):
    return FOLDER_NAMES.get(name, "")


def split(v):
    """One-dimensional 2-means; True marks the stickier group."""
    lo, hi = np.percentile(v, [20, 80])
    for _ in range(50):
        g = np.abs(v - hi) < np.abs(v - lo)
        lo, hi = v[~g].mean(), v[g].mean()
    return g


def main(names):
    out = {}
    for name in names:
        real, probe = W.load(name)
        meta = json.load(open(f"data/{name}.json"))
        scores = json.load(open(f"results/{name}.json"))
        ns = probe["samples"]
        us = 1e6 / probe["fm"] / ns
        _, free = detect.drive_stats(real["forward"], ns)
        pred = np.load(f"results/{name}_real.npz")
        x = np.concatenate([real["forward"], real["backward"]])
        y, _ = W.remove_drive(W.inverse_force(x, probe), free)
        stick = -y[:, ns // 2 : int(0.85 * ns)].min(1)  # relative adhesion
        group = split(stick)
        ours = np.concatenate([pred["forward"], pred["backward"]])
        lo, hi = int(0.25 * ns), int(0.8 * ns)
        to_peak = (lo + y[:, lo:hi].argmax(1) - ours) * us  # contact to peak force
        # is the split real? distance between group means, and whether neighbours agree
        spread = np.sqrt((stick[group].var() + stick[~group].var()) / 2)
        lines = group.reshape(2 * probe["lines"], -1)
        temp = re.search(r"_([\d.]+)deg", name_in_folder(name))
        out[name] = dict(
            nominal_temperature_from_filename=round(float(temp[1]), 1) if temp else None,
            recorded=meta.get("created"), scan_range=meta.get("rect_axis_range"),
            tap_khz=probe["fm"] / 1e3, tap_over_resonance=probe["fm"] / probe["f0"],
            lines_per_direction=probe["lines"],
            simulated_median_us=scores["test"]["net_physics"]["median_us"],
            unseen_law_median_us=scores["unseen_law"]["net_physics"]["median_us"],
            fwd_bwd_median_us=scores["real_fwd_bwd_median_us"],
            flagged_real=scores["real_flagged_share"]["any"],
            flagged_in_simulation=scores["test"]["flagged_share"],
            group_separation=float((stick[group].mean() - stick[~group].mean()) / spread),
            neighbours_same_group=float((lines[:, 1:] == lines[:, :-1]).mean()),
            stickier_share=float(group.mean()),
            contact_to_peak_us=dict(less_sticky=float(np.median(to_peak[~group])),
                                    stickier=float(np.median(to_peak[group]))),
        )
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open("results/materials.json", "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1:])
