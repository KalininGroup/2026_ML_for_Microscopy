"""Measures the distance from each pick to the nearest polarization boundary in the Phase channel, picks vs candidates."""

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.filters import threshold_otsu

from src.data.feature_table import load_table
from src.data.loading import PATCH, SHORT, TRACES, load_scan
from src.experiments.common import save_and_print


def boundary_distance_map() -> np.ndarray:
    phase = load_scan()["Phase1"]
    state = phase > threshold_otsu(phase)
    boundary = state ^ binary_erosion(state) | ~state ^ binary_erosion(~state)
    return distance_transform_edt(~boundary)


def main() -> None:
    table = load_table()
    distance = boundary_distance_map()
    table["domain_depth"] = distance[table["row"] + PATCH // 2, table["col"] + PATCH // 2]
    rows = []
    for trace in TRACES:
        d = table[table["trace"] == trace]
        picked, offered = d.loc[d["selected"], "domain_depth"], d["domain_depth"]
        rows.append({"trace": SHORT[trace], "picked_median_px": picked.median(), "offered_median_px": offered.median(),
                     "picked_on_boundary_(<3px)": (picked < 3).mean(), "offered_on_boundary_(<3px)": (offered < 3).mean(),
                     "picked_deep_(>15px)": (picked > 15).mean(), "offered_deep_(>15px)": (offered > 15).mean()})
    save_and_print(pd.DataFrame(rows), "domain_depth")


if __name__ == "__main__":
    main()
