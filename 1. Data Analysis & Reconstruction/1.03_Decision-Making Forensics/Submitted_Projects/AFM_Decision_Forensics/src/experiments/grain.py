"""Tests a fine-texture ('grain') feature on top of the round-3 formula."""

import numpy as np

from src.data.feature_table import load_table, standardized
from src.data.loading import PATCH, agent_image
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import ROUND2, WALL_SHAPE

_FY, _FX = np.mgrid[-10:10, -10:10]
_R = np.hypot(_FY, _FX)
_WINDOW = np.outer(np.hanning(PATCH), np.hanning(PATCH))


def grain(patch: np.ndarray) -> float:
    power = np.abs(np.fft.fftshift(np.fft.fft2((patch - patch.mean()) * _WINDOW))) ** 2
    return power[_R >= 7].sum() / max(power[_R >= 1].sum(), 1e-12)


if __name__ == "__main__":
    table = load_table()
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    values = {(r, c): grain(image[r : r + PATCH, c : c + PATCH].astype(float)) for r, c in windows.itertuples(index=False)}
    table["grain"] = [values[(r, c)] for r, c in zip(table["row"], table["col"])]
    table["mean^2"] = standardized(table, ["mean"])["mean"] ** 2
    base = ROUND2 + WALL_SHAPE
    sets = {"round3": base, "+grain": base + ["grain"], "+grain +mean²": base + ["grain", "mean^2"]}
    save_and_print(compare_feature_sets(table, sets), "grain")
