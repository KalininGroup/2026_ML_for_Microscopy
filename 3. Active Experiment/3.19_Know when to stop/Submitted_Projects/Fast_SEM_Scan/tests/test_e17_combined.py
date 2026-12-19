"""CPU checks of E17 (extra images + painted shells) on fabricated arrays."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e15_extra_images as ex  # noqa: E402
import e16_shells as sh  # noqa: E402
import e17_train as t17  # noqa: E402
from ours.augment import PatchSource  # noqa: E402
from ours.common import SETTINGS, VIEWS, training_target  # noqa: E402


@pytest.fixture(scope="module")
def parts():
    rng = np.random.default_rng(0)
    s = {**SETTINGS, "patch": 64, "norm_window": 256}
    lab = np.zeros((300, 320), bool)
    lab[40:180, 60:200] = True
    lab[220:260, 230:290] = True
    img = lambda: np.clip(np.where(lab, 90, 170) + rng.normal(0, 5, lab.shape), 0, 255).astype(np.uint8)
    targets = {"R": training_target(lab, s["band_radius_px"])}
    images = {("R", v): img() for v in VIEWS}
    extra = {7: img(), 8: img()}  # 7 is BSE, 8 is SE
    starter = sh.ShellPatchSource(images, targets, ["R"], s, 3, labels={"R": lab})
    plain = ex.extra_source(extra, {7: "R", 8: "R"}, targets, s, 3)
    shells = t17.extra_shell_source(starter, extra, {7: "R", 8: "R"}, [7], targets, s, 3)
    return starter, plain, shells, PatchSource(images, targets, ["R"], s, 3)


def test_extra_bse_painted_about_half_se_never_and_targets_unchanged(parts):
    _, plain, shells, _ = parts
    n = {"extra_7": [0, 0], "extra_8": [0, 0]}
    for i in range(1, 401, 2):
        key = plain.params(i)["roi"]
        (x0, y0), (x1, y1) = plain.sample(i), shells.sample(i)
        assert np.array_equal(y0, y1)
        painted = shells.decide(i) is not None
        n[key][0] += 1
        n[key][1] += painted
        if not painted:
            assert np.array_equal(x0, x1)
    assert n["extra_8"][1] == 0
    assert 0.3 < n["extra_7"][1] / n["extra_7"][0] < 0.7


def test_mixed_source_uses_shell_starter_on_even_indices(parts):
    starter, _, shells, plain_starter = parts
    mixed = ex.MixedPatchSource(starter, shells)
    for i in range(0, 60, 2):
        assert np.array_equal(mixed.sample(i)[0], starter.sample(i)[0])
        assert np.array_equal(mixed.sample(i)[1], plain_starter.sample(i)[1])
