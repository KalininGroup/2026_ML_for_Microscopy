import numpy as np
import pytest
from scipy import ndimage

from corrscope import figures, register

pytestmark = pytest.mark.smoke


def surface(n=120, seed=0):
    return ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), 5) * 50


def test_undo_shift_puts_a_registered_map_back():
    z = surface()
    back = figures.undo_shift(register.shift_map(z, -7, 21), (-7, 21))
    inside = np.isfinite(back)
    assert 0.5 < inside.mean() < 1.0 and np.array_equal(back[inside], z[inside])


def test_classes_are_named_by_what_they_are_not_by_their_number():
    classes = np.array([[0.0, 1.0, 2.0, np.nan]])
    channel = np.array([[5.0, 1.0, 3.0, 9.0]])          # label 1 is lowest, label 0 highest
    assert figures.names_by_rank(classes, channel, ["low", "mid", "high"]) == ["high", "low", "mid"]


def test_every_figure_is_drawn_from_synthetic_arrays(tmp_path):
    z = surface()
    afm = register.shift_map(z, -7, 21)                     # NaN border, as in a real stack
    classes = (z > 0).astype(float)
    classes[:10] = np.nan                                   # a class map that does not cover the field
    rng = np.random.default_rng(1)
    truth = rng.gamma(2.0, size=200)
    made = {
        "registration": figures.registration(np.abs(z), afm, (-7, 21), pixel_um=0.1),
        "height": figures.height_comparison(1.5 * afm + 0.01 * rng.normal(size=z.shape), afm, pixel_um=0.1),
        "classes": figures.class_maps({"a": (z, classes, figures.names_by_rank(classes, z, ["low", "high"]), "z")}),
        "plan": figures.capture_curves({"a": {"truth": truth, "good": truth + rng.normal(size=200), "poor": rng.random(200)}}),
    }
    assert [len(f.axes) for f in made.values()] == [3, 4, 2, 1]   # the height figure carries a colour bar
    for name, fig in made.items():
        fig.savefig(tmp_path / f"{name}.png", dpi=60)
        assert (tmp_path / f"{name}.png").stat().st_size > 2000
