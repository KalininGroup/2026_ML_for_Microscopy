"""Twin tests: run only when the TEM-view checkout is vendored. @pytest.mark.twin."""

import sys
from pathlib import Path

import numpy as np
import pytest

from autopilot.instruments.tem import TemViewScope, _image

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.twin


def _connect():
    if not (REPO / "vendor" / "TEM-view" / "js" / "sim.js").exists():
        pytest.skip("TEM-view twin not vendored (see WP02)")
    sys.path.insert(0, str(REPO / "vendor" / "TEM-view-hackathon-2026" / "kit"))
    import temview_kit as tk

    return tk.connect()


@pytest.fixture(scope="module")
def scope():
    tem = _connect()
    tem.set(mode="tem", specimen="au", kV=200, defocus_nm=-60)
    yield TemViewScope(tem)
    tem.close()


def test_image_extraction_from_real_acquisition(scope):
    img = scope.acquire()
    assert img.shape == (224, 224)
    assert np.isfinite(img).all()
    assert img.std() > 0


def test_set_updates_state_and_microscope(scope):
    scope.set(defocus_nm=-45.0, a1_nm=5.0, a1_deg=30.0)
    state = scope.state()
    assert state["defocus_nm"] == pytest.approx(-45.0)
    assert state["a1_nm"] == pytest.approx(5.0)
    assert state["a1_deg"] == pytest.approx(30.0)
    ab = scope.tem.aberrations()
    assert ab["A1"] == pytest.approx(5.0)
    # the microscope's own public state agrees with the adapter
    assert scope.tem.state()["defocus_nm"] == pytest.approx(-45.0)


def test_unknown_knob_rejected(scope):
    with pytest.raises(KeyError):
        scope.set(beam_current=1.0)


def test_image_extraction_from_plain_shapes():
    arr = np.arange(16, dtype=float).reshape(4, 4)
    assert _image(arr) is not None
    assert _image({"image": arr}).shape == (4, 4)
    with pytest.raises(TypeError):
        _image({"nothing": 1})
