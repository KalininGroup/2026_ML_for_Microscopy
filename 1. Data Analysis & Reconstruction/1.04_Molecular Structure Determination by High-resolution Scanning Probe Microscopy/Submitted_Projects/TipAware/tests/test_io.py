"""Pruebas del lector GXSM. Requiere el dataset de Zenodo en data/raw (se salta si no está)."""
from pathlib import Path

import numpy as np
import pytest

from afmstruct.io import parse_name, read_gxsm

F = Path(__file__).parents[1] / "data/raw/zenodo_18891055/MurchisonAcetonHRAFMMaps/M1/Cu111-Ar5x-600-Xp-McBSP-Freq.nc"


def test_parse_name():
    d = parse_name("Cu111-Ar5x-600-Xp-McBSP-Freq.nc")
    assert d["scan"] == 600 and d["channel"] == "Xp-McBSP-Freq"


@pytest.mark.skipif(not F.exists(), reason="dataset no descargado")
def test_read_freq_matches_metadata():
    im = read_gxsm(F)
    assert im.unit == "Hz"
    assert im.data.shape == (330, 330)
    # píxel coherente con rango/n: 45 Å / 329 intervalos = 0,13678 Å (valor dx del archivo)
    assert np.isclose(im.meta["dx_A"], 45.0 / 329, rtol=1e-4)
    assert np.isclose(abs(im.x_A[1] - im.x_A[0]), im.meta["dx_A"], rtol=1e-4)
    assert im.meta["bias_V"] == pytest.approx(0.02)
    # Δf físico en el rango típico de HR-AFM (decenas de Hz), no en cuentas crudas
    assert -100 < np.median(im.data) < 100


@pytest.mark.skipif(not F.exists(), reason="dataset no descargado")
def test_fresh_window_is_where_topo_equals_setpoint():
    """El barrido 615 de M1 (altura constante) tiene una ventana rectangular llena con Topo == z_setpoint."""
    t = read_gxsm(F.with_name("Cu111-Ar5x-615-M-Xp-Topo.nc"))
    assert t.unit == "Å" and t.meta["z_servo_CP"] == 0
    m = np.abs(t.data - t.meta["z_setpoint_A"]) < 0.002
    ys, xs = np.where(m)
    assert m.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) > 0.999  # faltan 2 px de 44690
    assert 0.3 < m.mean() < 0.5


VP = F.parent.parent / "M4" / "Cu111-Ar5x-748-VP002-VP.vpdata"


@pytest.mark.skipif(not VP.exists(), reason="dataset no descargado")
def test_read_vpdata_matches_header():
    from afmstruct.vpdata import read_vpdata
    c = read_vpdata(VP)
    assert len(c.data) == c.meta["n_declarado"] == 3200
    assert c.meta["scan"] == 748 and c.meta["vp"] == 2 and c.meta["bias_V"] == pytest.approx(0.02)
    assert {"Zmon (Å)", "ADC0-I (pA)", "McBSP Freq (Hz)"} <= set(c.data.columns)
    assert c.data["Zmon (Å)"].iloc[0] == pytest.approx(40.997, abs=1e-3)       # primer dato de la tabla
    assert 15 < c.data["Zmon (Å)"].max() - c.data["Zmon (Å)"].min() < 25       # recorrido de unos 20 Å
