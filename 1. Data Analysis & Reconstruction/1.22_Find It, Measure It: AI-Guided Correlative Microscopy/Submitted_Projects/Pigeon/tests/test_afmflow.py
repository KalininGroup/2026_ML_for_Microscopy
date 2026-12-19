"""Fast tests: no dataset needed, except test_full_run which runs when PIGEON_DATA is set.

    pytest -q                          # unit tests (seconds)
    PIGEON_DATA=/path pytest -q -m data   # also run every field on the real data (minutes)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from afmflow.config import FIELDS
from afmflow.eds_bridge import afm_to_eds_grid, export_for_eds
from afmflow.io import Grid, resolve_base


# ---------------------------------------------------------------- config / paths
def test_config_has_no_absolute_paths():
    for name, cfg in FIELDS.items():
        assert not Path(cfg["base"]).is_absolute(), name
        assert ":" not in cfg["base"] and not cfg["base"].startswith(("/", "\\")), name


def test_resolve_base_direct_and_nested(tmp_path):
    (tmp_path / "A" / "data" / "Brass").mkdir(parents=True)
    assert resolve_base(tmp_path, "A/data/Brass") == tmp_path / "A" / "data" / "Brass"
    # different unzip layout: only the tail matches
    assert resolve_base(tmp_path, "Other_Zip_Name/Other/data/Brass") == tmp_path / "A" / "data" / "Brass"


def test_resolve_base_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset root not found"):
        resolve_base(tmp_path / "nope", "x/data/Brass")
    with pytest.raises(FileNotFoundError, match="not found under"):
        resolve_base(tmp_path, "x/data/Brass")
    (tmp_path / "1" / "data" / "Brass").mkdir(parents=True); (tmp_path / "2" / "data" / "Brass").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ambiguous"):
        resolve_base(tmp_path, "x/data/Brass")


def _run_cli(*args, env=None):
    e = {**os.environ, **(env or {})}; e.pop("PIGEON_DATA", None) if env is None else None
    return subprocess.run([sys.executable, str(SRC / "run_afm.py"), *args], capture_output=True, text=True, env=e)


def test_cli_without_root_fails_cleanly():
    r = _run_cli("--check")
    assert r.returncode != 0 and "PIGEON_DATA" in (r.stderr + r.stdout)


def test_cli_check_reports_missing_data(tmp_path):
    r = _run_cli("--root", str(tmp_path), "--check", "--fields", "brass")
    assert r.returncode == 2 and "ERR" in r.stdout and "Traceback" not in r.stderr


# ---------------------------------------------------------------- EDS bridge
def _fake(tmp_path, y_desc=True):
    g = Grid(10.0, -20.0, 0.05, 0.05, 400, 400)                 # 20 x 20 um reference grid
    yy, xx = np.mgrid[0:400, 0:400]
    h = (xx * 0.001).astype(float); m = np.ones_like(h, bool); m[:, :100] = False   # left quarter has no AFM
    xs = np.arange(10.25, 30, 0.5)                               # 0.5 um EDS cells
    ys = np.arange(-0.25 - 0.0, -20, -0.5)[::-1] if not y_desc else np.arange(-0.25, -20, -0.5)
    ys = ys - 0.0
    eds = dict(x_pixel=np.arange(len(xs)), y_pixel=np.arange(len(ys)), x_stage_sem_frame=xs, y_stage_sem_frame=ys + 0.0)
    return g, h, m, eds


def test_bridge_shapes_coverage_and_values(tmp_path):
    g, h, m, eds = _fake(tmp_path)
    eds["y_stage_sem_frame"] = np.arange(-19.75, 0, 0.5)         # inside y0..y0+20
    shape = (len(eds["y_pixel"]), len(eds["x_pixel"]))
    height, valid, cov = afm_to_eds_grid(h, m, g, eds, shape)
    assert height.shape == valid.shape == cov.shape == shape
    assert valid.sum() > 0 and not valid[:, 0].any()             # left cells uncovered -> invalid
    i = len(eds["x_pixel"]) // 2                                 # cell centre x -> expected mean height
    expected = (eds["x_stage_sem_frame"][i] - g.x0) / g.dx * 0.001
    assert np.nanmean(height[:, i]) == pytest.approx(expected, abs=0.002)


def test_bridge_export_matches_notebook04_contract(tmp_path):
    g, h, m, eds = _fake(tmp_path)
    eds["y_stage_sem_frame"] = np.arange(-0.25, -20, -0.5)       # descending axis
    field = tmp_path / "brass"; ex = field / "exports"; ex.mkdir(parents=True)
    np.save(ex / "afm_on_ref_grid_um.npy", np.where(m, h, np.nan).astype(np.float32)); np.save(ex / "afm_valid_mask_on_ref.npy", m)
    (ex / "registration.json").write_text(json.dumps(dict(field="brass", method="test", final="registration", ref_grid=g.as_dict())))
    np.savez(tmp_path / "03b.npz", **eds)
    export_for_eds(field, tmp_path / "03b.npz", tmp_path / "team")
    z = np.load(tmp_path / "team" / "afm_on_eds_grid.npz"); meta = json.loads((tmp_path / "team" / "afm_on_eds_grid.json").read_text())
    shape = (len(eds["y_pixel"]), len(eds["x_pixel"]))
    for k in ("x_pixel", "y_pixel", "x_stage_sem_frame", "y_stage_sem_frame"):
        assert np.array_equal(z[k], eds[k])                      # notebook 04 uses np.array_equal
    assert z["height"].shape == z["valid"].shape == shape and z["valid"].any()
    assert meta["height_unit"] in ("um", "nm") and meta["alignment_evidence"]


def test_bridge_refuses_disjoint_grids(tmp_path):
    g, h, m, eds = _fake(tmp_path)
    eds["x_stage_sem_frame"] = eds["x_stage_sem_frame"] * 1000   # wrong units -> no overlap
    field = tmp_path / "f"; ex = field / "exports"; ex.mkdir(parents=True)
    np.save(ex / "afm_on_ref_grid_um.npy", h); np.save(ex / "afm_valid_mask_on_ref.npy", m)
    (ex / "registration.json").write_text(json.dumps(dict(ref_grid=g.as_dict())))
    np.savez(tmp_path / "e.npz", **eds)
    with pytest.raises(RuntimeError, match="unit_scale"):
        export_for_eds(field, tmp_path / "e.npz", tmp_path / "team")


# ---------------------------------------------------------------- full run on real data
@pytest.mark.data
@pytest.mark.skipif(not os.environ.get("PIGEON_DATA"), reason="set PIGEON_DATA to run on the real dataset")
@pytest.mark.parametrize("field", list(FIELDS))
def test_full_run(field, tmp_path):
    r = _run_cli("--fields", field, "--fast", "--out", str(tmp_path), env={})
    assert r.returncode == 0, r.stderr[-3000:]
    import pandas as pd
    s = pd.read_csv(tmp_path / "summary_all_fields.csv")
    assert "error" not in s or s["error"].isna().all()
    assert (tmp_path / field / "decision_table.csv").exists()
    if FIELDS[field].get("afm_trace"):
        a = np.load(tmp_path / field / "exports" / "afm_on_ref_grid_um.npy")
        assert np.isfinite(a).mean() > 0.01, "AFM does not overlap the reference grid"
