# SPDX-License-Identifier: MIT
"""Unit and integration tests for scripts/reconstruct_3d_pes.py (synthetic, dashboard, and isolated TipVoxel path)."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/reconstruct_3d_pes.py"
DASH_SCRIPT = ROOT / "scripts/build_review_dashboard.py"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("reconstruct_3d_pes_mod", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_uniform_schedule_serialization_has_256_numeric_commands() -> None:
    mod = _load_cli_module()
    sched = mod.serialize_uniform_schedule()
    assert len(sched) == 256
    for step in sched:
        assert isinstance(step["x_a"], float) and 1.0 <= step["x_a"] <= 18.9
        assert isinstance(step["y_a"], float) and 1.0 <= step["y_a"] <= 18.9
        assert isinstance(step["z_a"], float) and 0.1 <= step["z_a"] <= 29.0
        assert isinstance(step["dwell_s"], float) and math.isclose(step["dwell_s"], 0.05)
    assert math.isclose(sum(s["dwell_s"] for s in sched), 12.8, rel_tol=0.0, abs_tol=1e-9)


def test_synthetic_replay_outputs_3d_pes_and_builds_dashboard(tmp_path: Path) -> None:
    out_dir = tmp_path / "replay"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--mode", "synthetic", "--seed", "0", "--noise-scale", "0.0", "--out", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(ROOT),
    )
    assert "3D FM-AFM PES Reconstruction Summary" in proc.stdout

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "synthetic"
    assert summary["acquisition_budget_s"] == 12.8
    assert summary["plot_slice_z_a"] == 0.50
    assert summary["dynamics_inversion_total_reduction_pct"] > 30.0
    assert summary["pi90_coverage_convention"]["all_grid_n"] == 97061
    assert summary["pi90_coverage_convention"]["interior_n"] == 96100

    by_method = {row["method"]: row for row in summary["methods"]}
    assert set(by_method) == {
        "uniform_no_inversion",
        "uniform_4x4_tik",
        "coarse_to_fine_physics",
        "adaptive_z_physics",
        "physics_gp_adaptive_z",
    }
    assert by_method["uniform_4x4_tik"]["total_nrmse"] < by_method["uniform_no_inversion"]["total_nrmse"]
    gp = by_method["physics_gp_adaptive_z"]
    assert gp["pi90_total_coverage_all_grid"] is not None
    assert gp["pi90_total_coverage_interior"] is not None
    # Benchmark all-grid convention includes z=29 A (961/97061 uncovered), so all_grid <= interior
    assert gp["pi90_total_coverage_all_grid"] <= gp["pi90_total_coverage_interior"] <= 1.0

    with np.load(out_dir / "pes_3d_fields.npz") as npz:
        for key in (
            "truth_u_total_ev",
            "truth_u_apex_ev",
            "truth_u_bulk_ev",
            "uniform_tik_u_total_ev",
            "full_depth_adapt_xy_u_total_ev",
            "full_depth_adapt_xy_u_apex_ev",
            "full_depth_adapt_xy_u_bulk_ev",
            "adaptive_physics_u_total_ev",
            "adaptive_physics_u_apex_ev",
            "adaptive_physics_u_bulk_ev",
            "physics_gp_u_total_ev",
            "physics_gp_u_apex_ev",
            "physics_gp_u_bulk_ev",
            "physics_gp_pi90_halfwidth_total_ev",
        ):
            arr = npz[key]
            assert arr.shape == (31, 31, 101)
            assert np.all(np.isfinite(arr))

    assert (out_dir / "pes_reconstruction_summary.png").stat().st_size > 10_000
    assert (out_dir / "results.json").is_file()

    # Verify Reviewer Dashboard builds cleanly directly from runs/replay
    dash_html = tmp_path / "review.html"
    subprocess.run(
        [sys.executable, str(DASH_SCRIPT), str(out_dir), "-o", str(dash_html)],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(ROOT),
    )
    assert dash_html.is_file() and dash_html.stat().st_size > 5_000


def test_real_copc_path_end_to_end_with_stub_tipvoxel(tmp_path: Path) -> None:
    """Verify isolated -X pycache_prefix TipVoxel import, preserved anchor reset, 256 paid steps, and all 5 gauges."""
    stub_repo = tmp_path / "TipVoxel"
    stub_repo.mkdir(parents=True)
    (stub_repo / "TipVoxel_API.py").write_text(
        """from dataclasses import dataclass
import math


@dataclass
class _Rec:
    measurement_index: int
    time_s: float
    dwell_s: float
    command_x_a: float
    command_y_a: float
    command_z_a: float
    frequency_shift_hz: float
    current_na: float
    amplitude_pm: float
    phase_error_rad: float


class Simulator:
    def __init__(self, hdf5_path, **kwargs):
        self.hdf5_path = hdf5_path
        self.idx = 0
        self.t = 0.0

    def _df(self, x, y, z):
        bulk = -12.0 / ((z + 4.5) ** 2)
        apex = -4.0 * math.exp(-z / 1.2) * (1.0 + 0.25 * math.cos(0.3 * x) * math.cos(0.3 * y))
        return float(bulk + apex)

    def reset(self, x, y, z):
        self.idx = 0
        self.t = 0.0
        return _Rec(0, 0.0, 0.0, float(x), float(y), float(z), self._df(x, y, z), 0.001, 40.0, 0.0)

    def measure(self, x, y, z, dwell_s):
        assert isinstance(x, (int, float)) and isinstance(y, (int, float))
        assert isinstance(z, (int, float)) and isinstance(dwell_s, (int, float))
        self.idx += 1
        self.t += float(dwell_s)
        return _Rec(
            self.idx, self.t, float(dwell_s), float(x), float(y), float(z),
            self._df(x, y, z), float(0.05 * math.exp(-1.1 * z)), 40.0, 0.0005,
        )
""",
        encoding="utf-8",
    )
    fake_h5 = tmp_path / "stub_copc.h5"
    fake_h5.write_bytes(b"stub-hdf5-for-isolated-tipvoxel-test")

    mod = _load_cli_module()
    out_dir = tmp_path / "real_out"
    res = mod.run_real_copc_demo(
        hdf5_path=fake_h5, tipvoxel_dir=stub_repo, out_dir=out_dir, skip_sha256_check=True
    )
    assert res["mode"] == "real-copc"
    for label in ("Uniform grid (Tikhonov)", "Full-depth adaptive XY"):
        entry = res["strategies"][label]
        assert entry["n_resets"] == 1
        assert entry["n_paid_measurements"] == 256
        variants = entry["gauges_sensitivity_only"]["variants"]
        assert set(variants) == {
            "bulk_p1",
            "bulk_p2",
            "bare_au_wang",
            "raw_sj_D_shift_mean",
            "raw_sj_unshifted_closest",
        }
        assert all(variants[k]["status"] == "ok" for k in variants)

    with np.load(out_dir / "real_copc_pes_3d.npz") as npz:
        for key in (
            "uniform_tik_u_total_ev",
            "uniform_tik_u_apex_ev",
            "uniform_tik_u_bulk_ev",
            "full_depth_adapt_xy_u_total_ev",
            "full_depth_adapt_xy_u_apex_ev",
            "full_depth_adapt_xy_u_bulk_ev",
        ):
            assert npz[key].shape == (31, 31, 101)
            assert np.all(np.isfinite(npz[key]))


def test_real_copc_mode_fails_closed_when_external_inputs_absent(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mode",
            "real-copc",
            "--hdf5",
            str(tmp_path / "missing.h5"),
            "--tipvoxel",
            str(tmp_path / "missing_tipvoxel"),
            "--out",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert proc.returncode != 0
    assert "make fetch-eval" in (proc.stderr + proc.stdout)
