"""Exam mode (bench/exam.py) without a twin: run folders, seed rules, the organisers' result mapped to run.json."""
import json
import socket
import types

import pytest

from bench import eval as ev
from bench import exam, run
from conftest import needs_mlm3

SOLUTION = '''def _solver(name):
    raise NotImplementedError
def solve_s2(session):
    solver = _solver("s2_bottom_up")
    return solver.solve(session, {})
def solve_s3(session, out_path):
    from acquisition import run_s3
    run_s3.run(session, out_path)
'''


@pytest.fixture
def solution(tmp_path):
    p = tmp_path / "solution.py"
    p.write_text(SOLUTION)
    return p


def test_solution_solvers_read_without_import(solution, tmp_path):
    assert exam.solution_solvers(solution) == {"S2": "s2_bottom_up", "S3": "acquisition.run_s3"}
    other = tmp_path / "other.py"
    other.write_text("def solve_s2(session):\n    return {}\n")
    assert exam.solution_solvers(other) == {"S2": "solution.py"}


def test_run_record_names_the_hand_in_solver(solution, tmp_path):
    assert run.read_run(exam.prepare_exam_run(solution, "S2-c", 801, tmp_path))["hand_in_solver"] == "s2_bottom_up"


def test_hand_in_solver_per_task_from_the_table(tmp_path):
    p = tmp_path / "solution.py"
    p.write_text('S2_SOLVERS = {"S2-a": "s2_tin_fast", "S2-c": "s2_cd_liza_diameterj"}\nS3_SOLVER = "s3_unified"\n'
                 'def solve_s2(session):\n    return _solver(S2_SOLVERS[session.task])\n')
    assert exam.solution_solver_for_task(p, "S2-a") == "s2_tin_fast"
    assert exam.solution_solver_for_task(p, "S2-c") == "s2_cd_liza_diameterj"
    assert exam.solution_solver_for_task(p, "S3-b") == "s3_unified"


def test_the_team_hand_in_runs_the_app_presets():
    """solution.py at the repository root runs the same solver per task as the app (server/app/presets.json)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    presets = json.loads((root / "server" / "app" / "presets.json").read_text())
    for fam in ("s2", "s3"):
        for task, preset in presets[fam].items():
            assert exam.solution_solver_for_task(root / "solution.py", task) == preset["solver"], task


def test_prepare_exam_run(solution, tmp_path):
    d = exam.prepare_exam_run(solution, "S2-a", 800, tmp_path / "runs")
    info = run.read_run(d)
    assert info["mode"] == "exam" and info["split"] == "val" and info["status"] == "queued"
    assert info["time_limit_s"] == 5400.0 and info["backend"] == "edmore"
    assert run.run_id_parts(info["run_id"])[1:] == ("S2-a", "exam", 800)
    assert d.parent.name == "exam" and d.parent.parent.name == "S2-a"


def test_exam_seed_rules(solution, tmp_path):
    for bad in (1000, -1):
        with pytest.raises(ValueError, match="practice seed"):
            exam.prepare_exam_run(solution, "S2-a", bad, tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        exam.prepare_exam_run(solution, "S2-a", 950, tmp_path)
    exam.prepare_exam_run(solution, "S2-a", 950, tmp_path, allow_reserved=True)


def test_free_ports_skip_busy_ones():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        busy = s.getsockname()[1]
        ports = exam.free_ports(2, start=busy, step=1)
        assert busy not in ports and len(ports) == 2


def _fake_evaluate(result):
    def run_seed(solution, task, seed, backend, out_dir, time_limit_s, allow_secret, queue):
        queue.put(("started", 0.0))
        queue.put(("result", dict(result, task=task, seed=seed)))
    return types.SimpleNamespace(run_seed=run_seed)


@needs_mlm3
def test_execute_exam_maps_the_organisers_result(solution, tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "load_evaluate", lambda: _fake_evaluate(
        {"backend": "edmore", "score": 0.2, "in_focus_fraction": 1.0, "height_rms_nm": 300.0, "time_s": 45.0,
         "aperture_um": 20.0, "wall_s": 44.0, "instrument_s": 45.0}))
    d = exam.prepare_exam_run(solution, "S2-a", 800, tmp_path)
    info = exam.execute_exam(d, 18300)
    assert info["status"] == "done" and info["score"]["score"] == 0.2
    assert info["instrument_time_s"] == 45.0 and info["solve_wall_s"] == 44.0
    assert json.loads((d / "exam_result.json").read_text())["backend"] == "edmore"
    assert ev.episode_score(info) == 0.2


@needs_mlm3
def test_execute_exam_refuses_a_harness_fallback(solution, tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "load_evaluate", lambda: _fake_evaluate({"backend": "harness", "score": 0.3}))
    info = exam.execute_exam(exam.prepare_exam_run(solution, "S2-a", 800, tmp_path), 18300)
    assert info["status"] == "failed" and "not on the twin" in info["error"]
    assert ev.episode_score(info) == 0.0


@needs_mlm3
def test_execute_exam_keeps_the_solution_error(solution, tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "load_evaluate", lambda: _fake_evaluate(
        {"backend": "edmore", "score": 0.0, "error": "NotImplementedError: ", "traceback": "Traceback ..."}))
    d = exam.prepare_exam_run(solution, "S2-a", 800, tmp_path)
    info = exam.execute_exam(d, 18300)
    assert info["status"] == "failed" and "NotImplementedError" in info["error"]
    assert (d / "error.txt").is_file()


def test_exam_workers_leave_room_for_the_twin(monkeypatch):
    monkeypatch.setattr(ev, "total_ram_gb", lambda: 13.0)
    monkeypatch.setattr(ev.os, "cpu_count", lambda: 32)
    assert ev.default_workers(exam.PEAK_GB, 2 * ev.CORES_PER_EPISODE) == 2
    monkeypatch.setattr(ev, "total_ram_gb", lambda: 2000.0)
    monkeypatch.setattr(ev.os, "cpu_count", lambda: 192)
    assert ev.default_workers(exam.PEAK_GB, 2 * ev.CORES_PER_EPISODE) == 12


# ------------------------------------------------------------------------- the 20 um aperture rule in solution.py
class _ApTwin:
    """A SmartSEM stand-in with an aperture strip: DP_APERTURE index -> AP_APERTURESIZE."""
    APS = (20.0, 7.0, 10.0, 15.0, 30.0, 60.0, 120.0)

    def __init__(self, index=1):
        self.index, self.calls = index, []

    def Get(self, name, _v=0):
        return (0, self.APS[self.index] * 1e-6) if name == "AP_APERTURESIZE" else (0, None)

    def Set(self, name, value):
        self.calls.append((name, value))
        if name == "DP_APERTURE":
            self.index = int(value)
        return 0


def _load_solution():
    import importlib.util
    spec = importlib.util.spec_from_file_location("team_solution", run.REPO_ROOT / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aperture_guard_refuses_small_apertures():
    sol = _load_solution()
    twin = _ApTwin(index=0)
    g = sol._ApertureGuard(twin)
    for bad in (("DP_APERTURE", 1), ("DP_APERTURE", 3), ("AP_APERTURESIZE", 7e-6)):
        with pytest.raises(sol.ApertureError):
            g.Set(*bad)
    assert twin.calls == [] and twin.index == 0                  # refused before reaching the microscope
    g.Set("DP_APERTURE", 4)                                       # 30 um is fine
    g.Set("AP_WD", 5e-3)                                          # other settings pass through
    assert twin.calls == [("DP_APERTURE", 4), ("AP_WD", 5e-3)]
    assert g.Get("AP_APERTURESIZE", 0)[1] == pytest.approx(30e-6)


def test_ensure_min_aperture_fixes_the_twin_start():
    sol = _load_solution()
    twin = _ApTwin(index=1)                                       # the twin started at 7 um in our runs
    assert sol._ensure_min_aperture(twin) == pytest.approx(20.0) and twin.index == 0
    twin = _ApTwin(index=5)                                       # 60 um is allowed: left alone
    assert sol._ensure_min_aperture(twin) == pytest.approx(60.0) and twin.calls == []


def test_solve_s2_enforces_the_aperture_before_during_after(monkeypatch):
    sol = _load_solution()
    twin = _ApTwin(index=1)
    seen = {}

    class Solver:
        params = {}

        def solve(self, ep, params):
            seen["start_um"] = ep.session.twin.Get("AP_APERTURESIZE", 0)[1] * 1e6
            with pytest.raises(sol.ApertureError):
                ep.session.twin.Set("DP_APERTURE", 1)             # the guard is in place during the solve
            ep.session._session.twin.Set("DP_APERTURE", 2)        # simulate a bypass: 10 um at the end
            return {"image": 0, "focus_wd_mm": 0, "height_um": 0}

    monkeypatch.setattr(sol, "_solver", lambda name: Solver())
    out = sol.solve_s2(types.SimpleNamespace(twin=twin, task="S2-c", seed=801))
    assert seen["start_um"] == pytest.approx(20.0)
    assert twin.index == 0                                         # restored to 20 um after the solve
    assert set(out) == {"image", "focus_wd_mm", "height_um"}
