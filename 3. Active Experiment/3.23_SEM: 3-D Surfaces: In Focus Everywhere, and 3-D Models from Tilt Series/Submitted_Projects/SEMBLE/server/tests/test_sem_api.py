"""Connect to GeminiSEM routes. No microscope is used: the twin's port is one where nothing listens."""
import json

import pytest

from test_runs_api import make_run, runs_env  # noqa: F401


@pytest.fixture
def offline(monkeypatch, runs_env):  # noqa: F811
    monkeypatch.setenv("SEM_BACKEND", "edmore")
    monkeypatch.setenv("SEM_PORT", "1")
    return runs_env


def test_presets_follow_the_challenge_tasks(client, offline):
    from app.sem_api import load_presets
    from bench.env import mlm3
    mlm3()
    from mlm3.sem.score import S2_TASKS, S3_TASKS
    p = load_presets()
    assert set(p["s2"]) == set(S2_TASKS) and set(p["s3"]) == set(S3_TASKS)
    for task, T in S2_TASKS.items():
        q = p["s2"][task]
        assert (q["kv"], q["mag"], q["target_nm"]) == (T["eht_kv"], T["mag"], T["target_nm"])
        assert q["sample"] == T["specimen"] and q["aperture_um"] >= 20
    for task, T in S3_TASKS.items():
        q = p["s3"][task]
        assert (q["sample"], q["region_um"], q["tau_nm"]) == (T["specimen"], T["roi_um"], T["tau_nm"])
    got = {q["task"]: q for q in client.get("/api/sem/presets?stage=s3").json()["presets"]}
    assert all(got[t]["solver"] == "s3_unified" for t in S3_TASKS)          # Teodora's unified pipeline, its own defaults
    assert client.get("/api/sem/presets?stage=s9").status_code == 400


def test_samples_per_stage(client, offline):
    s2 = client.get("/api/sem/samples?stage=s2").json()["samples"]
    assert {s["name"]: s["tasks"] for s in s2} == {"tin_balls": ["S2-a", "S2-b"], "paper": ["S2-c", "S2-d"]}
    s3 = client.get("/api/sem/samples?stage=s3").json()["samples"]
    assert [s["name"] for s in s3] == ["spheres", "cubes", "fracture", "pollen"]


def test_offline_microscope_is_reported_and_nothing_starts(client, offline):
    st = client.get("/api/sem/status").json()
    assert st["ok"] is False and "not reachable" in st["error"] and st["busy"] is None
    r = client.post("/api/sem/acquire", json={"task": "S2-a", "seed": 3})
    assert r.status_code == 503 and "not reachable" in r.json()["error"]
    assert client.get("/api/runs").json()["runs"] == []
    assert client.post("/api/sem/acquire", json={"task": "S9-x"}).status_code == 400


def test_busy_and_cancel(client, offline):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rid = make_run(offline, status="running", created=now)
    d = offline / "S2-a" / "s2_stack_baseline" / "20261215T100000Z_seed3"
    info = json.loads((d / "run.json").read_text())
    (d / "run.json").write_text(json.dumps({**info, "source": "sem"}))
    (d / "progress.json").write_text(json.dumps({"n_frames": 2, "planned_frames": 7, "step": "recording"}))
    st = client.get("/api/sem/status").json()
    assert st["ok"] is True and st["busy"]["run_id"] == rid      # busy: the microscope is not asked again
    r = client.post("/api/sem/acquire", json={"task": "S2-b", "seed": 3})
    assert r.status_code == 409 and "busy with S2-a" in r.json()["error"]
    live = client.get(f"/api/runs/{rid}").json()
    assert live["progress"]["n_frames"] == 2 and live["cancel_requested"] is False
    assert client.post(f"/api/runs/{rid}/cancel").status_code == 200 and (d / "cancel").is_file()
    assert client.get(f"/api/runs/{rid}").json()["cancel_requested"] is True
    done = make_run(offline, task="S2-b")
    assert client.post(f"/api/runs/{done}/cancel").status_code == 409
    assert client.post("/api/runs/nope/cancel").status_code == 404


def test_each_task_runs_only_its_default(client, offline):
    from app.sem_api import _with_params, load_presets, locked_solver
    s2 = {a["name"]: a for a in client.get("/api/sem/algorithms?stage=s2").json()["algorithms"]}
    assert list(s2) == ["s2_cd_liza_diameterj", "s2_tin_fast"]                                     # "offered"
    assert s2["s2_tin_fast"]["label"] == "S2 Tin Balls" and s2["s2_cd_liza_diameterj"]["label"] == "S2 Silk Paper"
    assert all(a["default"] for a in s2.values())
    presets = load_presets()["s2"]
    assert [presets[t]["solver"] for t in ("S2-a", "S2-b", "S2-c", "S2-d")] == ["s2_tin_fast"] * 2 + ["s2_cd_liza_diameterj"] * 2
    s3 = {a["name"]: a for a in client.get("/api/sem/algorithms?stage=s3").json()["algorithms"]}
    assert list(s3) == ["s3_unified"] and s3["s3_unified"]["label"] == "S3 3D"
    assert client.get("/api/sem/algorithms?stage=x").status_code == 400
    # the preset's own algorithm, named or not; any other is refused
    p = load_presets()
    full = _with_params("S3-b", p["s3"]["S3-b"])
    assert full["solver"] == "s3_unified" and full["solver_label"] == "S3 3D"
    assert _with_params("S3-b", p["s3"]["S3-b"], "s3_unified")["solver"] == "s3_unified"
    for other in ("s3_topview_baseline", "s3_tilt_series", "nope"):
        with pytest.raises(ValueError, match="runs only s3_unified"):
            _with_params("S3-b", p["s3"]["S3-b"], other)
    with pytest.raises(ValueError, match="runs only s2_tin_fast"):
        _with_params("S2-a", p["s2"]["S2-a"], "petar_notechnicalskill")
    assert locked_solver("S2-c") == "s2_cd_liza_diameterj" and locked_solver("S2-c", "s2_cd_liza_diameterj")
    with pytest.raises(ValueError, match="unknown task"):
        locked_solver("S9-z")
    with pytest.raises(ValueError, match="unknown parameter"):
        _with_params("S2-a", p["s2"]["S2-a"], None, {"window_px": 3})
    r = client.post("/api/sem/acquire", json={"task": "S2-a", "seed": 3, "solver": "petar_notechnicalskill"})
    assert r.status_code == 400 and "runs only s2_tin_fast" in r.json()["error"]


def test_two_microscopes_run_side_by_side(client, offline, monkeypatch):
    """SEM_PORTS lists the twins. Each acquisition takes a free one; busy only when all are taken."""
    from datetime import datetime, timezone
    from app import runs_api, sem_api
    from bench import backends
    monkeypatch.setenv("SEM_PORTS", "8400, 8500")
    assert backends.ports() == [8400, 8500] and runs_api.pool_width() == 2
    monkeypatch.setattr(backends, "status", lambda b=None, timeout=20.0, port=None: {
        "backend": "edmore", "label": "twin", "ok": True, "error": None, "host": "127.0.0.1", "port": port})
    submitted = []

    class Pool:
        def submit(self, fn, d):
            submitted.append(d)

            class F:
                def add_done_callback(self, cb): pass
            return F()
    monkeypatch.setattr(runs_api, "bench_pool", lambda app: Pool())
    st = client.get("/api/sem/status").json()
    assert (st["free"], st["total"], st["busy"]) == (2, 2, None)
    r1 = client.post("/api/sem/acquire", json={"task": "S2-a", "seed": 3})
    assert r1.status_code == 200, r1.text
    st = client.get("/api/sem/status").json()
    assert (st["free"], st["ok"], st["busy"]) == (1, True, None)          # one working, one free: not busy
    assert [bool(m["busy"]) for m in st["microscopes"]] == [True, False]
    r2 = client.post("/api/sem/acquire", json={"task": "S2-c", "seed": 4})
    assert r2.status_code == 200, r2.text
    ports = [client.get(f"/api/runs/{r.json()['run_id']}").json()["microscope"]["port"] for r in (r1, r2)]
    assert ports == [8400, 8500] and len(submitted) == 2                   # each got its own twin
    r3 = client.post("/api/sem/acquire", json={"task": "S2-b", "seed": 5})
    assert r3.status_code == 409 and "All 2 microscopes are busy" in r3.json()["error"]
    st = client.get("/api/sem/status").json()
    assert st["free"] == 0 and st["busy"]["run_id"] == r1.json()["run_id"]
    # the run on a twin waits for that twin's lock, not for the other one
    import inspect
    assert ".bench.%d.lock" in inspect.getsource(runs_api.run_job)


def test_s3_default_is_teodoras_unified():
    from app.sem_api import load_presets
    assert {t: p["solver"] for t, p in load_presets()["s3"].items()} == {t: "s3_unified" for t in ("S3-a", "S3-b", "S3-c", "S3-d")}
