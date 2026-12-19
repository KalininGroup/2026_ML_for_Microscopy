import json
import sys
from datetime import datetime, timezone

import pytest

from app import config


@pytest.fixture
def runs_env(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_RUNS_DIR", str(tmp_path / "runs"))
    sys.path.insert(0, str(config.REPO_ROOT))
    return tmp_path / "runs"


def make_run(root, task="S2-a", solver="s2_stack_baseline", seed=3, status="done", created=None, stamp=None):
    stamp = stamp or "20261215T100000Z"
    d = root / task / solver / f"{stamp}_seed{seed}"
    (d / "result").mkdir(parents=True)
    (d / "result" / "image.png").write_bytes(b"png")
    info = {"run_id": f"{stamp}_{task}_{solver}_seed{seed}", "task": task, "solver": solver, "seed": seed,
            "status": status, "score": {"score": 0.05}, "created": created or "2026-12-15T10:00:00+00:00", "params": {}}
    (d / "run.json").write_text(json.dumps(info))
    return info["run_id"]


def test_solvers(client, runs_env):
    names = {s["name"]: s for s in client.get("/api/solvers").json()["solvers"]}
    assert set(names) == {"s2_tin_fast", "s2_cd_liza_diameterj", "s3_unified"}      # the preset defaults only
    assert names["s3_unified"]["tasks"] == ["S3"]


def test_list_get_files(client, runs_env):
    rid = make_run(runs_env)
    make_run(runs_env, task="S2-b")
    assert len(client.get("/api/runs").json()["runs"]) == 2
    assert [r["run_id"] for r in client.get("/api/runs?task=S2-a").json()["runs"]] == [rid]
    assert client.get(f"/api/runs/{rid}").json()["status"] == "done"
    r = client.get(f"/api/runs/{rid}/files/result/image.png")
    assert r.status_code == 200 and r.content == b"png" and r.headers["cache-control"] == "no-cache"
    assert client.get(f"/api/runs/{rid}/files/../../run.json").status_code in (404,)
    assert client.get(f"/api/runs/{rid}/files/nope.png").status_code == 404
    assert client.get("/api/runs/bogus").status_code == 404


def test_running_files_not_cached(client, runs_env):
    rid = make_run(runs_env, status="running")
    assert client.get(f"/api/runs/{rid}/files/result/image.png").headers["cache-control"] == "no-store"


def test_start_validates(client, runs_env):
    assert client.post("/api/runs/start", json={"solver": "nope", "task": "S2-a"}).status_code == 400
    r = client.post("/api/runs/start", json={"solver": "s2_stack_baseline", "task": "S2-a"})
    assert r.status_code == 400 and "runs only s2_tin_fast" in r.json()["error"]
    assert client.post("/api/runs/start", json={"solver": "s2_tin_fast", "task": "S3-a"}).status_code == 400
    assert client.post("/api/runs/start", json={"task": "S9-z"}).status_code == 400
    r = client.post("/api/runs/start", json={"solver": "s2_tin_fast", "task": "S2-a", "params": {"x": 1}})
    assert r.status_code == 400


class FakePool:
    """Stands in for the bench pool so no real run starts."""

    def __init__(self):
        self.submitted = []

    def submit(self, fn, *args):
        from concurrent.futures import Future
        self.submitted.append(args)
        return Future()                 # never finishes, like a run still in the queue


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def test_secret_seed_is_refused_up_front(client, runs_env):
    r = client.post("/api/runs/start", json={"task": "S2-a", "seed": 1000})
    assert r.status_code == 400 and "practice seed" in r.json()["error"]


def test_run_cap(client, runs_env, monkeypatch):
    from app import runs_api
    pool = FakePool()
    monkeypatch.setattr(runs_api, "bench_pool", lambda app: pool)
    monkeypatch.setattr(runs_api, "MAX_ACTIVE_RUNS", 2)
    make_run(runs_env, status="queued", created=now_iso(), stamp="20261215T100001Z")
    make_run(runs_env, status="running", created=now_iso(), stamp="20261215T100002Z")
    r = client.post("/api/runs/start", json={"solver": "s2_tin_fast", "task": "S2-a"})
    assert r.status_code == 429 and "limit is 2" in r.json()["error"] and not pool.submitted


def test_stale_and_finished_runs_do_not_count(client, runs_env, monkeypatch):
    from app import runs_api
    pool = FakePool()
    monkeypatch.setattr(runs_api, "bench_pool", lambda app: pool)
    monkeypatch.setattr(runs_api, "MAX_ACTIVE_RUNS", 1)
    make_run(runs_env, status="running", created="2026-12-15T00:00:00+00:00", stamp="20261215T100001Z")  # old crash
    make_run(runs_env, status="done", created=now_iso(), stamp="20261215T100002Z")
    r = client.post("/api/runs/start", json={"task": "S2-a"})
    assert r.status_code == 200 and len(pool.submitted) == 1


def test_recover_interrupted_runs(runs_env):
    from app import runs_api
    a = make_run(runs_env, status="running", created=now_iso(), stamp="20261215T100001Z")
    b = make_run(runs_env, status="queued", created=now_iso(), stamp="20261215T100002Z")
    c = make_run(runs_env, status="done", stamp="20261215T100003Z")
    assert runs_api.recover_interrupted() == 2
    from bench import run
    for rid, want in ((a, "failed"), (b, "failed"), (c, "done")):
        assert run.read_run(run.run_dir_of(rid))["status"] == want
    assert "restart" in run.read_run(run.run_dir_of(a))["error"]


def test_worker_crash_marks_the_run_failed(runs_env):
    """A crash outside execute_run (e.g. an ImportError in the worker) must not leave the run queued for ever."""
    from concurrent.futures import Future
    from app import runs_api
    from bench import run
    rid = make_run(runs_env, status="queued", created=now_iso())
    d = run.run_dir_of(rid)
    fut = Future()
    fut.add_done_callback(runs_api.mark_failed_on_crash(str(d)))
    fut.set_exception(ImportError("No module named 'fcntl'"))
    info = run.read_run(d)
    assert info["status"] == "failed" and "ImportError" in info["error"] and "fcntl" in info["error"]


def test_crash_callback_leaves_finished_and_cancelled_runs_alone(runs_env):
    from concurrent.futures import Future
    from app import runs_api
    from bench import run
    done = run.run_dir_of(make_run(runs_env, status="done", stamp="20261215T100001Z"))
    fut = Future()
    fut.add_done_callback(runs_api.mark_failed_on_crash(str(done)))
    fut.set_exception(RuntimeError("late"))
    assert run.read_run(done)["status"] == "done"
    queued = run.run_dir_of(make_run(runs_env, status="queued", created=now_iso(), stamp="20261215T100002Z"))
    fut = Future()
    fut.add_done_callback(runs_api.mark_failed_on_crash(str(queued)))
    fut.cancel()
    assert run.read_run(queued)["status"] == "queued"


def test_exclusive_lock_is_released(tmp_path):
    from app import runs_api
    lock = tmp_path / ".bench.lock"
    for _ in range(2):                              # a second holder gets it once the first block ends
        with open(lock, "w") as f, runs_api._exclusive_lock(f):
            pass


def test_bench_pool_is_separate_from_the_job_pool(client):
    from app import runs_api
    app = client.app
    pool = runs_api.bench_pool(app)
    try:
        assert pool is not app.state.pool and pool._max_workers == 1
        assert runs_api.bench_pool(app) is pool            # made once
    finally:
        runs_api.shutdown_bench_pool(app)


def test_old_run_gets_height_range_for_the_legend(client, runs_env):
    import numpy as np
    rid = make_run(runs_env)
    d = next(runs_env.rglob("run.json")).parent
    np.save(d / "result" / "height_um.npy", np.linspace(-1.0, 3.0, 10000).reshape(100, 100).astype(np.float32))
    lo, hi = client.get(f"/api/runs/{rid}").json()["color_ranges"]["height_um"]
    assert abs(lo - (-0.96)) < 0.01 and abs(hi - 2.96) < 0.01          # 1st and 99th percentile
    stored = json.loads((d / "run.json").read_text())
    assert "color_ranges" not in stored                                # read-only: the record on disk is unchanged


def test_run_without_height_file_has_no_range(client, runs_env):
    rid = make_run(runs_env, task="S2-b")
    assert "color_ranges" not in client.get(f"/api/runs/{rid}").json()


def _write_maps(runs_env):
    import numpy as np
    d = next(runs_env.rglob("run.json")).parent / "result"
    h = np.linspace(0.0, 4.0, 60).reshape(6, 10).astype(np.float32)
    np.save(d / "height_um.npy", h)
    np.save(d / "focus_wd_mm.npy", (5.8 - h * 1e-3).astype(np.float32))
    return h


def test_wd_preview_pixel_and_ranges(client, runs_env):
    rid = make_run(runs_env)
    h = _write_maps(runs_env)
    info = client.get(f"/api/runs/{rid}").json()
    assert "wd_mm" in info["color_ranges"] and "height_um" in info["color_ranges"]
    r = client.get(f"/api/runs/{rid}/wd_preview.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    lv = info["color_ranges"]["wd_levels"]
    assert len(lv) == 40 and len({l["color"] for l in lv}) == 40 and lv == sorted(lv, key=lambda l: l["mm"])
    p = client.get(f"/api/runs/{rid}/pixel?x=3&y=2").json()
    assert abs(p["height_um"] - float(h[2, 3])) < 1e-5 and abs(p["focus_wd_mm"] - (5.8 - float(h[2, 3]) * 1e-3)) < 1e-5
    assert client.get(f"/api/runs/{rid}/pixel?x=99&y=2").status_code == 400


def test_pixel_without_maps_is_404(client, runs_env):
    rid = make_run(runs_env)
    assert client.get(f"/api/runs/{rid}/pixel?x=1&y=1").status_code == 404
    assert client.get(f"/api/runs/{rid}/wd_preview.png").status_code == 404


def test_wd_map_is_discrete_one_colour_per_working_distance(client, runs_env):
    import io
    import numpy as np
    from PIL import Image
    rid = make_run(runs_env)
    d = next(runs_env.rglob("run.json")).parent / "result"
    levels = np.array([5.80, 5.81, 5.82, 5.83], np.float32)
    wd = levels[np.arange(24).reshape(4, 6) % 4]
    np.save(d / "height_um.npy", np.zeros((4, 6), np.float32))
    np.save(d / "focus_wd_mm.npy", wd)
    info = client.get(f"/api/runs/{rid}").json()
    assert [l["mm"] for l in info["color_ranges"]["wd_levels"]] == [5.8, 5.81, 5.82, 5.83]
    img = np.array(Image.open(io.BytesIO(client.get(f"/api/runs/{rid}/wd_preview.png").content)).convert("RGB"))
    colours = {tuple(c) for c in img.reshape(-1, 3)}
    assert len(colours) == 4                                              # exactly one colour per level
    assert all(img[i, j].tolist() == img[0, j].tolist() for i in range(4) for j in range(6) if wd[i, j] == wd[0, j])


def test_legend_lists_every_recorded_frame_and_marks_unused_ones(client, runs_env):
    import io
    import numpy as np
    from PIL import Image
    rid = make_run(runs_env)
    rd = next(runs_env.rglob("run.json")).parent
    stack = [5.80, 5.81, 5.82, 5.83, 5.84]                       # five frames recorded, the map only uses three
    frames = [{"file": f"f{i}.png", "wd_mm": w} for i, w in enumerate(stack)] + [{"file": "scored.png", "wd_mm": 5.82}]
    (rd / "meta.json").write_text(json.dumps({"frames": frames}))   # the last entry is the scored grab, not the stack
    np.save(rd / "result" / "height_um.npy", np.zeros((4, 6), np.float32))
    np.save(rd / "result" / "focus_wd_mm.npy", np.array([5.81, 5.82, 5.83] * 8, np.float32).reshape(4, 6))
    lv = client.get(f"/api/runs/{rid}").json()["color_ranges"]["wd_levels"]
    assert [l["mm"] for l in lv] == stack
    assert [l["share"] > 0 for l in lv] == [False, True, True, True, False]
    assert abs(sum(l["share"] for l in lv) - 1.0) < 1e-3
    img = np.array(Image.open(io.BytesIO(client.get(f"/api/runs/{rid}/wd_preview.png").content)).convert("RGB"))
    assert len({tuple(c) for c in img.reshape(-1, 3)}) == 3
    assert {tuple(c) for c in img.reshape(-1, 3)} <= {tuple(int(l["color"][i:i + 2], 16) for i in (1, 3, 5)) for l in lv}
