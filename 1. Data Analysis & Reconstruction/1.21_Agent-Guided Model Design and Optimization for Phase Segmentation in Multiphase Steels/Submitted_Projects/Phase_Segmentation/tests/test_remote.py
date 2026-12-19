"""Remote GPU worker + client on localhost, with a fake training run instead of the GPU."""

import json
import os
import time
import urllib.error

import pytest

from mh3 import remote
from mh3.runner import RunResult


def fake_train(config, track, seed=0, results_dir=None, **kw):
    run_id = f"{track}-fake-{time.time_ns()}"
    run_dir = os.path.join(results_dir, "runs", run_id)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "train.log"), "w") as log:
        for ep in range(1, 4):
            log.write(f"epoch {ep} steps {ep * 10} loss 0.5 t {ep}/480s\n")
            log.flush()
            time.sleep(0.4)
    with open(os.path.join(run_dir, "train_meta.json"), "w") as fh:
        json.dump({"epochs": 3, "gpu_seconds": 1.0}, fh)
    os.makedirs(os.path.join(run_dir, "error_maps_val"))
    with open(os.path.join(run_dir, "error_maps_val", "f0.png"), "wb") as fh:
        fh.write(b"\x89PNG fake bytes")
    val = {"iou_martensite": 0.81, "frac_mae_pp": 1.3, "per_image": [{"id": "f0", "iou_martensite": 0.8, "frac_pred": 0.3, "frac_gt": 0.31}]}
    return RunResult(run_id, "ok", val, 1.0, 1.2, None, run_dir)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    srv = remote.serve(0, "secret", str(tmp_path / "gpu"), runner=fake_train)
    monkeypatch.setenv("MH3_REMOTE_GPU", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setenv("MH3_REMOTE_TOKEN", "secret")
    yield srv
    srv.shutdown()


def test_remote_run_mirrors_log_and_files(worker, tmp_path):
    laptop = str(tmp_path / "laptop")
    res = remote.remote_runner({"loss": "focal+dice"}, "B2", results_dir=laptop, poll_s=0.1)
    assert res.status == "ok" and res.val["iou_martensite"] == 0.81 and res.val["per_image"]
    assert res.run_dir == os.path.join(laptop, "runs", res.run_id)
    assert open(os.path.join(res.run_dir, "train.log")).read().count("epoch") == 3  # whole log, no duplicates
    assert json.load(open(os.path.join(res.run_dir, "train_meta.json")))["epochs"] == 3
    assert open(os.path.join(res.run_dir, "error_maps_val", "f0.png"), "rb").read() == b"\x89PNG fake bytes"  # maps travel back
    res2 = remote.remote_runner({}, "B2", results_dir=laptop, poll_s=0.1)
    assert res2.run_dir != res.run_dir and len(os.listdir(os.path.join(laptop, "runs"))) == 2  # never overwritten


def test_bad_token_and_bad_config_are_refused(worker, monkeypatch):
    with pytest.raises(ValueError):
        remote.remote_runner({"arch": "transformer-of-doom"}, "B2")  # checked on the laptop, no try used
    monkeypatch.setenv("MH3_REMOTE_TOKEN", "wrong")
    with pytest.raises(urllib.error.HTTPError) as e:
        remote.remote_health()
    assert e.value.code == 401


def test_one_job_at_a_time(worker):
    url, tok = os.environ["MH3_REMOTE_GPU"], "secret"
    remote._call(url + "/run", tok, {"config": {}, "track": "B2"})
    with pytest.raises(urllib.error.HTTPError) as e:
        remote._call(url + "/run", tok, {"config": {}, "track": "B2"})
    assert e.value.code == 409
