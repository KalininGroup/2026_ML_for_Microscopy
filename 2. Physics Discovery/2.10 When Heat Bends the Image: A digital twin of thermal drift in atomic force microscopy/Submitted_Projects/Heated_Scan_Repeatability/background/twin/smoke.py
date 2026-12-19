"""Offline integration test. Uses only a tiny analytic fixture and read-only saved evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run
import numpy as np


def execute(*args, status=0):
    invocation = [sys.executable, "-IB", *map(str, args)]
    result = subprocess.run(invocation, text=True, capture_output=True, timeout=45, check=False)
    if result.returncode != status:
        raise AssertionError(f"Unexpected exit code {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


def validate_page(filename, runs):
    source = filename.read_text(encoding="utf-8")
    if "@@" in source:
        raise AssertionError("Report still contains template fields.")
    links = re.findall(r'(?:href|src)="([^"]+)"', source)
    assert links
    for link in links:
        asset = filename.parent / link
        assert asset.resolve().is_relative_to(filename.parent.resolve()) and asset.is_file(), link
    raw = source.split('<script id="payload" type="application/json">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(raw)
    assert len(payload) == len(runs)
    for sample, (tag, folder) in zip(payload, runs):
        assert sample["tag"] == tag
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            shape = tuple([sample["rows"], sample["cols"]])
            assert data["time_s"].shape == shape
            for short, name in (("t", "time_s"), ("dx", "dx_nm"), ("dy", "dy_nm"),
                                ("lat", "lateral_effect_nm"), ("z", "vertical_effect_nm"),
                                ("ref", "reference_nm"), ("scan", "distorted_nm")):
                np.testing.assert_array_equal(sample[short], data[name])
            np.testing.assert_array_equal(np.broadcast_to(sample["x"], shape), data["x_nm"])
            np.testing.assert_array_equal(np.broadcast_to(np.asarray(sample["y"])[:, None], shape), data["y_nm"])
    return len(set(links))


def fixture(temp):
    # Non-scored six-pixel fixture, with reverse acquisition on row 1 and H = 2x - 3y.
    pitch = 16.0
    row, col = np.indices((8, 8))
    terrain = pitch * (2 * (col - 3.5) - 3 * (row - 3.5))
    np.save(temp / "plane.npy", terrain.astype("<f8"), allow_pickle=False)
    heater = temp / "tiny.csv"
    heater.write_text("time_s,stage_rise_K\n0,0\n1,0.1\n3,0.1\n4,0\n", encoding="utf-8")
    raster = temp / "times.csv"
    raster.write_text(
        "row,column,time_s,x_nm,y_nm\n"
        "0,0,0.5,-16,-8\n0,1,1,0,-8\n0,2,1.5,16,-8\n"
        "1,2,2.2,16,8\n1,1,2.7,0,8\n1,0,3.2,-16,8\n",
        encoding="utf-8",
    )
    out = temp / "test"
    cli = [HERE / "run.py", "scan", "--programme", heater, "--surface", temp / "plane.npy",
           "--raster", raster, "--sensors", "NE", "SW", "--pitch-nm", "16", "--out", out]
    execute(*cli)
    run.twin.verify(out, "COMPLETE.sha256")
    record = run.plot_record(out, False)
    assert record == run.twin.stamp(out / "numeric" / "numeric.sha256")
    state, maps, m, setup = run.twin.result(out / "numeric")
    assert m["samples"] == 6 and m["hold_duration_s"] == 2
    assert state["sensor_channels"].tolist() == setup["sensors"] == ["NE", "SW"]
    assert tuple(k for k in state if k.startswith("sensor_") and k.endswith("_K")) == ("sensor_NE_K", "sensor_SW_K")
    np.testing.assert_array_equal(maps["time_s"], [[0.5, 1, 1.5], [3.2, 2.7, 2.2]])
    np.testing.assert_allclose(maps["reference_nm"], 2 * maps["x_nm"] - 3 * maps["y_nm"], atol=1e-12, rtol=0)
    lateral = 2 * maps["dx_nm"] - 3 * maps["dy_nm"]
    np.testing.assert_allclose(maps["lateral_effect_nm"], lateral, atol=1e-12, rtol=0)
    np.testing.assert_allclose(maps["difference_nm"], lateral + maps["vertical_effect_nm"], atol=1e-12, rtol=0)
    assert validate_page(out / "review.html", [("custom", out / "numeric")]) == 10
    # No call below can execute a numerical study. Both requests must stop before any computation.
    original = run.twin.stamp(out / "COMPLETE.sha256")
    assert "fresh output folder" in execute(*cli, status=2).stderr
    assert run.twin.stamp(out / "COMPLETE.sha256") == original
    refusal = execute(*cli[:-1], temp / "refused", "--sensors", "NE", "NE", status=2)
    assert "distinct sensors" in refusal.stderr and not (temp / "refused").exists()


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    os.umask(0o077)
    run.check_replay()
    for test in (run.CORE / "test_twin.py", run.REPLAY / "verify.py"):
        print(execute(test).stdout, end="")
    pairs = [(k, run.REPLAY / "numeric" / k) for k in ("A", "B")]
    assert validate_page(HERE / "review.html", pairs) == 18
    print("PASS archived numerical records, both viewer payloads and 18 relative links")
    with TemporaryDirectory(prefix="afm-smoke-", dir=HERE) as tmp:
        fixture(Path(tmp))
    print("PASS six-pixel CLI, reverse row, analytic height, two sensors, plots, links and refusals")


if __name__ == "__main__":
    main()
