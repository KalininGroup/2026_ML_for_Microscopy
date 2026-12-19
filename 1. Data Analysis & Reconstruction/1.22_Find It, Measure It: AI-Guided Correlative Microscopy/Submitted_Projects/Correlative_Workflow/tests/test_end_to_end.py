"""Milestone: `run` finishes on the three samples in minutes,
with the complete report, and two executions give the same JSON."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from find_it_measure_it.geometry import HEIGHT_SOURCE
from find_it_measure_it.report import json_output

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ("brass", "polymer", "wire")
# "processing minutes per sample" (plan, global constraints); set before measuring the full workflow
LIMIT_S = 300.0
# "two executions give the same JSON, within a numerical tolerance"
REL_TOL = 1e-9


def _process(sample: str, data: Path, output: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-E", "-m", "find_it_measure_it", "run", sample, "--data", str(data), "--output", str(output)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def executions(data, tmp_path_factory):
    """Each sample runs twice, in two interpreters at the same time; records wall time."""
    base = tmp_path_factory.mktemp("tip")
    out = {}
    for a in SAMPLES:
        t0 = time.perf_counter()
        ps = [_process(a, data, base / n) for n in ("one", "two")]
        errors = [p.communicate()[1] for p in ps]
        out[a] = {"time_s": time.perf_counter() - t0, "codes": [p.returncode for p in ps], "errors": errors}
        print(f"{a}: two executions in {out[a]['time_s']:.1f} s")
    return base, out


def _assert_equal(x, y, path: str) -> None:
    """Same structure, same texts and integers; floats within REL_TOL."""
    assert type(x) is type(y), path
    if isinstance(x, dict):
        assert x.keys() == y.keys(), path
        for k in x:
            _assert_equal(x[k], y[k], f"{path}.{k}")
    elif isinstance(x, list):
        assert len(x) == len(y), path
        for i, (u, v) in enumerate(zip(x, y)):
            _assert_equal(u, v, f"{path}[{i}]")
    elif isinstance(x, float):
        assert x == pytest.approx(y, rel=REL_TOL, abs=0.0), path
    else:
        assert x == y, path


@pytest.mark.parametrize("sample", SAMPLES)
def test_finishes_in_minutes(executions, sample):
    _, out = executions
    e = out[sample]
    assert e["codes"] == [0, 0], e["errors"]
    assert e["time_s"] <= LIMIT_S, f"{sample}: {e['time_s']:.0f} s"


@pytest.mark.parametrize("sample", SAMPLES)
def test_complete_report(executions, sample):
    base, _ = executions
    folder = base / "one" / sample
    rel = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    json_output.validate(rel)
    assert [s["name"] for s in rel["outputs"]] == [s.name for s in json_output.OUTPUTS]
    assert sorted(i for s in rel["sections"] for i in s["conclusions"]) == sorted(e["id"] for e in rel["ledger"])
    for name in ("report.html", "proof.md", "script.md", "scene.json"):
        assert (folder / name).stat().st_size > 0
    for f in rel["figures"]:
        assert (folder / f["png"]).is_file() and (folder / f["svg"]).is_file()
    # channel → contribution: the four quadrants together are not a scene channel
    channels = set(json.loads((folder / "scene.json").read_text(encoding="utf-8"))["channels"])
    assert {k for e in rel["ledger"] for k in e["contributions"]} <= channels | {HEIGHT_SOURCE["ours"]}


@pytest.mark.parametrize("sample", SAMPLES)
def test_two_runs_same_json(executions, sample):
    base, _ = executions
    one, two = (json.loads((base / n / sample / "report.json").read_text(encoding="utf-8")) for n in ("one", "two"))
    _assert_equal(one, two, sample)


def test_capabilities_of_the_three(executions):
    base, _ = executions
    r = subprocess.run(
        [sys.executable, "-E", "-m", "find_it_measure_it", "capabilities", "--output", str(base / "one")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert r.returncode == 0, r.stderr
    m = json.loads((base / "one" / "capabilities.json").read_text(encoding="utf-8"))
    # a list in the order of the challenge statement: a dictionary would return in alphabetical order from JSON reload
    assert [s["name"] for s in m["outputs"]] == [s.name for s in json_output.OUTPUTS]
    outputs = {s["name"]: s["samples"] for s in m["outputs"]}
    assert all(set(col) == set(SAMPLES) for col in outputs.values())
    # the wire has no BSD: geometry from BSD compared to AFM returns "not applicable", with the reason
    wire_geo = outputs["geometry from BSD compared to AFM"]["wire"]
    assert wire_geo["reasons"] == {"geometry from BSD": "the wire has no BSD"}
    # only the polymer has a mechanical channel (FIRE)
    mechanics = outputs["mechanical response"]
    assert mechanics["polymer"]["state"] == "value"
    assert all(list(mechanics[a]["reasons"]) == ["mechanics"] for a in ("brass", "wire"))
