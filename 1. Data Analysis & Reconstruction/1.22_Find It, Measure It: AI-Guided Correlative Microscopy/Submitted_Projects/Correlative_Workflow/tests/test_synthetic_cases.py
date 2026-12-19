import importlib
import subprocess
import sys
import time
from pathlib import Path

import pytest

CASE_MODULES = [
    "case_anomalies",
    "case_classes",
    "case_eds_dwell",
    "case_integration",
    "case_planner",
    "case_relief",
]
# Usage note: the two below read the brass folder; case_classes reads the root; the others read no argument.
SUBFOLDER = {
    "case_eds_dwell": "Brass/data/Brass",
    "case_relief": "Brass/data/Brass",
}


@pytest.mark.parametrize("name", CASE_MODULES)
def test_importing_does_not_run(name, capsys):
    t0 = time.perf_counter()
    importlib.import_module(name)
    assert time.perf_counter() - t0 < 5 and capsys.readouterr().out == ""


@pytest.mark.slow
@pytest.mark.parametrize("name", CASE_MODULES)
def test_reproduces_recorded_output(name, data):
    output = subprocess.run(
        [sys.executable, "-E", "-X", "utf8", f"studies/{name}.py", str(data / SUBFOLDER.get(name, ""))],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    strip_timing = lambda s: [l for l in s.splitlines() if not l.startswith("Tempo")]
    assert strip_timing(output) == strip_timing(Path(f"studies/outputs/{name}.txt").read_text(encoding="utf-8"))
