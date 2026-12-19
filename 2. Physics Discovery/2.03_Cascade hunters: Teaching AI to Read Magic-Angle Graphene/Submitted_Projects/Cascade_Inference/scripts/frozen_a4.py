"""Shared provenance checks for reproducing the Phase 2 selection."""
import subprocess
import sys
from pathlib import Path

import cascade_hunters as ch

from evaluation.check import REV, sha, verify
from evaluation.run import configuration, git, revision, tracked
from notes.phase2.provenance import check_starter
from src.synthetic import VERSION

FREEZE = "5c2cd1cced3e16f2385714a33890a387f4a08189"
REPORT = "525c78b96fbf93b096124939f734b07522349083"
SPEC = "a4/direct"
CONFIG = Path("configs/a4/direct.json")
ARTIFACT = Path("artifacts/a4/direct_s31.npz")


def checked_a4(*, require_artifact):
    commit = revision()
    if not Path(".git").is_dir() or git("branch", "--show-current") != "main":
        raise PermissionError("Use the lead main checkout or an independent main clone")
    subprocess.run(["git", "merge-base", "--is-ancestor", FREEZE, REPORT], check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", REPORT, commit], check=True)
    subprocess.run([
        "git", "diff", "--exit-code", FREEZE, "--", "evaluation", "approaches/a4",
        "configs/a4", "src", "env.sh", "pyproject.toml", "uv.lock", ".python-version",
    ], check=True, stdout=subprocess.DEVNULL)
    freeze = tracked(Path("evaluation/freezes/phase2.json"))
    config = configuration(SPEC) if require_artifact else tracked(CONFIG)
    if (freeze["frozen"] is not True or SPEC not in freeze["candidates"]
            or freeze["dataset"] != REV or freeze["protocol"] != VERSION
            or freeze["lock_sha256"] != sha(Path("uv.lock"))
            or sha(CONFIG) != freeze["config_sha256"][SPEC]
            or config["files"] != freeze["artifacts"][SPEC]):
        raise RuntimeError("A4 configuration does not match the freeze")
    subprocess.run(["uv", "sync", "--check", "--locked", "--offline"], check=True)
    if not __debug__ or Path(sys.prefix) != Path.cwd() / ".venv":
        raise RuntimeError("Use the checked local .venv with assertions enabled")
    check_starter()
    if ch.data_dir() != verify("theory"):
        raise RuntimeError("Use the pinned snapshot")
    return config, {
        "selection": SPEC, "freeze": FREEZE, "selection_report": REPORT,
        "revision": commit, "dataset": REV, "protocol": VERSION,
        "lock_sha256": sha(Path("uv.lock")), "config_sha256": sha(CONFIG),
        "artifact_sha256": config["files"][ARTIFACT.name],
        "seed": config["seed"], "python": sys.version,
    }
