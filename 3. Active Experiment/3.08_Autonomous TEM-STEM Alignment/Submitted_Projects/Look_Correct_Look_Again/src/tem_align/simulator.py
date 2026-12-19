"""Find and start the TEM-view simulator (the upstream kit and Node.js 20+).

The upstream code is not part of this repo: it lives in ``external/`` (git-ignored) at the
commits recorded in ``docs/DATA.md``. Development code may use the full microscope (with
``challenge``, ``reveal`` and ``score``); anything that stands in for a submission must go
through ``sealed()``, which is what the scorer hands to ``align(tem, task)``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from tem_align.config import Config, parse_seeds

MIN_NODE = 20
BUDGET = {"tem-focus-stig": 60, "corrector-ronch": 150}  # kit evaluate.py, pinned commit


def node_version(node: str) -> int:
    out = subprocess.run([node, "--version"], capture_output=True, text=True, check=False)
    match = re.match(r"v(\d+)\.", out.stdout.strip())
    return int(match.group(1)) if match else 0


def find_node() -> Path:
    """A Node.js binary of version 20 or later: PATH, then ~/.local/opt/node, then nvm."""
    candidates = [shutil.which("node"), Path.home() / ".local" / "opt" / "node" / "bin" / "node"]
    nvm = Path(os.environ.get("NVM_DIR", Path.home() / ".nvm")) / "versions" / "node"
    candidates += sorted(nvm.glob("v*/bin/node"), reverse=True) if nvm.is_dir() else []
    for candidate in candidates:
        if candidate and Path(candidate).exists() and node_version(str(candidate)) >= MIN_NODE:
            return Path(candidate)
    raise RuntimeError(f"Node.js {MIN_NODE}+ not found (PATH or ~/.nvm); see docs/DATA.md")


def kit(config: Config) -> Any:
    """Import the upstream ``temview_kit`` with the environment it needs."""
    temview, kit_root = config.path("temview_root"), config.path("kit_root")
    if not (temview / "js" / "sim.js").exists() or not (kit_root / "kit").is_dir():
        raise RuntimeError(f"upstream checkouts missing under {temview.parent}; see docs/DATA.md")
    os.environ["TEMVIEW_ROOT"] = str(temview)
    node_dir = str(find_node().parent)
    if node_dir not in os.environ["PATH"].split(os.pathsep):
        os.environ["PATH"] = node_dir + os.pathsep + os.environ["PATH"]
    if str(kit_root / "kit") not in sys.path:
        sys.path.insert(0, str(kit_root / "kit"))
    import temview_kit

    return temview_kit


def connect(config: Config) -> Any:
    """The full (development) microscope."""
    return kit(config).connect()


def sealed(config: Config, microscope: Any, task_id: str) -> Any:
    """The restricted microscope a submission gets for ``task_id``, with the task's budget."""
    knob_cs = 0.0 if task_id == "corrector-ronch" else None
    return kit(config).Sealed(microscope, budget=BUDGET[task_id], knob_cs_um=knob_cs)


def parse_seed_ranges(config: Config) -> list[int]:
    """Every seed that must never be used for training: development and hold-out."""
    return parse_seeds(config.dev_seeds) + parse_seeds(config.holdout_seeds)
