"""Test configuration: make the `workbench` package importable from the repository clone."""

from __future__ import annotations

import sys
from pathlib import Path

WORKBENCH_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKBENCH_DIR.parent
for _p in (str(REPO_ROOT), str(WORKBENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
