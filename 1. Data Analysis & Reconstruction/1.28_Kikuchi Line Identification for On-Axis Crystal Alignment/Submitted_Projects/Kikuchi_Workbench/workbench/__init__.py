"""Kikuchi Workbench: one measured FluCam pattern, one CIF, and the comparison of the two."""

from __future__ import annotations

import os
from pathlib import Path

# One thread per process: the arrays are small, and idle BLAS threads each hold a large buffer.
# This must be set before numpy is imported for the first time.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "1.0"
PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
