"""On-disk cache for resumable stages.

Each elementary result (one image x one stage x one method) is an NPZ file written atomically
(temporary file, then rename). Re-running a stage skips everything already present, so an
interruption loses at most one image.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from . import config


class Store:
    def __init__(self, dataset: str, root=None):
        self.root = Path(root or config.CACHE) / dataset
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, *parts, ext=".npz") -> Path:
        p = self.root.joinpath(*parts)
        if ext and not p.suffix:
            p = p.with_suffix(ext)
        return p

    def has(self, *parts) -> bool:
        return self.path(*parts).exists()

    def save(self, parts, **arrays):
        p = self.path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp.npz")
        os.close(fd)
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, p)

    def load(self, *parts):
        with np.load(self.path(*parts), allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    def save_json(self, parts, obj):
        p = self.path(*parts, ext=".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=float))
        os.replace(tmp, p)

    def load_json(self, *parts):
        return json.loads(self.path(*parts, ext=".json").read_text())

    def has_json(self, *parts):
        return self.path(*parts, ext=".json").exists()

    def table(self, name):
        """Path of a cached CSV table."""
        return self.path("tables", name, ext=".csv")
