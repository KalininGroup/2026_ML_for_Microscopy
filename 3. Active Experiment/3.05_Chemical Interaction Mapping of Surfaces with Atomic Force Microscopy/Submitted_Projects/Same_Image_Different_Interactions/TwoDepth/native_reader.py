"""Native acquisition for authored data only. No vendor code in this folder."""

import hashlib
import importlib
import sys
import tempfile
import zipfile
from pathlib import Path

VERIFIED = {
    "TipVoxel_1_1.py": "e29feac94434bb5d185c04e40f557ea05ca6d5216cc0f4efed943a56c3b16919",
    "TipVoxel_API.py": "a235b73ead32d2e6d079aaae26edbbf4342fca1baa20bc798f4e654d59ecb40c",
    "probe_dynamics.py": "e66bb6c019b9357e9dda1642c04e8e414c5d8a230f34312d8e150d232b064ea5",
}
ARCHIVE = "8ed003c884a837588a9dfd9669046c7f2769452b54ec5b08aa03853d8e57bd3a"


def verified_class(vendor):
    vendor = Path(vendor)
    if vendor.is_dir():
        code = {k: (vendor / k).read_bytes() for k in VERIFIED}
    else:
        with vendor.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE:
                raise ValueError("unrecognized release")
        with zipfile.ZipFile(vendor) as z:
            code = {
                k: z.read(next(n for n in z.namelist() if Path(n).name == k))
                for k in VERIFIED
            }
    with tempfile.TemporaryDirectory() as temp:
        for k, b in code.items():
            if hashlib.sha256(b).hexdigest() != VERIFIED[k]:
                raise ValueError("unrecognized module " + k)
            if Path(k).stem in sys.modules:
                raise ValueError("module already imported " + k)
            (Path(temp) / k).write_bytes(b)
        sys.path.insert(0, temp)
        try:
            module = importlib.import_module("TipVoxel_API")
            for k in code:
                if Path(sys.modules[Path(k).stem].__file__) != Path(temp) / k:
                    raise RuntimeError("module resolution mismatch")
            return module.Simulator
        finally:
            sys.path.pop(0)
