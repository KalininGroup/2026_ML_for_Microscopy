"""Local checks on shipped numerical assets. No deserialization of executable models."""
import hashlib
import json
from pathlib import Path


def numeric(folder, name, expected):
    path = Path(folder) / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular file {name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected[name]:
        raise ValueError(f"Changed numerical asset {name}")
    return json.loads(data)


def verify_models():
    from .motion._pins import PINS as motion
    from .stopping._pins import PINS as stopping
    root = Path(__file__).resolve().parent
    for subdir, pins in (("motion", motion), ("stopping", stopping)):
        for name in pins:
            numeric(root / subdir, name, pins)
    return len(motion) + len(stopping)
