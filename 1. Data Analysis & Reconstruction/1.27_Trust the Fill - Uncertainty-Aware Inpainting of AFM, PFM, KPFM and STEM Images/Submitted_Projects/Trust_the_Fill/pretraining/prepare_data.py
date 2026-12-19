"""Import the verified team archive or rebuild individual pretraining files offline."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))


def validate(path, spec):
    with np.load(path, allow_pickle=False) as data:
        images, ids = data["images"], data["sample_ids"]
        if images.shape != tuple(spec["shape"]) or images.dtype != np.float32 or not np.isfinite(images).all():
            raise ValueError(f"{path}: invalid image shape, dtype or values")
        if ids.shape != (len(images),) or ids.dtype.kind != "U" or len(np.unique(ids)) != spec["groups"]:
            raise ValueError(f"{path}: unexpected sample IDs")
        for key in ("source", "license"):
            if data[key].shape != () or data[key].dtype.kind != "U" or not data[key].item():
                raise ValueError(f"{path}: invalid {key}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(args, source, folder):
    spec = SOURCES[source]
    target = folder / f"{source}.npz"
    if target.exists():
        validate(target, spec)
        if args.archive and digest(target) != spec["sha256"]:
            raise ValueError(f"{target} differs from team archive. Use another --root.")
        print(f"Existing file verified: {target}")
        return
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / target.name
        if args.archive:
            with zipfile.ZipFile(args.archive) as archive:
                entry = archive.getinfo(f"data/{target.name}")
                if entry.file_size > 200_000_000:
                    raise ValueError(f"Unexpected size for {entry.filename}")
                with archive.open(entry) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            if digest(path) != spec["sha256"]:
                raise ValueError(f"Checksum mismatch: {path.name}")
        else:
            from . import builders

            build = getattr(builders, f"prepare_{source}")
            build(args.root / "raw", path)
        validate(path, spec)
        path.replace(target)
    print(f"{target} {spec['shape']} SHA256 {digest(target)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path, help="Verify and import the original prepared archive")
    mode.add_argument("--dataset", choices=SOURCES, help="Rebuild one source from local raw data")
    mode.add_argument("--all", action="store_true", help="Rebuild all four from local raw data")
    parser.add_argument("--root", type=Path, default=HERE.parent / "data/external")
    args = parser.parse_args()
    folder = args.root / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    for name in [args.dataset] if args.dataset else SOURCES:
        prepare(args, name, folder)


if __name__ == "__main__":
    main()
