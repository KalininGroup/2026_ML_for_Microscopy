"""Provision verified external source and data without implicit downloads."""

import hashlib
import importlib.util
import json
import shutil
import stat
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo

from .protocol import ASSETS, DATA_SHA256, SOURCE_SHA256, load_protocol, verify_file


def write_member(zip_file: ZipFile, info: ZipInfo, destination: Path) -> None:
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError(f"ZIP link rejected: {info.filename}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zip_file.open(info) as source, destination.open("xb") as output:
        shutil.copyfileobj(source, output, 1024 * 1024)


def safe_parts(name: str) -> tuple[str, ...]:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or any(":" in p or "\\" in p for p in path.parts)
    ):
        raise ValueError(f"Unsafe archive member: {name}")
    return path.parts


def prepare_source(
    archive: Path, destination: Path, *, allow_repacked: bool = False
) -> None:
    if not allow_repacked:
        verify_file(archive, SOURCE_SHA256)
    expected = json.loads((ASSETS / "source-files.json").read_bytes())
    with ZipFile(archive) as source:
        members = {}
        roots = set()
        for info in source.infolist():
            parts = safe_parts(info.filename)
            if info.is_dir():
                continue
            if len(parts) < 2 or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Unexpected source member: {info.filename}")
            roots.add(parts[0])
            name = "/".join(parts[1:])
            if name in members:
                raise ValueError(f"Duplicate source member: {name}")
            members[name] = info
        if len(roots) != 1 or set(members) != set(expected):
            raise ValueError("Source member list differs from pinned checkout")
        for name, info in members.items():
            with source.open(info) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                    raise ValueError(f"Source member SHA-256 mismatch: {name}")
        destination.mkdir(parents=True)
        for name, info in members.items():
            write_member(source, info, destination.joinpath(*safe_parts(name)))


def prepare_data(
    archive: Path, destination: Path, volumes: list[str], development: bool
) -> None:
    plan = load_protocol()
    allowed = plan["development_volumes"] if development else plan["evaluation_volumes"]
    if len(set(volumes)) != len(volumes) or not set(volumes) <= set(allowed):
        raise ValueError(
            "Volume selection contains duplicates or does not match the selected split"
        )
    verify_file(archive, DATA_SHA256)
    destination.mkdir(parents=True)
    counts = dict.fromkeys(volumes, 0)
    with ZipFile(archive) as data:
        for info in data.infolist():
            parts = safe_parts(info.filename)
            if not info.is_dir() and len(parts) >= 2 and parts[0] in counts:
                write_member(data, info, destination.joinpath(*parts))
                counts[parts[0]] += parts[-1].lower().endswith(".png")
    if any(counts[v] != len(plan["starts"][v]) for v in volumes if v in plan["starts"]):
        raise ValueError("Recorded start counts differ from the frozen protocol")
    if any(not counts[v] for v in volumes):
        raise ValueError("Required recorded grid absent from source archive")
    shutil.copyfile(ASSETS / "volumes.csv", destination / "volumes.csv")


def verify_installed_source() -> None:
    """Verify the installed simulator and baseline implementations before importing them."""
    expected = json.loads((ASSETS / "source-files.json").read_bytes())
    for package in ("sem_fastgym", "baselines"):
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise ValueError(
                "Pinned SEM-FASTGym is not installed. Run prepare-source and install its output."
            )
        root = Path(spec.origin).parent
        members = {
            name.removeprefix(package + "/"): digest
            for name, digest in expected.items()
            if name.startswith(package + "/")
        }
        found = {
            f.relative_to(root).as_posix()
            for f in root.rglob("*")
            if f.is_file() and "__pycache__" not in f.parts
        }
        if found != members.keys():
            raise ValueError(
                f"Installed {package} file list differs from the pinned source"
            )
        for name, digest in members.items():
            verify_file(root / name, digest)
