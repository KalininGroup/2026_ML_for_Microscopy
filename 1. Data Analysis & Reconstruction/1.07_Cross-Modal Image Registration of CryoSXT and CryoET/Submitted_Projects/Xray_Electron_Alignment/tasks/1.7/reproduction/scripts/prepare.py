"""Inventory MRC geometry and extract only the organizer maps and X-ray targets."""
import argparse
import json
import re
import struct
import zipfile
from pathlib import Path


def header(stream):
    h = stream.read(1024)
    nx, ny, nz, mode, *starts = struct.unpack_from("<7i", h)
    grid = struct.unpack_from("<3i", h, 28)
    cell = struct.unpack_from("<3f", h, 40)
    axes = struct.unpack_from("<3i", h, 64)
    assert mode == 2 and axes == (1, 2, 3) and starts == [0, 0, 0]
    stream.read(struct.unpack_from("<i", h, 92)[0])
    return dict(
        shape=[nz, ny, nx],
        origin_A_xyz=struct.unpack_from("<3f", h, 196),
        spacing_A_zyx=list(reversed([a / b for a, b in zip(cell, grid)])),
        axes=axes,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for name in (
        "cache/maps",
        "cache/xray",
        "cache/et",
        "cache/native",
        "results/poses",
        "results/texture",
        "logs",
    ):
        Path(name).mkdir(exist_ok=True, parents=True)
    archives = json.loads(Path("archives.json").read_text())["archives"]
    entries = []
    sources = {}
    maps = {}
    work = {}
    for a in archives:
        with zipfile.ZipFile(a["path"]) as z:
            for i in z.infolist():
                m = i.filename
                if i.is_dir():
                    continue
                slab = int(re.search(r"slab(\d+)", m, re.I)[1])
                if m.endswith(".tif"):
                    key = "ET" if "cryoET" in m else "SXT"
                    dest = Path(f"cache/maps/{key}{slab}.tif")
                    if args.force or not dest.exists():
                        dest.write_bytes(z.read(m))
                    maps[f"{key}{slab}"] = m
                    continue
                with z.open(m) as f:
                    h = header(f)
                if "3D-cryoSXT" in m:
                    Path(f"cache/xray/{slab}.mrc").write_bytes(z.read(m))
                    sources[slab] = dict(member=m, **h)
                    continue
                case = Path(m).stem.removesuffix("_stack_Vol")
                entries.append(dict(case=case, member=m, slab=slab, archive=a["name"], **h))
                work.setdefault(case, (a["path"], m, case))
    assert len(entries) == 51 and len(work) == 50
    Path("data/geometry.json").write_text(
        json.dumps(dict(entries=entries, xray=sources, maps=maps), indent=2)
    )


if __name__ == "__main__":
    main()
