"""Stage only baseline input files. Never execute files from the archive."""
import argparse
from pathlib import Path
import tarfile
import shutil
import json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    base = root / ".baseline"
    targets = {}
    for size in (640, 1024):
        targets[f"work/gt_{size}.json"] = base / f"gt_{size}.json"
        for model in ("YOLO26", "YOLOv11", "Detectron2", "U-Net", "SAM3"):
            name = f"{model}_{size}_test.json"
            targets["outputs/predictions/" + name] = base / "predictions" / name
    base.mkdir(exist_ok=True)
    (base / "ready").unlink(missing_ok=True)
    (base / "predictions").mkdir(exist_ok=True)
    with tarfile.open(args.archive, "r|gz") as archive:
        for member in archive:
            dest = targets.pop(member.name.removeprefix("unified_evaluation/"), None)
            if dest:
                if not member.isfile():
                    raise ValueError(member.name)
                with archive.extractfile(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
    if targets:
        raise ValueError(list(targets))
    for item in json.loads((base / "gt_640.json").read_bytes())["images"]:
        name = Path(item["file_name"]).name
        shutil.copyfile(root / "data" / "640p-COCO-test" / name, base / name)
    (base / "ready").touch()

if __name__ == "__main__":
    main()
