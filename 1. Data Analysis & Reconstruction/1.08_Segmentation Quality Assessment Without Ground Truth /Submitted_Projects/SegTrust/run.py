"""Command-line entry points for SegTrust's 2D SEM and 3D review tools."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SEM = ROOT / "sem"
ASSET = "segtrust-sem-weights.zip"
SHA = "c04401b8f36f26d52b5400febb84e18cd04718da239231e9dfd525e93af20134"


def install(archive):
    """Check the release digest before extracting any model files."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise SystemExit(
            f"Unexpected weights checksum. Restore {ASSET} from a fresh copy of the repository."
        )
    with ZipFile(archive) as package:
        for item in package.infolist():
            relative = Path(item.filename)
            if (
                relative.parts[0] not in {"segtrust", "sem_native"}
                or ".." in relative.parts
            ):
                raise SystemExit("Unexpected path in model archive")
            target = SEM / relative
            if not target.resolve().is_relative_to(SEM.resolve()):
                raise SystemExit("Weights path leaves the SEM directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as src, tempfile.NamedTemporaryFile(
                dir=target.parent, delete=False
            ) as tmp:
                shutil.copyfileobj(src, tmp)
            Path(tmp.name).replace(target)
    print("Verified and installed SEM weights.")


def main():
    parser = argparse.ArgumentParser(
        description="SegTrust | Choose a mask and locate likely errors from a scan and its candidate masks."
    )
    commands = parser.add_subparsers(dest="task", required=True)
    model = commands.add_parser(
        "weights", help="Verify and install the included 2D models locally"
    )
    model.add_argument(
        "--archive", type=Path, default=ROOT / ASSET, help=f"Path to {ASSET} (default: beside run.py)"
    )
    for name, n, desc in [
        ("rank", 4, "2D SEM | Identify the proofread mask among four candidates"),
        (
            "review",
            3,
            "2D SEM | Assess quality and locate errors in three machine masks",
        ),
        (
            "volume",
            "+",
            "3D | Rank 2–32 binary masks for a cryo-ET or placental CT stack",
        ),
    ]:
        sub = commands.add_parser(name, help=desc, description=desc, allow_abbrev=False)
        if name == "volume":
            sub.add_argument(
                "modality",
                choices=["cryo", "ct"],
                help="cryo for cryo-ET, ct for placental CT",
            )
        sub.add_argument(
            "image",
            type=Path,
            help="Grayscale SEM image (1536 × 1024)"
            if name != "volume"
            else "Single-channel ZYX TIFF volume",
        )
        sub.add_argument(
            "masks",
            nargs=n,
            type=Path,
            metavar="MASK",
            help="Aligned masks in candidate order. No answer key.",
        )
        sub.add_argument(
            "--out",
            type=Path,
            required=True,
            help="New output folder, including selection.json",
        )
    a = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O so that model integrity checks are active.")
    if a.task == "weights":
        if not a.archive.is_file():
            parser.error(f"Missing {a.archive}. Restore {ASSET} or use weights --archive PATH.")
        install(a.archive)
        return
    if a.out.exists():
        parser.error("Choose a new output directory.")
    for p in (a.image, *a.masks):
        if not p.is_file():
            parser.error(f"Input not found: {p}")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    if a.task == "volume":
        if not 2 <= len(a.masks) <= 32:
            parser.error("Supply 2 to 32 masks.")
        from volumes.review import run
    else:
        from sem import run
    dest = a.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Publish complete results only. Failed inputs can be corrected and retried.
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            a.out = Path(tmp)
            winner = run(a)
            selection = dict(
                task=a.task,
                selected=winner,
                selected_file=str(a.masks[winner - 1]),
                candidates=[str(x) for x in a.masks],
            )
            (a.out / "selection.json").write_text(
                json.dumps(selection, indent=2, allow_nan=False) + "\n"
            )
            if dest.exists():
                parser.error("Output path appeared during prediction.")
            a.out.rename(dest)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Selected mask {winner}: {a.masks[winner-1]}")
    print(f"Results: {dest}")


if __name__ == "__main__":
    main()
