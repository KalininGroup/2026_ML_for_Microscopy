import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molgenesis._env import configure_runtime_env

configure_runtime_env()

import numpy as np


EXPECTED_INPUT_SHAPE = (10, 128, 128)
EXPECTED_TARGET_SHAPE = (128, 128)
MANIFEST_FIELDS = [
    "sample_id",
    "mol_id",
    "variant",
    "smiles",
    "num_atoms",
    "df_min_hz",
    "df_max_hz",
]


def _write_manifest(path: Path, fields: Sequence[str], rows: Sequence[Dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _validate_samples(root: Path, rows: List[Dict[str, str]]) -> List[Path]:
    files = [root / "config.json", root / "manifest.csv"]
    if not (root / "config.json").is_file():
        raise FileNotFoundError(f"Missing simulation config: {root / 'config.json'}")

    sample_ids = set()
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id in manifest: {sample_id}")
        sample_ids.add(sample_id)

        sample_dir = root / sample_id
        if sample_dir.resolve().parent != root.resolve():
            raise ValueError(f"Invalid sample_id path in manifest: {sample_id}")

        metadata_path = sample_dir / "metadata.json"
        array_paths = [
            sample_dir / "df_exp.npy",
            sample_dir / "df_clean.npy",
            sample_dir / "atomic_disks.npy",
        ]
        if not metadata_path.is_file() or not all(path.is_file() for path in array_paths):
            raise FileNotFoundError(f"Incomplete sample in manifest: {sample_id}")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sample_id") != sample_id or metadata.get("mol_id") != row["mol_id"]:
            raise ValueError(f"Manifest/metadata ID mismatch for {sample_id}")

        df_exp = np.load(array_paths[0], mmap_mode="r")
        df_clean = np.load(array_paths[1], mmap_mode="r")
        target = np.load(array_paths[2], mmap_mode="r")
        if df_exp.shape != EXPECTED_INPUT_SHAPE or df_clean.shape != EXPECTED_INPUT_SHAPE:
            raise ValueError(f"Unexpected HR-AFM shape for {sample_id}: {df_exp.shape}")
        if target.shape != EXPECTED_TARGET_SHAPE:
            raise ValueError(f"Unexpected target shape for {sample_id}: {target.shape}")
        if not all(np.isfinite(array).all() for array in (df_exp, df_clean, target)):
            raise ValueError(f"Non-finite array values for {sample_id}")
        if float(target.min()) < 0.0 or float(target.max()) > 1.0:
            raise ValueError(f"Atomic-disk target is outside [0, 1] for {sample_id}")

        files.extend(array_paths)
        files.append(metadata_path)
        preview_path = sample_dir / "preview.png"
        if preview_path.is_file():
            files.append(preview_path)

    return files


def _make_splits(
    rows: List[Dict[str, str]], val_ratio: float, seed: int
) -> tuple[List[Dict[str, str]], List[Dict[str, str]], int]:
    groups = sorted({row["mol_id"] for row in rows})
    shuffled_groups = groups.copy()
    np.random.default_rng(seed).shuffle(shuffled_groups)
    if len(groups) < 2:
        n_val_groups = 0
    else:
        n_val_groups = min(len(groups) - 1, max(1, round(len(groups) * val_ratio))) if val_ratio else 0
    val_groups = set(shuffled_groups[:n_val_groups])
    train_rows = [row for row in rows if row["mol_id"] not in val_groups]
    val_rows = [row for row in rows if row["mol_id"] in val_groups]
    return train_rows, val_rows, len(groups)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and package the AI3D HR-AFM dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data" / "train_ai3d")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "train_ai3d_handoff.zip")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-samples", type=int, default=1000)
    args = parser.parse_args()

    if not 0.0 <= args.val_ratio < 1.0:
        parser.error("--val-ratio must be in [0, 1)")
    if args.expected_samples < 1:
        parser.error("--expected-samples must be at least 1")

    root = args.dataset_dir.resolve()
    output = args.output.resolve()
    if output == root or root in output.parents:
        parser.error("--output must be outside --dataset-dir")

    manifest_path = root / "manifest.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        fields = reader.fieldnames or []
        if not set(MANIFEST_FIELDS).issubset(fields):
            raise ValueError(f"Manifest must contain columns: {', '.join(MANIFEST_FIELDS)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No completed samples in {manifest_path}")

    files = _validate_samples(root, rows)
    train_rows, val_rows, molecule_count = _make_splits(rows, args.val_ratio, args.seed)
    train_manifest = root / "train_manifest.csv"
    val_manifest = root / "val_manifest.csv"
    _write_manifest(train_manifest, fields, train_rows)
    _write_manifest(val_manifest, fields, val_rows)

    summary = {
        "status": "complete" if len(rows) >= args.expected_samples else "partial",
        "sample_count": len(rows),
        "expected_samples": args.expected_samples,
        "molecule_count": molecule_count,
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "train_molecules": len({row["mol_id"] for row in train_rows}),
        "validation_molecules": len({row["mol_id"] for row in val_rows}),
        "input_file": "df_exp.npy",
        "target_file": "atomic_disks.npy",
        "input_shape": list(EXPECTED_INPUT_SHAPE),
        "target_shape": [1, *EXPECTED_TARGET_SHAPE],
        "val_ratio": args.val_ratio,
        "split_seed": args.seed,
        "preview_count": sum(path.name == "preview.png" for path in files),
    }
    summary_path = root / "handoff_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    files.extend([train_manifest, val_manifest, summary_path])

    guide_path = REPO_ROOT / "docs" / "ai3d_training_handoff.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_archive = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(
            temp_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
        ) as archive:
            for path in files:
                archive.write(path, Path("train_ai3d") / path.relative_to(root))
            archive.write(guide_path, "train_ai3d/HANDOFF.md")
        os.replace(temp_archive, output)
    finally:
        if temp_archive.exists():
            temp_archive.unlink()

    checksum_path = output.with_suffix(output.suffix + ".sha256")
    checksum_path.write_text(f"{_sha256(output)}  {output.name}\n", encoding="ascii")
    print(
        f"Packaged {len(rows)} samples from {molecule_count} molecules "
        f"({len(train_rows)} train / {len(val_rows)} validation; "
        f"status={summary['status']}).\nArchive: {output}\nSHA-256: {checksum_path}"
    )


if __name__ == "__main__":
    main()
