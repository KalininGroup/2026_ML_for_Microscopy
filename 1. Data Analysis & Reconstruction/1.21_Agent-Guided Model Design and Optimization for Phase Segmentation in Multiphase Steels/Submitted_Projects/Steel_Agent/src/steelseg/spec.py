from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_spec():
    return yaml.safe_load((ROOT / "experiment_spec.yaml").read_text())


def read_split(name, spec=None):
    """Image ids of a split, from the folder data/processed/<name>/masks/. Id = "<name>_<n>", e.g. "val_49"."""
    spec = spec or load_spec()
    masks = ROOT / spec["data"]["root"] / name / "masks"
    return [f"{name}_{n}" for n in sorted(int(p.stem) for p in masks.glob("*.png"))]
