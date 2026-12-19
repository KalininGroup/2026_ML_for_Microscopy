"""Describe an unfamiliar dataset folder so the loader can be matched to its real layout."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np
from .io import read_array, IMAGE_EXTENSIONS


def summarise_tree(root, n_samples=6, max_listing=12) -> str:
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file()]
    lines = [f"Root: {root}", f"Total files: {len(files)}"]
    ext = Counter(p.suffix.lower() or "(none)" for p in files)
    lines.append("By extension: " + ", ".join(f"{k}: {v}" for k, v in ext.most_common()))
    dirs = Counter(str(p.parent.relative_to(root)) for p in files)
    lines.append("\nFolders (file counts):")
    for d, n in list(dirs.most_common(max_listing)):
        lines.append(f"  {d or '.'}: {n}")
    lines.append(f"\nSample file names:")
    for p in sorted(files)[:max_listing]:
        lines.append(f"  {p.relative_to(root)}  ({p.stat().st_size / 1e6:.2f} MB)")
    csvs = [p for p in files if p.suffix.lower() == ".csv"]
    for c in csvs[:3]:
        lines.append(f"\nCSV {c.relative_to(root)} (first 4 lines):")
        with open(c, errors="replace") as fh:
            lines += ["  " + next(fh, "").rstrip() for _ in range(4)]
    imgs = [p for p in sorted(files) if p.suffix.lower() in IMAGE_EXTENSIONS]
    lines.append("\nArray details (first few image-like files):")
    for p in imgs[:n_samples]:
        try:
            a = read_array(p)
            u = np.unique(a[::max(1, a.size // 200000 or 1)].ravel()[:200000]) if a.size else []
            lines.append(f"  {p.relative_to(root)}: shape={a.shape} dtype={a.dtype} min={a.min()} max={a.max()} "
                         f"distinct_values={'>20' if len(u) > 20 else list(u)}")
        except Exception as e:
            lines.append(f"  {p.relative_to(root)}: could not read ({e})")
    return "\n".join(lines)
