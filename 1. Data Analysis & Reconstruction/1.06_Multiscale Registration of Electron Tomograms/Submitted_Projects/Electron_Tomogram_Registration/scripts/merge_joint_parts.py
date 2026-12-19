"""Merge the part*/ folders of a parallel run_joint_fit.py run into one results folder.

Example:
    python scripts/merge_joint_parts.py results/joint_final_isonet
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    out = Path(sys.argv[1])
    parts = sorted(out.glob("part*"))
    merged, frames = {}, []
    for part in parts:
        if (part / "results.json").exists():
            merged |= json.loads((part / "results.json").read_text())
        if (part / "summary.csv").exists():
            frames.append(pd.read_csv(part / "summary.csv", index_col=0))
        for f in part.glob("*.png"):
            shutil.move(str(f), out / f.name)
    shutil.copy(parts[0] / "shared_parameters.json", out)
    (out / "results.json").write_text(json.dumps(merged, indent=2))
    df = pd.concat(frames).sort_index()
    df.to_csv(out / "summary.csv")
    for part in parts:
        shutil.rmtree(part)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
    print(df["reliability"].value_counts().to_string())


if __name__ == "__main__":
    main()
