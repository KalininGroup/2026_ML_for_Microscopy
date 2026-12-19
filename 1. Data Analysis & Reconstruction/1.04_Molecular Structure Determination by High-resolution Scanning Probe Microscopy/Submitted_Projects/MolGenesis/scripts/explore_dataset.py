
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("data/raw/HRAFM-exp-images")
FIGURES = Path("figures")
RESULTS = Path("results")

FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

extensions = {".png", ".jpeg", ".jpg"}

files = sorted(
    p for p in ROOT.rglob("*")
    if p.suffix.lower() in extensions
)

records = []

for path in files:
    with Image.open(path) as image:
        pixels = np.asarray(image)

        records.append({
            "sample": path.parent.name,
            "filename": path.name,
            "format": image.format,
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "dtype": str(pixels.dtype),
            "min_intensity": float(pixels.min()),
            "max_intensity": float(pixels.max()),
            "mean_intensity": float(pixels.mean()),
            "std_intensity": float(pixels.std()),
            "path": str(path)
        })

df = pd.DataFrame(records)

df.to_csv(
    RESULTS / "dataset_inventory.csv",
    index=False
)

print("\nDATASET OVERVIEW")
print("=" * 50)
print("Total images:", len(df))

print("\nImages per sample:")
print(df.groupby("sample").size())

print("\nImage dimensions:")
print(
    df.groupby(["width", "height"])
    .size()
    .sort_values(ascending=False)
)

print("\nImage modes:")
print(df["mode"].value_counts())

# Display representative images
groups = sorted(df["sample"].unique())

fig, axes = plt.subplots(
    len(groups), 4,
    figsize=(14, 3 * len(groups)),
    squeeze=False
)

for row, group in enumerate(groups):

    subset = df[df["sample"] == group]

    indices = np.linspace(
        0, len(subset) - 1, 4,
        dtype=int
    )

    selected = subset.iloc[indices]

    for col, (_, record) in enumerate(
        selected.iterrows()
    ):
        ax = axes[row, col]

        with Image.open(record["path"]) as image:
            ax.imshow(np.asarray(image), cmap="gray")

        ax.set_title(
            f"{group}\n{record['width']} × "
            f"{record['height']}",
            fontsize=9
        )

        ax.axis("off")

plt.tight_layout()

plt.savefig(
    FIGURES / "dataset_overview.png",
    dpi=180,
    bbox_inches="tight"
)

plt.show()

