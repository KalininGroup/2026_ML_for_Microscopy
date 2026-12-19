
from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

root = Path("data/raw/HRAFM-exp-images/PTCDA")

files = sorted(
    root.glob("*.png"),
    key=lambda p: int(
        re.search(r"_Z(\d+)", p.stem).group(1)
    )
)

images = []

fig, axes = plt.subplots(
    3, 5, figsize=(16, 10)
)

for ax, path in zip(axes.flat, files):

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))

    images.append(pixels)

    z = re.search(r"_Z(\d+)", path.stem).group(1)

    ax.imshow(
        pixels,
        cmap="gray",
        extent=[0, 25, 0, 25]
    )

    ax.set_title(f"Z = {z}")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")

plt.suptitle("Experimental PTCDA AFM Z-stack")
plt.tight_layout()

plt.savefig(
    "figures/ptcda_zstack.png",
    dpi=200
)

if len({im.shape for im in images}) == 1:
    stack = np.stack(images)

    np.save(
        "data/processed/ptcda_image_stack.npy",
        stack
    )

    print("Stack shape:", stack.shape)
else:
    print("Image dimensions differ; registration required.")

plt.show()

