"""result.png: what the program saw at the end of one practice run of each task. Reads the images and frames.csv (pixel
size) saved by run.py in outputs/3.2; no server needed. Takes the last right run of each task."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/3.2"
SHOW = {"particle-find": "loose particle: position", "particle-size": "loose particle: diameter",
        "gap-particle": "particle between comb fingers", "pad-crack": "crack in a gold pad", "track-short": "short between two tracks",
        "track-crack": "broken track", "patch-etched": "patch etched too much", "patch-unetched": "patch not etched: side",
        "cone-angle": "pillar seen from above: wall angle"}

if __name__ == "__main__":
    rows = [json.loads(x) for x in open(OUT / "results.jsonl")]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.2), layout="constrained")
    for ax, (task, title) in zip(axes.flat, SHOW.items()):
        r = [q for q in rows if q["task"] == "hunt-" + task and q["correct"] and (Path(q["log"]) / "frames.csv").exists()][-1]
        number, name, px = open(Path(r["log"]) / "frames.csv").read().split()[-1].split(",")
        im, px = np.load(Path(r["log"]) / f"{int(number):03d}_{name}.npy").astype(float), float(px)
        ax.imshow(im, cmap="gray", vmin=np.percentile(im, .5), vmax=np.percentile(im, 99.7))
        field = 1024 * px * 1e6
        bar = max(b for b in (.05, .1, .2, .5, 1, 2, 5, 10, 20, 50) if b < field / 4)
        n = bar * 1e-6 / px
        ax.add_patch(plt.Rectangle((20, 668), n + 30, 84, color="black", alpha=.65, lw=0))
        ax.plot([35, 35 + n], [738, 738], color="white", lw=4, solid_capstyle="butt")
        ax.text(35, 718, f"{bar:g} µm" if bar >= 1 else f"{bar * 1000:.0f} nm", color="white", fontsize=11)
        for s in (-1, 1):                                # centre of the image
            ax.plot([512 + s * 14, 512 + s * 44], [384, 384], color="#f2a600", lw=2)
            ax.plot([512, 512], [384 + s * 14, 384 + s * 44], color="#f2a600", lw=2)
        ax.set_title(title, fontsize=12, color="#191919")
        ax.axis("off")
        print(task, r["tag"], r["log"][-30:], f"field {field:.2f} um")
    fig.savefig(Path(__file__).with_name("result.png"), dpi=100)
