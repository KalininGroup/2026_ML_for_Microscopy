# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "tifffile", "imagecodecs"]
# ///
"""The order of the masks in our two submission files, against the 7 volumes whose right answer was published.

    uv run evidence/volumes.py           about 10 seconds. Needs data/cryoet and data/placenta (evidence/README.md, "Run it again")

It reads only submission/*.csv, the masks and the right answers. For each volume: the overlap (Dice) of each mask with the right answer, and how well our order
follows it (Spearman: 1 is the same order, 0 is luck, -1 is upside down). Masks that are copies of each other share a place."""
import csv, hashlib, pathlib
import numpy as np
import tifffile
from scipy.stats import rankdata, spearmanr

REPO = pathlib.Path(__file__).resolve().parent.parent
for kind, where in (("vesicle", "data/cryoet/CryoET_Synaptic_Vesicle"), ("placenta", "data/placenta/Hackathon")):
    files = [r["file"] for r in csv.DictReader(open(REPO / f"submission/{kind}_ranking.csv"))]
    given = {f.name for f in (REPO / where / "segmentations").glob("*_pred_*.tif*")}
    assert sorted(files) == sorted(given), "the file does not hold each mask once"
    orders = []
    print(f"\n{kind}: {len(files)} masks of {len({f.split('_pred_')[0] for f in files})} volumes, each mask once\n\n| Volume | Order, 1 is perfect | Our first mask is the best one | Overlap of our first mask | of the best mask |\n|---|---|---|---|---|")
    for answer in sorted((REPO / where / "sample_groundtruth").glob("*_gt.tif*")):
        volume, right = answer.name.split("_gt")[0], tifffile.imread(answer) > 0
        overlap, copies = [], []
        for f in (f for f in files if f.startswith(volume + "_pred_")):
            m = tifffile.imread(REPO / where / "segmentations" / f) > 0
            overlap.append(2 * int((m & right).sum()) / (int(m.sum()) + int(right.sum()))); copies.append(hashlib.sha1(np.packbits(m)).hexdigest())
        place = rankdata([copies.index(c) for c in copies])  # the first row is place 1
        orders.append(spearmanr(-place, overlap)[0])
        print(f"| {volume} | {orders[-1]:.2f} | {'yes' if np.isclose(overlap[0], max(overlap)) else 'no'} | {overlap[0]:.3f} | {max(overlap):.3f} |")
    print(f"\nOn average {np.mean(orders):.2f}, from {min(orders):.2f} to {max(orders):.2f}, on {len(orders)} volumes.")
