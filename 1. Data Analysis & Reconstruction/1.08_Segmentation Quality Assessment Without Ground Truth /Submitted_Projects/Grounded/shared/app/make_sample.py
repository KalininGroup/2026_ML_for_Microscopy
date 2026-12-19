# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""Makes mask_inbox/sample, mask_inbox/scene and loop/scene from the lamella set in data/fibsem: uv run shared/app/make_sample.py

The images were chosen by eye, so that they do not look alike: most are accepted, some need a person, and two are really bad. The reader gives dev images only and never the mask a person corrected. Nothing is changed but the size."""
import json, os, pathlib, shutil
import tifffile
os.environ["GROUNDED_DEV"] = "1"  # our own view of data/fibsem: dev images only, and the masks by the name of their model
from mask_inbox import HERE, readers

ACCEPTED = "0004 0007 0018 0044 0054 0060 0067 0102 0127 0129 0157 0159"
ASKS = "0022 0059 0096 0112 0147 0169"
BAD = "0034 0084"
SCENE = "0019 0020 0115 0149"  # only for the loop, loop/run.py: one place, seen four times. The tool asks about each
PERSON = "0146"  # only for the loop too: one that a person corrects, with answers that were checked against the corrected mask
SAME = "0013 0057 0074 0078"  # only for the sample page and its tour, server.py: another place, seen four times, and the mask fits each time. With the mask of
# one model, so that every version of the judge asks about them

cases = {c["id"]: c for c in readers.scan(HERE.parents[2] / "data/fibsem")["cases"]}
for folder, ids in (HERE / "sample", f"{ACCEPTED} {ASKS} {BAD}"), (HERE / "scene", SAME), (HERE.parent / "loop/scene", f"{SCENE} {PERSON}"):
    for part in ("images", "masks"):
        shutil.rmtree(folder / part, ignore_errors=True)
    for id in (f"img_{n}" for n in ids.split()):
        image, (y, x) = readers.image(cases[id]["image"])
        h, w = (n // 2 for n in image.shape)
        small = image[:2 * h, :2 * w].reshape(h, 2, w, 2).mean((1, 3)).round().astype(image.dtype)  # the mean of each 2 x 2 pixels
        size = json.dumps({"pixel_size": {"x": 2 * x / 1e9, "y": 2 * y / 1e9}})
        for path, a in [(f"images/{id}.tif", small)] + [(f"masks/{source}/{id}.tif", tifffile.imread(f)[1::2, 1::2]) for source, f in cases[id]["masks"] if source == "model_1" or ids != SAME]:
            path = folder / path
            path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, a, compression="zlib", compressionargs={"level": 9}, predictor=True, description=size, software="", metadata=None)
