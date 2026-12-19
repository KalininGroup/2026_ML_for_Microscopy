"""Screen the two local archives without reading any algorithm scores."""

import base64
import hashlib
import io
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

root = Path(__file__).resolve().parent
cache = root.parent / "cache"

import cv2

cv2.setNumThreads(1)
cv2.setRNGSeed(117)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def rank(key):
    return digest(("HZO117" + key).encode())


def gray(b):
    return np.array(Image.open(io.BytesIO(b)).convert("L"))


def load(z, name, ds):
    if ds == "SEM":
        j = json.loads(z.read(name))
        im = gray(base64.b64decode(j["imageData"]))
        assert im.shape == (j["imageHeight"], j["imageWidth"])
        canvas = Image.new("I", im.shape[::-1])
        draw = ImageDraw.Draw(canvas)
        for i, s in enumerate(j["shapes"], 1):
            if s["label"] == "ABX3":
                assert s["shape_type"] == "polygon"
                draw.polygon([tuple(pt) for pt in s["points"]], fill=i)
        labels = np.array(canvas)
    else:
        im = gray(z.read(name))
        mask = gray(z.read(name.replace("/images/", "/masks/").replace(".jpg", ".png")))
        assert im.shape == mask.shape and set(np.unique(mask)) == {0, 1}
        labels = ndi.label(mask)[0]
    return im, labels


def crop(im):
    h, w = im.shape
    a, b = min(256, int(h * 0.68)), min(256, int(w * 0.8))
    return np.s_[(h - a) // 2 : (h - a) // 2 + a, (w - b) // 2 : (w - b) // 2 + b]


def describe(im):
    scale = min(1.0, 640 / max(im.shape))
    small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    valid = np.zeros_like(small)
    h, w = small.shape
    valid[h // 7 : -h // 7, w // 12 : -w // 12] = 255
    kp, desc = cv2.SIFT_create(nfeatures=350).detectAndCompute(small, valid)
    thumb = cv2.resize(im, (48, 48), interpolation=cv2.INTER_AREA).astype(float)
    return np.array([p.pt for p in kp]), desc, thumb


def overlap(first, second):
    a, d, x = first
    b, e, y = second
    corr = np.corrcoef(x.ravel(), y.ravel())[0, 1]
    if d is None or e is None or min(len(d), len(e)) < 2:
        return corr, 0
    pairs = cv2.BFMatcher().knnMatch(d, e, k=2)
    reverse = {
        p.queryIdx: p.trainIdx
        for p, q in cv2.BFMatcher().knnMatch(e, d, k=2)
        if p.distance < 0.72 * q.distance
    }
    good = [
        p
        for p, q in pairs
        if p.distance < 0.72 * q.distance and reverse.get(p.trainIdx) == p.queryIdx
    ]
    if len(good) < 6:
        return corr, 0
    _, mask = cv2.estimateAffinePartial2D(
        np.array([a[p.queryIdx] for p in good]),
        np.array([b[p.trainIdx] for p in good]),
        ransacReprojThreshold=3,
    )
    return corr, int(mask.sum()) if mask is not None else 0


def main():
    records = []
    fingerprints = {}
    for ds, archive, md5 in [
        ("SEM", "seg6", "a3f3af2f688b92aec479465e60dcfaac"),
        ("RG", "Grain.zip", "b6c9d5d98b5c0001e12e4ee9a0582b86"),
    ]:
        path = cache / archive
        assert hashlib.md5(path.read_bytes()).hexdigest() == md5
        with ZipFile(path) as z:
            groups = {}
            for name in sorted(z.namelist()):
                if ds == "SEM" and name.endswith(".json"):
                    j = json.loads(z.read(name))
                    if not any(s["label"] == "ABX3" for s in j["shapes"]):
                        continue
                    group = "SEM" + j["imagePath"].split("-")[0]
                elif ds == "RG" and "/images/RG" in name:
                    group = Path(name).stem.split("_")[0]
                else:
                    continue
                groups.setdefault(group, []).append(name)
            for key in sorted(groups, key=rank)[:21]:
                name = min(groups[key], key=lambda n: Path(n).name)
                im, labels = load(z, name, ds)
                fingerprints[key] = describe(im)
                area = crop(im)
                records.append(
                    dict(
                        key=key,
                        dataset=ds,
                        member=name,
                        related=len(groups[key]),
                        height=im.shape[0],
                        width=im.shape[1],
                        image_hash=digest(im.tobytes()),
                        label_hash=digest(labels.tobytes()),
                        support=(labels[area] > 0).mean(),
                        components=len(np.unique(labels[area][labels[area] > 0])),
                    )
                )
    previous = sorted(
        (root.parent / "external_validation/results/maps").glob("*/*/input.png")
    )
    if len(previous) != 30:
        raise ValueError("Prepare all 30 external validation fields first")
    for file in previous:
        fingerprints["old_" + file.parent.parent.name + file.parent.name] = describe(
            gray(file.read_bytes())
        )
    rejected = set()
    checks = []
    for a, b in itertools.combinations(fingerprints, 2):
        if a.startswith("old_"):
            continue
        corr, hits = overlap(fingerprints[a], fingerprints[b])
        if corr > 0.93 or hits >= 8:
            rejected.add(a if b.startswith("old_") else b)
        checks.append((a, b, corr, hits))
    pd.DataFrame(checks, columns=["first", "second", "correlation", "inliers"]).to_csv(
        root / "overlap.csv", index=False
    )
    df = pd.DataFrame(records)
    df["split"] = "excluded"
    for ds, g in df[~df.key.isin(rejected)].groupby("dataset"):
        df.loc[g.index, "split"] = "development"
        df.loc[g.index[2::3], "split"] = "holdout"
    df.to_csv(root / "fields.csv", index=False)
    print(df.groupby(["dataset", "split"]).size(), rejected)
    print(df.groupby("dataset")[["support", "components"]].min())


if __name__ == "__main__":
    main()
