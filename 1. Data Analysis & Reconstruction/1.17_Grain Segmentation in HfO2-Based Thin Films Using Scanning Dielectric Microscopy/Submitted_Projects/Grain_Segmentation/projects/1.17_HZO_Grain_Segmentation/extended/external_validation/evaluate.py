"""Usage: python evaluate.py PROJECT_DIRECTORY ARCHIVE_DIRECTORY NEW_RUN_DIRECTORY"""

import hashlib
import io
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries

project, cache, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(project.resolve()))
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects
from src.segmentation.marker_refinement import gradient_relief, watershed_with_markers
from src.segmentation.threshold_methods import _image_01
from src.segmentation.watershed_methods import marker_controlled_watershed

here = Path(__file__).parent
cfg = json.loads((here / "config.json").read_bytes())
out.mkdir(parents=True, exist_ok=True)
cache.mkdir(parents=True, exist_ok=True)
md5 = {
    "TBM": "e391d82d511d5a7afafecbf078d138e5",
    "UO2": "86e714b197cfc29a2ea8e873152aedb8",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pairs(z, ds):
    files = sorted(
        n for n in z.namelist() if n.endswith(".png") and not n.startswith("__")
    )
    if ds == "TBM":
        parents = {}
        for n in files:
            if n.startswith("TBM/input_image/"):
                parents.setdefault(int(Path(n).stem.split("-")[0]), n)
        for parent in sorted(parents)[: cfg[ds]["n"]]:
            n = parents[parent]
            yield str(parent), n, n.replace("/input_image/", "/expert_label/")
    else:
        for n in files:
            if n.startswith("Data/TrainValidData/Images/"):
                key = Path(n).stem.split("_")[0]
                if key != "D4":
                    yield key, n, "Data/TrainValidData/GrainBoundary/" + key + "_GT.png"
        yield (
            "T1",
            next(n for n in files if n.startswith("Data/TestData/T1/Images/")),
            "Data/TestData/T1/T1_GT.png",
        )


def algorithms(im):
    a = cfg["A"]
    lab, info = marker_controlled_watershed(im, **a)
    # Mirror the original peak call for display. Segmentation comes from the original module.
    sm = ndi.gaussian_filter(_image_01(im), a["smoothing_sigma"])
    fg = remove_small_objects(
        sm > info["foreground_threshold_value"], max_size=a["min_area"] - 1
    )
    pts = peak_local_max(
        ndi.distance_transform_edt(fg),
        labels=fg,
        min_distance=a["marker_min_distance"],
        exclude_border=False,
    )
    assert len(pts) == info["marker_count"]
    yield "A", lab, pts
    sigma, h, d = cfg["B"]
    lab, pts, _ = watershed_with_markers(
        gradient_relief(im, sigma), depth=h, min_distance=d
    )
    yield "B", lab, pts
    sigma, h, nom = cfg["C"]
    relief = gradient_relief(im, sigma)
    for d in cfg["distances"]:
        lab, pts, _ = watershed_with_markers(relief, depth=h, min_distance=d)
        yield "C" if d == nom else "d" + str(d), lab, pts


def near(mask, tol):
    return ndi.distance_transform_edt(~mask) <= tol if mask.any() else mask.copy()


def score(pred, ref, tol):
    hit = pred & near(ref, tol)
    found = ref & near(pred, tol)
    p = hit.sum() / pred.sum() if pred.any() else 0.0
    r = found.sum() / ref.sum() if ref.any() else np.nan
    return p, r, 2 * p * r / (p + r) if p + r else 0.0, hit, found


def sizes(labels):
    ids, area = np.unique(labels[labels > 0], return_counts=True)
    frame = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return area, area[~np.isin(ids, frame)]


def partition(gt, lab):
    valid = gt > 0
    x, y = gt[valid].astype("int64"), lab[valid].astype("int64")
    n = len(x)
    a, b = np.bincount(x), np.bincount(y)
    keys, counts = np.unique(x * len(b) + y, return_counts=True)

    def pairs(v):
        return np.sum(v * (v - 1) / 2)

    expected = pairs(a) * pairs(b) / (n * (n - 1) / 2)
    denom = (pairs(a) + pairs(b)) / 2 - expected
    result = dict(
        ari=(pairs(counts) - expected) / denom if denom else 1.0,
        vi_split=np.sum(counts * np.log2(a[keys // len(b)] / counts)) / n,
        vi_merge=np.sum(counts * np.log2(b[keys % len(b)] / counts)) / n,
        coverage=(lab > 0).mean(),
    )
    for suffix, u, v in zip(
        ["", "_interior"], sizes(gt), sizes(np.where(valid, lab, 0))
    ):
        result["ref_count" + suffix] = len(u)
        result["count" + suffix] = len(v)
        bias = (len(v) - len(u)) / len(u) if len(u) else np.nan
        result["count_bias" + suffix] = bias
        result["count_error" + suffix] = abs(bias)
        for name, fn in [
            ("area", lambda a: a),
            ("diameter", lambda a: 2 * np.sqrt(a / np.pi)),
        ]:
            result[name + "_w1" + suffix] = (
                wasserstein_distance(fn(u), fn(v)) if len(u) * len(v) else np.nan
            )
    for prefix in ["", "ref_"]:
        result[prefix + "frame_count"] = (
            result[prefix + "count"] - result[prefix + "count_interior"]
        )
    return result


def png(folder, name, data):
    if data.dtype == bool:
        data = data.astype("uint8") * 255
    if data.dtype not in [np.uint8, np.uint16]:
        assert data.max() < 65536
        data = data.astype("uint16")
    Image.fromarray(data).save(folder / (name + ".png"))


def evaluate(ds, key, im, band, folder):
    gt = ndi.label(~band)[0]
    valid = np.zeros_like(band)
    w = cfg["frame"]
    valid[w:-w, w:-w] = True
    ref = skeletonize(band) & valid
    png(folder, "input", im)
    png(folder, "reference_band", band)
    png(folder, "reference", ref)
    png(folder, "proxy", gt)
    rows = []
    for method, lab, pts in algorithms(im):
        pred = skeletonize(find_boundaries(lab, connectivity=1, mode="thick")) & valid
        p, r, f, hit, found = score(pred, ref, cfg["tolerance"])
        null = score(np.rot90(pred, 2), ref, cfg["tolerance"])[2]
        row = dict(
            dataset=ds,
            image=key,
            method=method,
            markers=len(pts),
            precision=p,
            recall=r,
            f1=f,
            false_fraction=1 - p,
            missed_fraction=1 - r,
            exact_f1=score(pred, ref, 0)[2],
            rotated_f1=null,
            ref_pixels=int(ref.sum()),
            pred_pixels=int(pred.sum()),
            **partition(gt, lab),
        )
        if method == "d0":
            initial = found
        if method == "C":
            lost = initial & ~found
            png(folder, "lost_d0_to_6", lost)
            row.update(
                lost_fraction=lost.sum() / max(1, ref.sum()),
                gained_fraction=(found & ~initial).sum() / max(1, ref.sum()),
            )
        png(folder, method + "_labels", lab)
        if method in ("A", "B", "C"):
            markers = np.zeros_like(pred)
            markers[tuple(pts.T)] = True
            for name, data in dict(
                markers=markers, matched=hit, false=pred & ~hit, missed=ref & ~found
            ).items():
                png(folder, method + "_" + name, data)
        rows.append(row)
    return rows


manifest = dict(
    python=platform.python_version(),
    packages={
        k: version(k)
        for k in [
            "numpy",
            "scipy",
            "pandas",
            "scikit-image",
            "Pillow",
            "matplotlib",
            "tifffile",
        ]
    },
    code={
        f.name: sha(f.read_bytes())
        for f in [here / "config.json", here / "VALIDATION_PROTOCOL.md", Path(__file__)]
    },
    modules={
        name: sha((project / "src/segmentation" / name).read_bytes())
        for name in [
            "marker_refinement.py",
            "boundary_core.py",
            "watershed_methods.py",
            "threshold_methods.py",
        ]
    },
    archives={},
    images=[],
)
rows = []
for ds in md5:
    path = cache / cfg[ds]["archive"]
    url = (
        f"https://zenodo.org/api/records/{cfg[ds]['record']}/files/{path.name}/content"
    )
    if not path.exists():
        raise FileNotFoundError(f"Supply {path} from {url}")
    assert hashlib.md5(path.read_bytes()).hexdigest() == md5[ds]
    manifest["archives"][ds] = dict(url=url, md5=md5[ds], sha256=sha(path.read_bytes()))
    with ZipFile(path) as z:
        selected = list(pairs(z, ds))
        assert len(selected) == cfg[ds]["n"]
        for key, image, mask in selected:
            folder = out / "maps" / ds / key
            folder.mkdir(parents=True, exist_ok=True)
            data = [z.read(n) for n in (image, mask)]
            images = [Image.open(io.BytesIO(b)) for b in data]
            assert images[0].size == images[1].size
            width, height = images[0].size
            side = cfg[ds].get("crop", max(width, height))
            x, y = max(0, (width - side) // 2), max(0, (height - side) // 2)
            box = (x, y, x + min(width, side), y + min(height, side))
            im, maskimage = [np.asarray(a.crop(box).convert("L")) for a in images]
            band = maskimage < 128 if ds == "TBM" else maskimage > 127
            item = dict(
                dataset=ds,
                image=key,
                input=image,
                mask=mask,
                size=[width, height],
                box=list(box),
                input_sha256=sha(data[0]),
                mask_sha256=sha(data[1]),
            )
            manifest["images"].append(item)
            record = folder / "metrics.json"
            if record.exists():
                saved = json.loads(record.read_text())
                assert (
                    saved["item"] == item
                    and saved["code"] == manifest["code"]
                    and saved["modules"] == manifest["modules"]
                )
                rows.extend(saved["rows"])
                continue
            field = evaluate(ds, key, im, band, folder)
            record.write_text(
                json.dumps(
                    dict(
                        item=item,
                        rows=field,
                        code=manifest["code"],
                        modules=manifest["modules"],
                    ),
                    default=float,
                )
            )
            rows.extend(field)
            print(ds, key, flush=True)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
df = pd.DataFrame(rows)
df.to_csv(out / "metrics.csv", index=False)
df.drop(columns="image").groupby(["dataset", "method"]).describe().stack(
    level=0, future_stack=True
).to_csv(out / "summary.csv")
