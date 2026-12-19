"""Vesicles only: does each candidate sit on the dark membranes of the image?"""
import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import tifffile

from . import device
from .config import MIN_CONTRAST, MIN_VOXELS
from .preprocessing.images import prepare_photo
from .preprocessing.masks import read_mask


def contrast(mask, photo, xp=np, nd=ndi):
    """Brightness just outside minus just inside the mask, in standard
    deviations. About 1 on membranes, about 0 in the wrong place."""
    mask = xp.asarray(mask)
    gpu = {"brute_force": True} if xp is not np else {}  # CuPy needs it for iterations > 1
    inside = photo[mask & ~nd.binary_erosion(mask, iterations=3, **gpu)]
    outside = photo[nd.binary_dilation(mask, iterations=3, **gpu) & ~mask]
    if inside.size < MIN_VOXELS or outside.size < MIN_VOXELS:
        return np.nan
    return float((outside.mean() - inside.mean())
                 / xp.sqrt((inside.var() + outside.var()) / 2))


def volume_contrasts(xp, nd, image, candidates):
    photo = prepare_photo(image, xp, nd)
    rows = []
    for f in candidates:
        try:
            mask = read_mask(f)
        except Exception:
            rows.append((f.name, np.nan))  # unreadable: reported where it is measured
            continue
        if mask.shape != photo.shape:
            rows.append((f.name, np.nan))  # reported by check_volumes
            continue
        rows.append((f.name, contrast(mask, photo, xp, nd)))
    return rows


def check_volume(volume, candidates):
    """Contrast of all candidates of one volume. Runs in a worker process."""
    path = photo_path(volume, candidates)
    if path is None:
        return [], f"{volume}: photo not found, placement not checked"
    try:
        image = np.squeeze(tifffile.imread(path))
        return device.run(volume_contrasts, image, candidates), None
    except Exception as err:
        return [], f"{volume}: placement not checked, {type(err).__name__}: {err}"


def photo_path(volume, candidates):
    return next((candidates[0].parent.parent / "image").glob(f"{volume}.tif*"), None)


def cache_version():
    """Fingerprint of the code the contrasts depend on (not the device)."""
    from . import cache as cc
    from . import placement as this_module
    from .preprocessing import images, masks
    return cc.code_version([masks, images, this_module])


def check_placement(volumes, table, jobs, cache=None):
    """Add the columns photo_contrast and misplaced to the table. Contrasts are
    cached in data/cache and reused while the code, the mask and the image are
    unchanged (see cache.py)."""
    from . import cache as cc
    cache = cc.cache_path("photo_CryoET.csv")
    version = cache_version()
    stamps = {}
    for v, d in volumes.items():
        photo = photo_path(v, d["candidates"])
        for f in d["candidates"]:
            stamps[f.name] = cc.file_stamp(f, photo)
    old = cc.load(cache, version, stamps, needed=["photo_contrast"])
    done = set(old["file"])
    todo = {v: d["candidates"] for v, d in volumes.items()
            if not {f.name for f in d["candidates"]} <= done}
    print(f"Comparing {len(todo)} volumes with their photos")
    results = joblib.Parallel(n_jobs=jobs)(
        joblib.delayed(check_volume)(v, files) for v, files in todo.items())
    new = pd.DataFrame(sum((rows for rows, _ in results), []), columns=["file", "photo_contrast"])
    new["cache_version"] = version
    new["file_stamp"] = new["file"].map(stamps)
    known = pd.concat([old[~old["file"].isin(new["file"])], new]) if len(old) else new
    known.to_csv(cache, index=False)
    table = table.merge(known[["file", "photo_contrast"]], on="file", how="left")
    c = table["photo_contrast"].astype(float)
    table["misplaced"] = c < MIN_CONTRAST * c.groupby(table["volume_id"]).transform("median")
    return table, [err for _, err in results if err]
