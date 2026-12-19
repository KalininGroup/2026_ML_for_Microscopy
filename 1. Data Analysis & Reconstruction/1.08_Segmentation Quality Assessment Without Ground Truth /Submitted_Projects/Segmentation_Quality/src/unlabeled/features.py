"""Shape cues of one candidate, as shares of its own volume or surface."""
import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import device
from .config import DATASETS, MIN_VOXELS
from .preprocessing.masks import read_mask


# --------------------------------------------------------------------------
# Shape cues. Every function takes xp (numpy or cupy) and nd (the matching
# scipy.ndimage), so the same code runs on the CPU or a CUDA GPU (device.py).
# --------------------------------------------------------------------------
def box_mean(nd, mask, size):
    return nd.uniform_filter(mask.astype(np.float32), size, mode="nearest")


def opening(nd, mask, k):
    """Voxels that fit inside a k x k x k box: thick parts and blobs."""
    core = box_mean(nd, mask, k) > 1 - 0.5 / k ** 3
    return (box_mean(nd, core, k) > 0.5 / k ** 3) & mask


def closing(nd, mask, k):
    """Mask with gaps narrower than about k voxels filled in."""
    grown = box_mean(nd, mask, k) > 0.5 / k ** 3
    return box_mean(nd, grown, k) > 1 - 0.5 / k ** 3


def bounds(xp, mask, margin):
    """Box around all labelled voxels, widened by `margin` on each side."""
    box = []
    for axis in range(mask.ndim):
        others = tuple(a for a in range(mask.ndim) if a != axis)
        hit = xp.flatnonzero(mask.any(axis=others))
        box.append(slice(max(0, int(hit[0]) - margin), int(hit[-1]) + 1 + margin))
    return tuple(box)


def ring_cues(xp, nd, mask):
    """Slice by slice: how much of the mask forms closed rings."""
    n4 = ndi.generate_binary_structure(3, 1)
    n8 = np.ones((3, 3, 3), bool)
    n4[0] = n4[2] = n8[0] = n8[2] = False  # connect within slices only
    holes, n = nd.label(~mask, n4)
    n = int(n)
    sizes = xp.bincount(holes.ravel(), minlength=n + 1)
    lumen = sizes >= 12
    lumen[0] = False
    for edge in (holes[:, 0], holes[:, -1], holes[:, :, 0], holes[:, :, -1]):
        lumen[xp.unique(edge)] = False  # open to the outside
    around_lumen = nd.binary_dilation(lumen[holes], xp.asarray(n8)) & mask
    del holes
    arcs, n = nd.label(mask, n8)
    n = int(n)
    sizes = xp.bincount(arcs.ravel(), minlength=n + 1)
    sizes[0] = 0
    closed = xp.zeros(n + 1, bool)
    closed[xp.unique(arcs[around_lumen])] = True
    closed[0] = False
    large = sizes >= 20
    total = int(sizes.sum())
    return {"closed": int(sizes[closed].sum()) / total,
            "closed_n": int((closed & large).sum()) / max(1, int(large.sum())),
            "small_arcs": int(sizes[large & (sizes < 60)].sum()) / total}


def shape_cues(mask, rings, xp=np, nd=ndi):
    """All cues of one candidate, as fractions of its own volume. `mask` is a
    numpy array; it is moved to the GPU when xp is cupy."""
    mask = xp.asarray(mask)
    volume = int(mask.sum())
    cues = {"volume": volume, "log_volume": np.log(max(volume, 1)),
            "log_fill": np.log(max(volume, 1) / mask.size)}
    if volume < MIN_VOXELS:
        return cues
    mask = mask[bounds(xp, mask, 10)]  # work only around the labelled region
    for k in (3, 5):  # what changes when the surface is smoothed
        smooth = box_mean(nd, mask, k) > 0.5
        cues[f"removed{k}"] = int((mask & ~smooth).sum()) / volume
        cues[f"added{k}"] = int((smooth & ~mask).sum()) / volume
    for k in (5, 7, 9):
        cues[f"blob{k}"] = int(opening(nd, mask, k).sum()) / volume
    for k in (3, 5):
        cues[f"gaps{k}"] = int(closing(nd, mask, k).sum()) / volume - 1
    sizes = xp.bincount(nd.label(mask)[0].ravel())[1:]
    cues["log_tiny"] = np.log(int((sizes < 30).sum()) / volume * 1e4 + 1)
    # Share of the surface lying on flat, axis-aligned faces (block cuts)
    total = flat = 0
    for axis in range(3):
        step = xp.diff(mask.astype(np.int8), axis=axis)
        size = [5, 5, 5]
        size[axis] = 1
        for side in (1, -1):
            face = step == side
            total += int(face.sum())
            full = box_mean(nd, face, size) > 0.98
            flat += int(((box_mean(nd, full, size) > 0.01) & face).sum())
    total = max(total, 1)  # a completely filled block has no surface
    cues["flat"] = flat / total
    cues["surface"] = total / volume
    cues["log_surface"] = np.log(cues["surface"])
    if rings:
        cues.update(ring_cues(xp, nd, mask))
    return cues


def measure_file(path, prefix):
    """Cues of one file, on the chosen device. Runs in a worker process."""
    step = DATASETS[prefix]["step"]
    try:
        mask = read_mask(path)[::step, ::step, ::step].copy()
        return device.run(lambda xp, nd: shape_cues(mask, prefix == "CryoET", xp, nd)), None
    except Exception as err:
        return None, f"{path.name}: {type(err).__name__}: {err}"


def cache_version(prefix):
    """Fingerprint of the code and settings that the cues depend on. The
    device (CPU or GPU) is not part of it: both give the same cues."""
    from . import cache as cc
    from . import features as this_module
    from .preprocessing import masks
    return cc.code_version([masks, this_module],
                           [prefix, DATASETS[prefix]["step"], MIN_VOXELS])


def measure(volumes, prefix, jobs, cache=None):
    """Cues of all candidates. Results are cached in data/cache and reused
    while the measuring code, its settings and the input file are unchanged
    (see cache.py), so an interrupted run also continues where it stopped."""
    from . import cache as cc
    cache = cc.cache_path(f"cues_{prefix}.csv")
    version = cache_version(prefix)
    files = [(v, f) for v, d in volumes.items() for f in d["candidates"]]
    stamps = {f.name: cc.file_stamp(f) for _, f in files}
    table = cc.load(cache, version, stamps,
                    needed=[*DATASETS[prefix]["cues"], *DATASETS[prefix]["context"]])
    done = set(table["file"])
    todo = [(v, f) for v, f in files if f.name not in done]
    print(f"{len(files)} candidates in {len(volumes)} volumes, {len(todo)} to measure")
    if not todo:
        return table[table["file"].isin({f.name for _, f in files})].reset_index(drop=True), []
    results = joblib.Parallel(n_jobs=jobs, return_as="generator", pre_dispatch="n_jobs")(
        joblib.delayed(measure_file)(f, prefix) for _, f in todo)
    rows, errors = table.to_dict("records"), []
    for n, ((v, f), (cues, err)) in enumerate(zip(todo, results), 1):
        print(f"\r  {n}/{len(todo)}", end="", flush=True)
        if err:
            errors.append(err)
            continue
        rows.append({"volume_id": v, "file": f.name, "cache_version": version,
                     "file_stamp": stamps[f.name], **cues})
        if n % 10 == 0 or n == len(todo):
            pd.DataFrame(rows).to_csv(cache, index=False)
    print()
    table = pd.DataFrame(rows)
    names = {f.name for _, f in files}
    return table[table["file"].isin(names)].reset_index(drop=True), errors
