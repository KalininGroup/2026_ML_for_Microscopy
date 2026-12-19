"""Resumable detection stage, in three passes.

1. learned enhancers (U-Nets) in the main process, batched on the GPU when available;
2. classical enhancers and fixed detectors in a CPU process pool (BM3D, NLM, ... are CPU-only);
3. learned detectors (heatmap ensemble, ParticleLocSeg) in the main process, batched on the GPU,
   on every cached enhanced image.

Every enhanced image (main variant and perturbations) and every (detector, enhancer, variant,
image) result is one cached file holding *all* candidates and their scores; acceptance
thresholds are applied at load time (`load_det`) with the frozen tuned values, so tuning never
invalidates the cache and an interrupted run resumes where it stopped.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config, detect, tuning
from .data import manifest, read_image
from .enhance import enhance, normalize, perturb
from .store import Store

VARIANTS = ("main",) + tuple(config.PERTURBATIONS)
ALL_DETECTORS = config.FIXED_DETECTORS + config.LEARNED_DETECTORS


def _seed(image_id):
    return int.from_bytes(image_id.encode()[-8:].rjust(8, b"\0"), "little") % (2 ** 31)


def _variant_input(x, v, iid):
    """Input for variant v and the function that maps an output image back."""
    if v == "main":
        return x, (lambda y: y)
    xp, back, _ = perturb(v, x, _seed(iid))
    return xp, back


def _save_det(st, d, method, v, iid, r):
    extra = {k: np.asarray(r[k], float) for k in ("height", "spread") if k in r}
    if "a" in r:
        extra["a"] = np.array([r["a"]])
    st.save(("det", d, method, v, iid), xy=np.asarray(r["xy"], float).reshape(-1, 2),
            score=np.asarray(r["score"], float), **extra)


def _batches(items, size):
    """Group (key, array) items by shape, then cut into batches.

    `size` images of 128 x 128 pixels set the memory budget; larger images (Wei goes up to
    several hundred pixels a side) get proportionally fewer images per batch."""
    budget = size * 128 * 128
    by_shape = {}
    for key, arr in items:
        by_shape.setdefault(arr.shape, []).append((key, arr))
    for shape, group in by_shape.items():
        n = max(1, min(size, budget // int(np.prod(shape))))
        for i in range(0, len(group), n):
            yield group[i:i + n]


# ---------------------------------------------------------------- pass 1
def _learned_enhance(ds_name, ds_dir, df, methods, log, dets=()):
    from . import nets
    st = Store(ds_name)
    dev = config.device()
    for m in methods:
        net = nets.load(m.split("_")[1], config.MODELS, device=dev)
        # only where some detector still needs this output (a resumed cache keeps detections only)
        todo = [(r, v) for r in df.itertuples() for v in VARIANTS
                if not st.has("enh", m, v, r.image_id)
                and (not dets or any(not st.has("det", d, m, v, r.image_id) for d in dets))]
        items = []
        for r, v in todo:
            x = normalize(read_image(ds_dir, r._asdict())[0])
            xp, back = _variant_input(x, v, r.image_id)
            items.append(((r.image_id, v, back), xp))
        for batch in _batches(items, config.GPU_BATCH):
            outs = nets.apply_batch(net, [a for _, a in batch])
            for ((iid, v, back), _), y in zip(batch, outs):
                y = np.nan_to_num(back(y), nan=0.0, posinf=0.0, neginf=0.0)
                st.save(("enh", m, v, iid), y=y.astype(np.float32))
        if log:
            print(f"  learned enhancer {m}: {len(todo)} images on {dev}", flush=True)


# ---------------------------------------------------------------- pass 2
def _process(job):
    """One image x one enhancer: enhancement (main + perturbations), then fixed detectors."""
    ds_name, ds_dir, row, method, dets, all_dets = job
    st = Store(ds_name)
    iid = row["image_id"]
    # variants still needed by any detector (learned detectors read the saved enhanced image);
    # enhanced images are only needed to detect, and a resumed cache may lack them
    need = [v for v in VARIANTS if any(not st.has("det", d, method, v, iid) for d in all_dets)]
    if not need:
        return 0
    x = normalize(read_image(ds_dir, row)[0])
    for v in need:
        if st.has("enh", method, v, iid):
            y = st.load("enh", method, v, iid)["y"].astype(float)
        else:
            xp, back = _variant_input(x, v, iid)
            y = back(enhance(method, xp))
            if not np.isfinite(y).all():  # never let one degenerate output stop the run
                y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
            st.save(("enh", method, v, iid), y=y.astype(np.float32))
        for d in dets:
            if not st.has("det", d, method, v, iid):
                _save_det(st, d, method, v, iid, detect.run(d, y))
    return 1


# ---------------------------------------------------------------- pass 3
def _learned_detect(ds_name, df, methods, dets, log):
    from . import external, nets
    st = Store(ds_name)
    dev = config.device()
    models = {}
    if "heat" in dets:
        models["heat"] = [nets.load("heat", config.MODELS, s, device=dev)
                          for s in range(config.NET["n_ensemble"])]
    if "plseg" in dets:
        models["plseg"] = external.load(device=dev)
    for d, model in models.items():
        keys = [(m, v, iid) for m in methods for v in VARIANTS for iid in df.image_id
                if not st.has("det", d, m, v, iid)]

        def load(k):
            return k, st.load("enh", *k)["y"].astype(np.float32)

        t0 = time.time()
        with ThreadPoolExecutor(8) as pool:  # decompression releases the GIL: overlap I/O
            for i in range(0, len(keys), 512):
                items = list(pool.map(load, keys[i:i + 512]))
                for batch in _batches(items, config.GPU_BATCH):
                    arrs = [a.astype(float) for _, a in batch]
                    res = (nets.heat_ensemble_batch(arrs, model) if d == "heat"
                           else external.detect_batch(model, arrs))
                    for ((m, v, iid), _), r in zip(batch, res):
                        _save_det(st, d, m, v, iid, r)
        if log:
            print(f"  learned detector {d}: {len(keys)} images on {dev}, {time.time() - t0:.0f} s",
                  flush=True)


def stage_detect(ds_name, ds_dir, methods, dets=ALL_DETECTORS, workers=8, subsplit=None, log=True):
    df = manifest(ds_dir, subsplit)
    learned_enh = [m for m in methods if m in config.LEARNED_ENHANCERS]
    fixed = tuple(d for d in dets if d in config.FIXED_DETECTORS)
    learned_det = [d for d in dets if d in config.LEARNED_DETECTORS]
    t0 = time.time()
    if learned_enh:
        _learned_enhance(ds_name, ds_dir, df, learned_enh, log, tuple(dets))
    jobs = [(ds_name, str(ds_dir), r.to_dict(), m, fixed, tuple(dets)) for m in methods for _, r in df.iterrows()]
    n = 0
    with config.process_pool(workers) as ex:
        for k, done in enumerate(ex.map(_process, jobs, chunksize=4)):
            n += done
            if log and (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(jobs)} CPU jobs ({n} computed) {time.time() - t0:.0f} s", flush=True)
    if learned_det:
        _learned_detect(ds_name, df, methods, learned_det, log)
    if log:
        print(f"  detection done for {len(df)} images x {len(methods)} enhancers, "
              f"{time.time() - t0:.0f} s", flush=True)


def keep_mask(det, d, params=None):
    """Acceptance mask of cached candidates for detector `det` (frozen tuned thresholds)."""
    p = params or tuning.current()
    if det == "v2":
        return detect.v2_keep(d["score"], d["height"], p["v2"])
    if det == "heat":
        return d["score"] >= p["heat_threshold"]
    return np.ones(len(d["score"]), bool)


def load_det(st, det, method, variant, iid, keep_only=True, params=None):
    d = st.load("det", det, method, variant, iid)
    if keep_only:
        k = keep_mask(det, d, params)
        d = {key: (val[k] if key in ("xy", "score", "height", "spread") else val)
             for key, val in d.items()}
    return d
