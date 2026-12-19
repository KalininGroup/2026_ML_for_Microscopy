"""Shared helpers for task 1.2 (Fill the Gaps): data split, IO, linear fill, U-Net, conformal scaling."""
import re, json, hashlib
from pathlib import Path
import numpy as np, tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # recon-a/
IMG_DIR = ROOT / "data12" / "Images"
TEST_DIR = ROOT / "run12" / "clean"
GUARD = 5                                           # drop training frames within +-5 of a test frame (same series)

def load(p):
    p = Path(p)
    return tifffile.imread(p) if p.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(p))

def to_unit(a):
    """uint16/uint8 image -> float32 in [0,1] by dtype range (all images span the full range)."""
    return a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)

def _series_key(name):
    """(group, order) so frames of the same time series sort next to each other."""
    m = re.match(r"(\d{4})-(\d\d-\d\d_\d\d-\d\d-\d\d)__(\d{4})", name)
    if m: return ("ts" + m.group(1), m.group(2))
    m = re.match(r"(\d{3})\.gwy", name)
    if m: return ("n3", int(m.group(1)))
    m = re.match(r"(\d{2})\.gwy", name)
    if m: return ("n2", int(m.group(1)))
    return None

def make_split(seed=0, cal_frac=0.12):
    files = [p for p in sorted(IMG_DIR.iterdir()) if p.suffix.lower() in (".png", ".tif", ".tiff")]
    h = {hashlib.md5(load(p).tobytes()).hexdigest(): p.name for p in files}
    test = {}
    for p in sorted(TEST_DIR.iterdir()):
        test[h[hashlib.md5(load(p).tobytes()).hexdigest()]] = p.name
    groups = {}
    for p in files:
        g, o = _series_key(p.name); groups.setdefault(g, []).append((o, p.name))
    banned = set(test)
    for g, items in groups.items():
        orders = sorted(set(o for o, _ in items)); rank = {o: i for i, o in enumerate(orders)}
        trank = [rank[o] for o, n in items if n in test]
        for o, n in items:
            if any(abs(rank[o] - t) <= GUARD for t in trank): banned.add(n)
    pool = sorted(p.name for p in files if p.name not in banned)
    rng = np.random.default_rng(seed); rng.shuffle(pool)
    ncal = int(round(cal_frac * len(pool)))
    return {"test_sources": test, "guard": GUARD, "excluded_near_test": sorted(banned - set(test)),
            "cal": sorted(pool[:ncal]), "train": sorted(pool[ncal:])}

def get_split():
    f = ROOT / "run12" / "split12.json"
    if not f.exists(): f.write_text(json.dumps(make_split(), indent=1))
    return json.loads(f.read_text())

def channels(a):
    """yield 2-D unit-range channels of an image."""
    u = to_unit(a)
    return [u] if u.ndim == 2 else [u[..., c] for c in range(u.shape[-1])]

def linear_fill(img, miss):
    """per-column linear interpolation along rows (slow-scan axis) of missing pixels; img 2-D."""
    out = img.astype(np.float64).copy(); rows = np.arange(img.shape[0])
    mr = miss.any(1)
    if (miss.all(1) == mr).all() and (~mr).any():   # whole-row mask: one interpolation matrix for all columns
        good = rows[~mr]; bad = rows[mr]
        j = np.clip(np.searchsorted(good, bad), 1, len(good) - 1) if len(good) > 1 else np.zeros(len(bad), int)
        if len(good) == 1: out[bad] = img[good[0]]; return out.astype(np.float32)
        g0, g1 = good[j - 1], good[j]; t = np.clip((bad - g0) / (g1 - g0), 0, 1)[:, None]
        out[bad] = (1 - t) * img[g0] + t * img[g1]; return out.astype(np.float32)
    for x in range(img.shape[1]):
        m = miss[:, x]
        if not m.any(): continue
        if m.all(): out[:, x] = np.nan; continue
        out[m, x] = np.interp(rows[m], rows[~m], img[~m, x])
    if np.isnan(out).any():                         # fully-missing columns: fill from row-wise interp
        cols = np.arange(img.shape[1])
        for y in range(img.shape[0]):
            r = np.isnan(out[y])
            if r.any() and (~r).any(): out[y, r] = np.interp(cols[r], cols[~r], out[y, ~r])
        out = np.nan_to_num(out, nan=float(np.nanmean(out)))
    return out.astype(np.float32)

def row_masks(shape, rng, kind=None):
    """training masks (True = missing): random rows, regular rows, pixel runs, lakes-like blobs."""
    H, W = shape; m = np.zeros((H, W), bool)
    kind = kind or rng.choice(["random_rows", "random_rows", "random_rows", "regular", "runs", "blobs"])
    if kind == "random_rows":
        f = rng.uniform(0.05, 0.6); m[rng.choice(H, int(round(f * H)), replace=False)] = True
    elif kind == "regular":
        k = rng.integers(2, 6); off = rng.integers(0, k)
        if rng.random() < 0.5: m[off::k] = True
        else: m[:] = True; m[off::k] = False
    elif kind == "runs":
        for y in rng.choice(H, int(rng.uniform(0.1, 0.5) * H), replace=False):
            x = 0
            while x < W:
                x += rng.integers(5, 40); L = rng.integers(5, 40); m[y, x:x + L] = True; x += L
    else:
        yy, xx = np.mgrid[:H, :W]
        for _ in range(rng.integers(2, 8)):
            cy, cx = rng.uniform(0, H), rng.uniform(0, W); ry, rx = rng.uniform(3, H / 5), rng.uniform(3, W / 4)
            m |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        m[rng.choice(H, int(0.1 * H), replace=False)] = True
    return m

def conformal_scale(sig, err, alpha=0.10):
    """scale s so that P(|err| <= 1.645 * s * sig) = 1-alpha on calibration pixels (split conformal)."""
    score = np.concatenate(err) / (1.645 * np.maximum(np.concatenate(sig), 1e-8))
    n = score.size; q = np.quantile(score, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    return float(q)
