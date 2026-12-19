"""Shared helpers for task 1.2 (Fill the Gaps): data split, column-linear fill, mask-aware U-Net."""
import sys, zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # recon-a/
KIT = ROOT / 'kit12m'
sys.path.insert(0, str(KIT))
from scar import make_mask, read_image, random_specs  # noqa: E402

IMG_DIR = ROOT / 'data12' / 'Images'
TEST_DIR = ROOT / 'run12' / 'clean'
EXTS = ('.png', '.tif', '.tiff')


def all_images():
    return sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in EXTS)


def split(guard=3, n_cal=60, seed=1):
    """Train / calibration lists. Test = run12/clean (24 imgs). Frames within +-guard positions
    of a test image (sorted filename order = acquisition order inside a series) are dropped,
    so near-duplicate neighbouring frames never reach training or calibration."""
    imgs = all_images()
    names = [p.name for p in imgs]
    test = {p.name for p in TEST_DIR.iterdir() if p.suffix.lower() in EXTS}
    assert len(test) == 24
    banned = set()
    for i, n in enumerate(names):
        if n in test:
            banned.update(range(max(0, i - guard), min(len(names), i + guard + 1)))
    pool = [imgs[i] for i in range(len(imgs)) if i not in banned]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool))
    cal = [pool[i] for i in sorted(idx[:n_cal])]
    train = [pool[i] for i in sorted(idx[n_cal:])]
    return train, cal, sorted(TEST_DIR.iterdir())


def channels(img):
    """(H,W) or (H,W,C) -> list of 2D float64 arrays."""
    a = np.asarray(img, dtype=np.float64)
    return [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[-1])]


def linear_fill(x, miss):
    """Per-column linear interpolation over missing pixels (the baseline). x: 2D, miss: bool 2D."""
    out = np.array(x, dtype=np.float64, copy=True)
    rows = np.arange(x.shape[0])
    for c in range(x.shape[1]):
        m = miss[:, c]
        if not m.any():
            continue
        if m.all():
            out[:, c] = np.nan
            continue
        g = ~m
        out[m, c] = np.interp(rows[m], rows[g], x[g, c])
    if np.isnan(out).any():                      # fully missing columns: copy row-wise interp
        for r in range(out.shape[0]):
            bad = np.isnan(out[r])
            if bad.any() and (~bad).any():
                out[r, bad] = np.interp(np.where(bad)[0], np.where(~bad)[0], out[r, ~bad])
        out[np.isnan(out)] = np.nanmean(out) if np.isfinite(np.nanmean(out)) else 0.0
    return out


def scar_seed(stem, label, base=0, v=0):
    return (base * 1_000_003 + zlib.crc32(f"{stem}|{label}|{v}".encode())) % (2 ** 32)


def cli_mask(shape, stem, specs, label, base=0):
    """Exactly the mask scar.py's CLI draws for this file stem / label / base seed."""
    rng = np.random.default_rng(scar_seed(stem, label, base))
    return make_mask(shape, specs, seed=int(rng.integers(2 ** 32)))


def norm_stats(x, miss):
    obs = x[~miss]
    mu = float(obs.mean())
    s = float(obs.std()) + 1e-6 * (float(np.abs(obs).max()) + 1.0)
    return mu, s


# ---------------------------------------------------------------- model
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU())


class UNet(nn.Module):
    """Input: [linear fill (normalised), mask]. Output: [residual mean, log sigma] in normalised units."""
    def __init__(self, cin=2, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList()
        c = cin
        for co in ch:
            self.down.append(block(c, co)); c = co
        self.mid = block(ch[-1], ch[-1])
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(nn.ModuleDict({'t': nn.ConvTranspose2d(c, co, 2, stride=2), 'b': block(2 * co, co)}))
            c = co
        self.head = nn.Conv2d(c, 2, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** (len(self.down) - 1)
        ph, pw = (-H) % m, (-W) % m
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for u in self.up:
            x = u['t'](x)
            x = u['b'](torch.cat([x, skips.pop()], 1))
        out = self.head(x)[..., :H, :W]
        return out[:, :1], out[:, 1:2].clamp(-8, 4)


def predict(model, x, miss, device, tta=True):
    """x: 2D array with any value at missing pixels; miss: bool. Returns (recon, sigma) in data units,
    measured pixels kept exactly."""
    lf = linear_fill(np.where(miss, 0.0, x), miss)
    mu, s = norm_stats(x, miss)
    inp = np.stack([(lf - mu) / s, miss.astype(np.float64)])[None].astype(np.float32)
    t = torch.from_numpy(inp).to(device)
    flips = [[], [-1], [-2], [-2, -1]] if tta else [[]]
    rs, ls = [], []
    with torch.no_grad():
        for f in flips:
            ti = t.flip(f) if f else t
            r, l = model(ti)
            if f:
                r, l = r.flip(f), l.flip(f)
            rs.append(r[0, 0].float().cpu().numpy()); ls.append(l[0, 0].float().cpu().numpy())
    r = np.mean(rs, 0); sig = np.exp(np.mean(ls, 0))
    rec = np.where(miss, lf + r * s, x)
    return rec, np.where(miss, sig * s, 0.0)
