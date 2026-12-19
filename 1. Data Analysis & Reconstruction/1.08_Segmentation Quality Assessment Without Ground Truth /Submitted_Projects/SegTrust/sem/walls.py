"""Refine the two outer lamella boundaries using full-height image strips."""

import json

import cv2
import joblib
import numpy as np
import torch
from scipy.ndimage import median_filter
from torch import nn
from torch.nn import functional as F

from sem.boundaries import assignment
from sem.common import DEVICE, ROOT, block, sha
from sem.edges import check_edge_model as edges
from sem.features import eligible, normalize
from sem.integrity import verify_source


def sides(m):
    a = m > 0
    return np.array([a.argmax(-1), m.shape[-1] - a[..., ::-1].argmax(-1)])


HALF = 32

RANGE = 16

H = 1024

W = 1536


def geometry(ms):
    occupied = (ms > 0).sum(0) >= 2
    anchors = sides(occupied)
    valid = occupied.any(1) & (anchors[1] - anchors[0] >= 2 * HALF)
    rows = np.arange(H)
    if not valid.any():
        return np.zeros((2, H), int) + W // 2, np.zeros((2, H), bool)
    smooth = np.stack(
        [
            median_filter(
                np.interp(rows, rows[valid], a[valid]), size=31, mode="nearest"
            )
            for a in anchors
        ]
    )
    smooth = np.rint(smooth).astype(int)
    keep = (
        valid[None]
        & (smooth >= HALF)
        & (smooth <= W - HALF)
        & (abs(anchors - smooth) <= 12)
    )
    # Never analyze a location from both sides.
    keep &= (smooth[1] - smooth[0] >= 2 * HALF)[None]
    return smooth.clip(HALF, W - HALF), keep


def positions(center, half):
    delta = np.arange(-half, half)
    return center[:, :, None] + np.stack([delta, -delta - 1])[:, None, :]


def strip(image, m, q, roles):
    assert m.shape == (3, H, W) and roles.shape == (3, 3)
    anchors, valid = geometry(m)
    xx = positions(anchors, HALF)
    yy = np.arange(H)[None, :, None]
    g = normalize(image)
    cols = []

    def add(v):
        cols.append(np.broadcast_to(np.rint(v).clip(0, 255).astype("uint8"), xx.shape))

    take = lambda x: x[yy, xx]
    gray = take(g)
    add(255 * gray)
    for sigma in (1.0, 3.0, 9.0):
        blur = lambda f: cv2.GaussianBlur(f, (0, 0), sigma)
        b = take(blur(g))
        dev = np.sqrt(np.maximum(take(blur(g * g)) - b * b, 0) + 0.0002)
        add(255 * b)
        add(128 + 45 * (gray - b) / dev)
        add(dev * 950)
    for n in (5, 21, 71):
        b = take(cv2.blur(g, (1, n)))
        add(255 * b)
        add(128 + 500 * (b - gray))
    # Raw individual image-only evidence. The coordinates of the strip come from the trio.
    for field in q["image"]:
        add(take(field))
    add(np.array([0, 255])[:, None, None])
    # Remaining features describe the three candidates and their disagreement.
    a = m[:, yy, xx]
    for k in range(5):
        add((a == k).sum(0) * 85)
    v = np.einsum("as,auyx->suyx", roles, (a > 0), dtype="float64")
    for field in v:
        add(255 * field)
    for name in ("real", "individual", "shared", "coarse"):
        add(take(q[name][0]))
    for step in (1, 7, 31):
        tang = np.arange(H)
        diff = (
            anchors[:, (tang + step).clip(0, H - 1)]
            - anchors[:, (tang - step).clip(0, H - 1)]
        )
        add(
            128
            + diff[:, :, None] * np.array([1, -1])[:, None, None] * (72 / np.sqrt(step))
        )
    add(valid[:, :, None] * 255)
    f = np.ascontiguousarray(np.stack(cols, 1))
    assert f.shape == (2, 38, H, 64)
    return f, anchors, valid


D = ROOT / "walls"
ORDER = ROOT / "wall_order"

EPOCHS = (6, 12, 18)


class Along(nn.Module):
    def __init__(self, channels, n=16):
        super().__init__()
        self.start = nn.Sequential(block(channels, n), block(n, n))
        self.mid = nn.Sequential(block(n, 24), block(24, 24))
        self.deep = nn.Sequential(block(24, 32), block(32, 32))
        self.high = nn.Sequential(block(32, 40), block(40, 40))
        # Whole-strip context conditions the local representations.
        self.cond = nn.Sequential(nn.Conv2d(40, 40, 1), nn.Sigmoid())
        self.c = nn.Sequential(block(72, 32), block(32, 24))
        self.b = nn.Sequential(block(48, 24), block(24, 16))
        self.a = block(n + 16, n)

    def forward(self, x):
        pool = lambda a: F.avg_pool2d(a, (4, 1))
        up = lambda a, b: torch.cat(
            [a, F.interpolate(b, scale_factor=(4, 1), mode="nearest")], 1
        )
        a = self.start(x)
        b = self.mid(pool(a))
        c = self.deep(pool(b))
        d = self.high(pool(c))
        d = d * (0.5 + self.cond(d.mean((2, 3), keepdim=True)))
        p = self.c(up(c, d))
        q = self.b(up(b, p))
        return self.a(up(a, q))


class Heads(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.changes = nn.Conv2d(n, 1, (1, 2))
        self.odd = nn.Conv2d(n, 1, 1)
        self.fg = nn.Conv2d(n, 4, 1)

    def forward(self, x):
        z = self.changes(x)[:, 0, :, 7:40]
        invalid = self.odd(x).mean(3).transpose(1, 2)
        cut = torch.cat([z, invalid], -1)
        cond = self.fg(x)[:, :, :, 8:40].contiguous()
        return cut, cond


class Wall(nn.Module):
    def __init__(self):
        super().__init__()
        self.photometry = Along(22)
        self.photo = Heads(16)
        self.merge = Along(16 + 16)
        self.finish = Heads(16)

    def forward(self, x):
        b = x.float() / 127.5 - 1.0
        a = self.photometry(b[:, :22])
        photo = self.photo(a)
        joint = self.finish(self.merge(torch.cat([a, b[:, 22:]], 1)))
        return photo, joint


def restore():
    out = []
    for e in EPOCHS:
        ck = torch.load(D / f"epoch{e}.pt", map_location="cpu", weights_only=True)
        assert ck["epoch"] == e and ck["training"] == sha(D / "train.json")
        m = Wall()
        m.load_state_dict(ck["model"])
        out.append(m.eval().to(DEVICE))
    return out


@torch.inference_mode()
def predict(x, nets):
    b = torch.from_numpy(x[:, :, :, 8:56].copy()).to(DEVICE)
    outs = [net(b) for net in nets]
    result = []
    for j in range(2):
        cuts = torch.stack([r[j][0].softmax(-1) for r in outs]).mean(0)
        cond = torch.stack([r[j][1].softmax(1) for r in outs]).mean(0)
        result.append((cuts.cpu().numpy(), cond.cpu().numpy()))
    return result


def wall_assets():
    return {
        str(f.relative_to(ROOT)): sha(f)
        for f in [
            D / "train.json",
            ROOT / "profiles/roles.joblib",
            ROOT / "tracks/lock.json",
            *[D / f"epoch{e}.pt" for e in EPOCHS],
        ]
    }


def region(center, valid, m, q, prior):
    pix = positions(center, RANGE)
    idx = pix + np.arange(m.shape[1])[None, :, None] * m.shape[-1]
    near, extra = eligible(m, q)
    # Preserve the existing predicted crack probabilities and any region of plausible crack support.
    keep = near | extra | (prior[3] > 0)
    active = valid[:, :, None] & ~keep.ravel()[idx]
    return idx, active


def combine_wall(prior, idx, active, prob, amount):
    # Preserve ordinal uncertainty. The unsupported topology class defers to the old distribution.
    cut, labels = prob
    assert cut.shape == (2, 1024, 34) and labels.shape == (2, 4, 1024, 32)
    np.testing.assert_allclose(cut.sum(-1), 1.0, atol=1.0e-5)
    out = prior.copy()
    loc = idx[active]
    if not len(loc):
        return out
    old = prior.reshape(5, -1)[:, loc].astype("float32")
    old /= np.maximum(1.0, old.sum(0))
    inside = cut[:, :, :32].cumsum(2)[active]
    valid = np.broadcast_to(1.0 - cut[:, :, 33:], active.shape)[active]
    weight = amount * valid
    bg = (1.0 - weight) * old[0] + amount * (valid - inside)
    # Conditional material information from prior where available. Only fill unsupported labels.
    mat = labels.transpose(1, 0, 2, 3)[:, active].copy()
    mat[2] = 0
    mat /= np.maximum(mat.sum(0), 1.0e-8)
    cond = old[1:] + (1.0 - old[1:].sum(0)).clip(0, 1) * mat
    cond /= np.maximum(cond.sum(0), 1.0e-8)
    new = np.vstack([bg, (1.0 - bg) * cond])
    np.testing.assert_allclose(new.sum(0), 1.0, atol=1.0e-5)
    vals = np.rint(255 * new).clip(0, 255).astype("uint8")
    # Avoid changing an existing conditional label away from the wall through quantization alone.
    act = np.abs(bg - old[0]) >= 0.5 / 255
    out.reshape(5, -1)[:, loc[act]] = vals[:, act]
    return out


def infer(img, m, q, w, prior, nets):
    data, center, valid = strip(img, m, q, w)
    idx, active = region(center, valid, m, q, prior)
    _, wall = predict(data, nets)
    proposal = combine_wall(prior, idx, active, wall, 0.5)
    return proposal, dict(center=center, active=active)


def assets():
    return {**wall_assets(), "walls/lock.json": sha(D / "lock.json")}


def reorder(ms, base, proposal, info):
    loc = positions(info["center"], 16) + np.arange(1024)[None, :, None] * 1536
    idx = loc[info["active"]]
    if not len(idx):
        return base.copy()
    a = base.reshape(5, -1)[:, idx].astype("int32")
    b = proposal.reshape(5, -1)[:, idx].astype("int32")
    m = ms.reshape(3, -1)[:, idx]
    # Compare one foreground material with background. A zero-only wall has no informative
    # original alternative, so let its new prediction supply that material for grouping.
    fg = np.where(
        m.max(0) > 0,
        m.max(0),
        np.where(a[1:].max(0) > 0, a[1:].argmax(0) + 1, b[1:].argmax(0) + 1),
    )
    same_pair = ((m == 0) | (m == fg[None])).all(0)
    ix = np.arange(len(idx))
    use = same_pair & (fg != 3) & (a[3] == 0) & (b[3] == 0)
    for z in (a, b):
        use &= (z[0] + z[fg, ix]) * 100 >= 99 * z.sum(0)
    kind = fg * 4 + (m == 0).sum(0)
    # Every eligible group has an identical multiset of proposed labels. The entire
    # original probability vector travels together. Tie-break on prior background probability.
    focus = np.flatnonzero(use)
    pa = a[0] / np.maximum(a.sum(0), 1)
    pb = b[0] / np.maximum(b.sum(0), 1)
    prior = focus[np.lexsort((pa[focus], kind[focus]))]
    new = focus[np.lexsort((pa[focus], pb[focus], kind[focus]))]
    assert np.array_equal(kind[prior], kind[new])
    z = base.copy()
    z.reshape(5, -1)[:, idx[new]] = base.reshape(5, -1)[:, idx[prior]]
    return z


def check_wall_model():
    earlier = edges()
    cfg = json.loads((ORDER / "lock.json").read_text())
    digest = json.loads((ORDER / "frozen_code.json").read_text())
    if not (
        cfg["advance"]
        and cfg["target"] == digest["target"] == 0.95
        and cfg["choice"] == digest["choice"] == "surface"
        and cfg["threshold"] == digest["threshold"] == earlier["threshold"] == 85
        and cfg["assets"] == assets()
        and digest["selection"] == sha(ORDER / "lock.json")
        and digest["baseline"] == sha(ROOT / "tracks/lock.json")
    ):
        raise ValueError("Wall model or cutoff differs from the frozen study.")
    verify_source("review", digest["code"])
    return cfg


def refine(img, ms, q, prior):
    if ms.shape != (3, 1024, 1536):
        raise ValueError("Supply three machine predictions in native resolution.")
    cfg = check_wall_model()
    w = assignment(img, ms, joblib.load(ROOT / "profiles/roles.joblib"))
    proposal, info = infer(img, ms, q, w, prior, restore())
    out = reorder(ms, prior, proposal, info)
    return out, cfg["threshold"]
