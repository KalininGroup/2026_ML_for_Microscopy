"""Estimate boundary positions and apply the calibrated correction."""

import json

import cv2
import joblib
import numpy as np
import torch
from torch import nn

from sem.boundaries import assignment
from sem.common import DEVICE, ROOT, sha
from sem.cracks import check_crack_model as check_joint
from sem.features import normalize
from sem.profiles import DEST as PROFILES

DEST = ROOT / "crossings"

W = 24

K = 12

INNER = slice((W - K) // 2, (W + K) // 2)


def lines(ms):
    # A majority label is undefined at a three-way split. Exclude those anchors.
    a, b, c = ms
    mode = np.where((a == b) | (a == c), a, np.where(b == c, b, 5))
    raw = []
    for axis in [0, 1]:
        v = mode.T if axis else mode
        oy, ox = np.nonzero(v[:, :-1] != v[:, 1:])
        ox += 1
        left, right = v[oy, ox - 1], v[oy, ox]
        take = (left < 5) & (right < 5) & (ox >= K // 2) & (ox <= v.shape[1] - K // 2)
        oy, ox, left, right = [z[take] for z in (oy, ox, left, right)]
        p = ox[:, None] + np.arange(-W // 2, W // 2)
        loc = oy[:, None] * v.shape[1] + np.clip(p, 0, v.shape[1] - 1)
        if axis:
            loc = (loc % v.shape[1]) * mode.shape[1] + (loc // v.shape[1])
        labels = ms.reshape(3, -1)[:, loc[:, INNER]]
        high = labels == right[:, None]
        valid = np.all((labels == left[:, None]) | high, axis=(0, 2))
        valid &= np.all((~high[:, :, 0]) & high[:, :, -1], axis=0)
        valid &= ~np.any(high[:, :, :-1] & ~high[:, :, 1:], axis=(0, 2))
        raw.append(
            (
                loc[valid].astype("int32"),
                left[valid],
                right[valid],
                np.full(valid.sum(), axis, "uint8"),
            )
        )
    return tuple(np.concatenate(z) for z in zip(*raw))


def features(image, ms, q, w):
    idx, left, right, axis = lines(ms)
    assert len(ms) == 3 and w.shape == (3, 3)
    y, x = np.unravel_index(idx, ms.shape[1:])
    g = normalize(image)

    def clip(v):
        return np.rint(v).clip(0, 255).astype("uint8")

    def pack_signed(v):
        return clip(127.5 * (1 + v))

    gray = g[y, x]
    stacks = [clip(gray * 255)]
    for sigma in (0.85, 2.5, 7.0):
        b = cv2.GaussianBlur(g, (0, 0), sigma)
        dev = np.sqrt(
            np.maximum(0, cv2.GaussianBlur(g * g, (0, 0), sigma) - b * b) + 0.0004
        )
        stacks.extend(
            [
                clip(b[y, x] * 255),
                clip(127.5 + 46 * (gray - b[y, x]) / dev[y, x]),
                clip(dev[y, x] * 950),
            ]
        )
    stacks.append(
        clip(
            127.5
            + 46
            * (gray - gray.mean(1, keepdims=True))
            / (gray.std(1, keepdims=True) + 0.012)
        )
    )
    # Track neighboring scan lines without shifting the native pixel grid.
    for h in (-3, -1, 1, 3):
        gy = np.clip(y + h * (axis[:, None] == 0), 0, g.shape[0] - 1)
        gx = np.clip(x + h * (axis[:, None] == 1), 0, g.shape[1] - 1)
        stacks.append(clip(127.5 + 512 * (g[gy, gx] - gray)))
    # Ordinal location of the boundary by estimated source. Also retain the unordered votes.
    m = ms[:, y, x]
    sign = (m == right[:, None]).astype("float32") - (m == left[:, None])
    stacks.append(pack_signed(sign.mean(0)))

    def weighted(values):
        return np.einsum("as,atw->stw", w, values, dtype="float64").astype("float32")

    stacks.extend(pack_signed(weighted(sign)))
    for width in (5, 17):
        v = np.zeros(sign.shape, "float32")
        for k in range(5):
            direction = (right == k).astype("float32") - (left == k)
            take = direction != 0
            if not take.any():
                continue
            for j, a in enumerate(ms):
                field = cv2.blur((a == k).astype("float32"), (width, width))
                v[j, take] += direction[take, None] * field[y[take], x[take]]
        stacks.extend(pack_signed(weighted(v)))
    for name in ("image", "individual", "shared", "real"):
        field = q[name]
        stacks.extend([field[left[:, None], y, x], field[right[:, None], y, x]])
    for k in range(5):
        flag = (right == k).astype("float32") - (left == k)
        stacks.append(pack_signed(np.broadcast_to(flag[:, None], y.shape)))
    stacks.append(np.broadcast_to(axis[:, None] * 255, y.shape))
    return np.stack(stacks, 1), idx[:, INNER], left, right, axis


SNAPS = (4, 8, 12)


def conv(a, b, w=3):
    return nn.Sequential(
        nn.Conv2d(a, b, (1, w), padding=(0, w // 2), bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Crossing(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(conv(40, 32), conv(32, 32))
        self.short = nn.Sequential(conv(32, 32), conv(32, 32))
        self.long = nn.Sequential(conv(32, 32, 5), conv(32, 32, 5))
        self.position = nn.Sequential(conv(32, 16), nn.Conv2d(16, 1, (1, 2)))
        self.global_context = nn.Sequential(
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, K + 2)
        )
        self.register_buffer("coord", torch.linspace(-1.0, 1.0, 24).view(1, 1, 24))

    def forward(self, b):
        z = b.float() / 127.5 - 1.0
        z = torch.cat([z, self.coord.expand(len(z), -1, -1)], 1).unsqueeze(2)
        a = self.mix(z)
        a = a + self.short(a)
        a = a + self.long(a)
        # Thirteen possible cuts of a twelve-pixel interval, and one invalid-topology outcome.
        global_logits = self.global_context(
            torch.cat([a.mean((2, 3)), a.amax((2, 3))], 1)
        )
        local = self.position(a)[:, 0, 0, 5:18]
        return torch.cat(
            [global_logits[:, : K + 1] + local, global_logits[:, K + 1 :]], 1
        )


def restore():
    result = []
    for ep in SNAPS:
        d = torch.load(DEST / f"epoch{ep}.pt", map_location="cpu", weights_only=True)
        assert d["epoch"] == ep and d["training"] == sha(DEST / "train.json")
        net = Crossing()
        net.load_state_dict(d["model"])
        result.append(net.eval().to(DEVICE))
    return result


@torch.inference_mode()
def distribution(x, models):
    if not len(x):
        return np.empty((0, K + 2), np.float32)
    result = []
    for batch in torch.from_numpy(x).split(2048):
        batch = batch.to(DEVICE)
        p = torch.stack([net(batch).softmax(1) for net in models]).mean(0)
        result.append(p.cpu().numpy())
    return np.vstack(result)


BASE = ROOT / "fissures"


def crossing_hashes():
    spec = json.loads((DEST / "train.json").read_text())
    assert spec["roles"] == sha(ROOT / "profiles/roles_fit.json")
    assert spec["folds"] == sha(ROOT / "folds.json")
    return {
        str(f.relative_to(ROOT)): sha(f)
        for f in [
            BASE / "joint_lock.json",
            ROOT / "profiles/roles_fit.json",
            DEST / "train.json",
            *[DEST / f"epoch{j}.pt" for j in SNAPS],
        ]
    }


def scan(img, ms, q, weights, models):
    array, idx, left, right, axis = features(img, ms, q, weights)
    pmf = distribution(array, models)
    assert pmf.shape == (len(idx), K + 2) and np.isfinite(pmf).all()
    np.testing.assert_allclose(pmf.sum(1), 1.0, atol=1.0e-5)
    return dict(idx=idx, left=left, right=right, axis=axis, pmf=pmf)


def sparse(data):
    # Position j puts the right label on pixels j through 11. Each valid line contributes one vote per pixel.
    idx, left, right, prob = [data[k] for k in ("idx", "left", "right", "pmf")]
    assert np.all(left != right)
    loc, back, count = np.unique(idx.ravel(), return_inverse=True, return_counts=True)
    back = back.ravel()
    cum = np.cumsum(prob[:, :K], axis=1)
    evidence = np.zeros((5, len(loc)), np.float32)
    for label, signal in [(left, 1 - prob[:, K + 1 :] - cum), (right, cum)]:
        np.add.at(evidence, (np.repeat(label, K), back), signal.ravel())
    evidence = np.maximum(evidence, 0) / count.astype("float32")
    assert (evidence.sum(0) < 1.0001).all()
    return loc, evidence


def combine(p, loc, evidence, mix):
    z = p.copy()
    if len(loc) and mix:
        old = p.reshape(5, -1)[:, loc].astype("float32")
        old /= np.maximum(old.sum(0), 1.0)
        raw = evidence * mix + (1 - mix * evidence.sum(0)) * old
        z.reshape(5, -1)[:, loc] = np.rint(255 * raw).clip(0, 255).astype("uint8")
    return z


TRACKS = ROOT / "tracks"

TRACK_SNAPSHOTS = (3, 6, 9)


def hashes():
    return {
        **crossing_hashes(),
        **{
            str(path.relative_to(ROOT)): sha(path)
            for path in [
                TRACKS / "train.json",
                *[TRACKS / f"epoch{t}.pt" for t in TRACK_SNAPSHOTS],
            ]
        },
    }


def check_edge_model():
    check_joint()
    d = json.loads((TRACKS / "lock.json").read_text())
    if not (
        d["advance"]
        and d["target"] == 0.95
        and d["models"] == hashes()
        and d["selected"] == "cut50"
        and d["mix"] == 0.5
        and d["validation"][d["selected"]]["threshold"] == d["threshold"]
    ):
        raise ValueError("Unexpected contour models or calibration")
    return d


def refine(img, ms, q, p):
    if len(ms) != 3:
        raise ValueError("Three machine masks are required")
    d = check_edge_model()
    weights = assignment(img, ms, joblib.load(PROFILES / "roles.joblib"))
    raw = scan(img, ms, q, weights, restore())
    loc, ev = sparse(raw)
    return combine(p, loc, ev, d["mix"]), d["threshold"]
