"""Crack detection and fusion with machine-mask disagreement."""

import hashlib
import json

import cv2
import joblib
import numpy as np
import torch
from torch import nn

from sem.boundaries import assignment, transform
from sem.common import DEVICE, ROOT, TYPES, block, sha
from sem.features import normalize
from sem.localizer import U, onehot
from sem.profiles import DEST as PRIOR
from sem.quality import describe, run_model


def inputs(gray, ms):
    # Both local contrast channels are computed on the raw full frame.
    def byte(z):
        return np.clip(np.rint(z), 0, 255).astype("uint8")

    channels = [byte(gray * 255)]
    for s in (1.2, 6.0):
        g = cv2.GaussianBlur(gray, (0, 0), s)
        var = np.maximum(cv2.GaussianBlur(gray**2, (0, 0), s) - g * g, 0.0)
        channels.append(byte(127.5 + 44 * (gray - g) / np.sqrt(var + 0.0008)))
    return np.stack([*channels, *ms])


DEST = ROOT / "fissures"

SNAPS = (6, 10, 14)


class Fissure(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = U(3, 12)
        self.detect = nn.Conv2d(12, 1, 1)
        self.verify = U(3 + 12 + 5 + 2, 12)
        self.head = nn.Sequential(block(12 + 12 + 3 + 5, 12), nn.Conv2d(12, 2, 1))

    def forward(self, x, ms):
        visual = self.visual(x)
        independent = self.detect(visual)
        v = onehot(ms).mean(1)
        votes = v[:, 3:4]
        disagree = 1 - v.amax(1, keepdim=True)
        z = self.verify(torch.cat([x, visual, v, independent.sigmoid(), disagree], 1))
        raw = self.head(torch.cat([z, visual, x, v], 1))
        # Preserve a nonzero prior for unproposed cracks.
        prior = ((votes + 0.035) / (1.035 - votes)).log()
        logit = raw[:, :1] + 0.85 * prior
        return independent, logit, raw[:, 1:], votes


def restore(name, snaps=SNAPS):
    models = []
    for ep in snaps:
        state = torch.load(
            DEST / f"{name}_{ep}.pt", map_location="cpu", weights_only=True
        )
        assert state["source"] == name and len(state["history"]) == ep
        net = Fissure()
        net.load_state_dict(state["model"])
        models.append(net.eval().to(DEVICE))
    return models


@torch.inference_mode()
def infer(ensemble, array):
    out = np.empty((2, 1024, 1536), np.uint8)
    assert array.shape == (6, 1024, 1536)
    for start in range(0, 1024, 256):
        l = max(0, start - 64)
        h = min(1024, start + 320)
        b = torch.from_numpy(array[None, :, l:h]).to(DEVICE).float()
        vals = []
        for model in ensemble:
            a, c, _, _ = model(b[:, :3] / 127.5 - 1, b[:, 3:])
            vals.append(torch.cat([a, c], 1).sigmoid())
        z = torch.stack(vals).mean(0)[0, :, start - l : start - l + 256]
        out[:, start : start + 256] = (z * 255).round().byte().cpu().numpy()
    return out


def sorted_ms(m):
    return np.stack(sorted(m, key=lambda a: hashlib.sha256(a.tobytes()).digest()))


def prediction(nets, gray, ms):
    x = inputs(gray, sorted_ms(ms))
    return infer(nets, x)


def correct(prior, mask, prob, mix, odds):
    if not mix or not len(prob):
        return prior
    den = np.maximum(prior.sum(0, dtype="float32"), 1.0)
    p = prior.astype("float32") / den
    new = prob * odds / (1 - prob + prob * odds)
    crack = (1 - mix) * p[3] + mix * new
    p[3] = 0
    missing = p.sum(0) == 0
    if missing.any():
        # At saturated crack posteriors, prefer a non-crack suggestion, then the lamella.
        votes = np.stack([(mask[:, missing] == k).sum(0) for k in range(5)]).astype(
            "float32"
        )
        votes[3] = 0
        votes[2] += 0.01
        p[:, missing] = votes
    p *= (1 - crack) / np.maximum(p.sum(0), 1.0e-8)
    p[3] = crack
    return np.rint(255 * p).clip(0, 255).astype("uint8")


def combine(ms, prior, contrast, crack):
    different = (ms[0] != ms[1]) | (ms[1] != ms[2])
    contains = (ms == 3).any(0)
    region = different & ~contains
    result = prior.copy()
    result[:, region] = np.rint(
        (prior[:, region].astype("float32") + contrast[:, region]) * 0.5
    ).astype("uint8")
    use = different & contains
    result[:, use] = correct(
        prior[:, use], ms[:, use], crack[1, use].astype("float32") / 255, 0.5, 1.0
    )
    assert np.array_equal(result[:, ~different], prior[:, ~different])
    return result


def check_crack_model():
    lock = json.loads((DEST / "joint_lock.json").read_text())
    contrast = json.loads((DEST / "contrast_fit.json").read_text())
    skew = json.loads((DEST / "skew_lock.json").read_text())
    if not (
        lock["advance"]
        and skew["advance"]
        and lock["target"] == 0.95
        and lock["threshold"] == lock["validation"]["threshold"] == 89
        and lock["required"] == ["augmented"]
        and lock["models"]
        == {f"augmented_{e}.pt": sha(DEST / f"augmented_{e}.pt") for e in SNAPS}
        and lock["model"] == contrast["weights"] == sha(DEST / "contrast.joblib")
        and contrast["prior"] == sha(PRIOR / "weighted.joblib")
        and contrast["source"] == sha(PRIOR / "roles_fit.json")
        and skew["weights"] == sha(DEST / "skew.joblib")
    ):
        raise ValueError("Model or cutoff mismatch in the V3.3 verifier")
    return lock["threshold"]


def combine_models(image, ms, q, p, values):
    t = check_crack_model()
    weights = assignment(image, ms, joblib.load(PRIOR / "roles.joblib"))
    contrast = transform(
        image, ms, q, weights, p, joblib.load(DEST / "contrast.joblib")
    )
    crack = prediction(restore("augmented"), normalize(image), ms)
    result = combine(ms, p, contrast, crack)
    types = run_model(
        joblib.load(DEST / "skew.joblib"), describe(image, ms, q), weights
    )
    revised = [
        (d, [{**r, "type": TYPES[int(k)]} for r, k in zip(rates, row)])
        for (d, rates), row in zip(values, types)
    ]
    return result, t, revised
