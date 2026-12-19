"""Predict a label distribution from the scan and three masks at native resolution."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sem.common import BASE, DEVICE, ROOT, block, read, require_training_case, sha


def hot(y):
    return (y == torch.arange(5, device=y.device).view(1, 5, 1, 1)).float()


class U(nn.Module):
    def __init__(self, input_ch, w):
        super().__init__()
        self.a = block(input_ch, w)
        self.b = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.c = nn.Sequential(block(2 * w, 3 * w, 2), block(3 * w, 3 * w))
        self.d = nn.Sequential(
            block(3 * w, 4 * w, 2), block(4 * w, 4 * w), block(4 * w, 3 * w)
        )
        self.e = block(6 * w, 3 * w)
        self.f = block(5 * w, 2 * w)
        self.g = block(3 * w, w)

    def forward(self, x):
        def merge(a, b):
            return torch.cat([a, F.interpolate(b, scale_factor=2, mode="nearest")], 1)

        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        e = self.e(merge(c, self.d(c)))
        return self.g(merge(a, self.f(merge(b, e))))


def global_model():
    return nn.Sequential(U(1, 12), nn.Conv2d(12, 5, 1))


def fold_data(fold):
    r = json.loads((ROOT / "folds.json").read_text())[fold]
    audit = {z["case"]: z for z in read(BASE / "segtrust/split_audit.csv")}
    for i in r["train"] + r["hold"]:
        require_training_case(i, audit[i]["batch"])
    assert (
        len(set(r["train"] + r["hold"])) == 100
        and len(r["train"]) == len(r["hold"]) == 50
    )
    assert set(audit[i]["cluster"] for i in r["train"]).isdisjoint(
        audit[i]["cluster"] for i in r["hold"]
    )
    return r


def restore_global(fold):
    d = torch.load(
        ROOT / f"fold{fold}/global.pt", map_location="cpu", weights_only=True
    )
    assert d["train"] == fold_data(fold)["train"]
    net = global_model()
    net.load_state_dict(d["model"])
    return net.to(DEVICE).eval()


class ImageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = U(6, 12)
        self.out = nn.Conv2d(12, 10, 1)

    def forward(self, x, g):
        x = self.features(
            torch.cat(
                [
                    x,
                    F.interpolate(
                        g, scale_factor=8, mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
        )
        out = self.out(x)
        return x, out[:, :5], out[:, 5:].tanh()


def restore_image(fold):
    dest = ROOT / f"fold{fold}"
    state = torch.load(dest / "image.pt", map_location="cpu", weights_only=True)
    assert (
        state["source"] == sha(dest / "global.pt")
        and state["train"] == fold_data(fold)["train"]
    )
    net = ImageNet()
    net.load_state_dict(state["model"])
    return net.to(DEVICE).eval()


VARIANTS = ["real", "individual", "shared"]


def onehot(m):
    b, k, h, w = m.shape
    return hot(m.reshape(b * k, 1, h, w)).reshape(b, k, 5, h, w)


def zone_and_votes(m, h):
    # Mark both sides of every transition, then take a four-pixel square neighborhood.
    # Exact 4-neighbor edge, with replicated frame.
    a = F.pad(m, (1, 1, 1, 1), mode="replicate")
    e = (
        (
            (m != a[:, :, 1:-1, 2:])
            | (m != a[:, :, 1:-1, :-2])
            | (m != a[:, :, 2:, 1:-1])
            | (m != a[:, :, :-2, 1:-1])
        )
        .float()
        .amax(1, keepdim=True)
    )
    dis = ((m[:, :1] != m[:, 1:2]) | (m[:, :1] != m[:, 2:3])).float()
    return torch.maximum(dis, F.max_pool2d(e, 9, 1, 4)), dis, h.mean(1)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.each = nn.Sequential(block(5, 8), block(8, 8))
        self.core = U(12 + 5 + 5 + 1 + 16 + 5 + 1, 12)
        self.base = nn.Conv2d(12, 5, 1)
        self.distance = nn.Conv2d(12, 5, 1)
        self.crack = nn.Sequential(block(12 + 12 + 1, 8), nn.Conv2d(8, 2, 1))
        self.refiner = nn.Sequential(
            block(12 + 5 + 5 + 5 + 2 + 1, 16), block(16, 12), nn.Conv2d(12, 5, 1)
        )

    def forward(self, x, im, m):
        native, iz, idist = im
        b, _, height, width = m.shape
        h = onehot(m)
        z, dis, votes = zone_and_votes(m, h)
        a = self.each(h.reshape(b * 3, 5, height, width)).reshape(
            b, 3, 8, height, width
        )
        f = self.core(
            torch.cat(
                [native, iz.softmax(1), idist, x, a.mean(1), a.amax(1), votes, dis], 1
            )
        )
        # Soft vote prior. Every label retains nonzero mass even at unanimous pixels.
        coarse = self.base(f) + 1.55 * (votes + 0.035).log()
        d = self.distance(f).tanh()
        crack = self.crack(torch.cat([native, f, x], 1))
        update = self.refiner(torch.cat([f, d, coarse.softmax(1), votes, crack, x], 1))
        final = coarse + z * update
        return final, coarse, d, crack, z, h


def restore_joint(fold, stage):
    dest = ROOT / f"fold{fold}"
    d = torch.load(dest / f"{stage}.pt", map_location="cpu", weights_only=True)
    assert (
        d["image"] == sha(dest / "image.pt")
        and d["train"] == fold_data(fold)["train"]
        and d["stage"] == stage
    )
    model = Joint()
    model.load_state_dict(d["model"])
    return model.eval().to(DEVICE)


def models(fold):
    return (
        restore_global(fold),
        restore_image(fold),
        {s: restore_joint(fold, s) for s in VARIANTS},
    )


@torch.inference_mode()
def predict(nets, image, masks):
    assert len(masks) == 3 and image.shape == (1024, 1536)
    # Canonical pixel ordering avoids floating-point differences due to permutation.
    import hashlib

    ordered = sorted(masks, key=lambda m: hashlib.sha256(m.tobytes()).digest())
    img = (
        torch.from_numpy(np.rint(image * 255).astype("uint8"))
        .float()
        .to(DEVICE)[None, None]
    )
    context = F.avg_pool2d(img, 8).round() / 127.5 - 1
    img = img / 127.5 - 1
    m = torch.from_numpy(np.stack(ordered)[None]).to(DEVICE).float()
    over = [gl(context).softmax(1) for gl, _, _ in nets]
    result = {}
    for start in range(0, 1024, 256):
        lo = max(0, start - 64)
        hi = min(1024, start + 320)
        x = img[:, :, lo:hi]
        patch = m[:, :, lo:hi]
        fields = {}
        for k, (_, im, joint) in enumerate(nets):
            native = im(x, over[k][:, :, lo // 8 : hi // 8])
            z = {"image": native[1].softmax(1)}
            for name, net in joint.items():
                final, coarse, d, crack, _, _ = net(x, native, patch)
                z[name] = final.softmax(1)
                if name == "shared":
                    z["coarse"] = coarse.softmax(1)
                    z["shift"] = 0.5 * (1 + d)
                    z["crack"] = crack.sigmoid()
            for key, v in z.items():
                data = v[0, :, start - lo : start - lo + 256]
                fields[key] = fields.get(key, 0) + data
        for name, v in fields.items():
            val = (v * (255 / len(nets))).round().byte().cpu().numpy()
            if name not in result:
                result[name] = np.empty((val.shape[0], 1024, 1536), "uint8")
            result[name][:, start : start + 256] = val
    return result
