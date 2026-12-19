"""V3.6 CNN and set transformer. The training and inference commands share this implementation."""

import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sem.common import DEVICE, ROOT, block, read, save, seed, sha

D = ROOT / "panels"

SNAPS = (12, 24, 36)


class Compare(nn.Module):
    # No positional embeddings across candidates. One self-attention block over the mask set.
    def __init__(self, d=64, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(d * 2, d),
        )

    def forward(self, x):
        b, n, f = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, n, 3, self.heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        w = ((q @ k.transpose(-1, -2)) * (f / self.heads) ** -0.5).softmax(-1)
        x = x + self.out((w @ v).transpose(1, 2).reshape(b, n, f))
        return x + self.ff(x)


class Panel(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(block(13, 12), block(12, 12))
        self.medium = nn.Sequential(block(12, 20, 2), block(20, 20))
        self.context = nn.Sequential(block(20, 32, 2), block(32, 32), block(32, 32))
        self.decode = nn.Sequential(block(44, 16), nn.Conv2d(16, 5, 1))
        self.encoder = nn.Sequential(
            nn.Linear(3 * 64, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 48)
        )
        self.gate = nn.Sequential(nn.Linear(48, 16), nn.Tanh(), nn.Linear(16, 4))
        self.bag = nn.Sequential(
            nn.Linear(48 * 6, 64), nn.LayerNorm(64), nn.Dropout(0.1)
        )
        self.order = Compare()
        self.rank = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))
        self.loc = nn.Linear(48, 1)

    def encode(self, z):
        b, p, c, h, w = z.shape
        n = c - 3
        a = z.reshape(b * p, c, h, w)
        rgb = a[:, :3].float() / 127.5 - 1
        masks = (
            a[:, 3:, None]
            == torch.arange(5, device=a.device)[None, None, :, None, None]
        ).float()
        votes = masks.mean(1, keepdim=True)
        v = torch.cat(
            [
                rgb[:, None].expand(-1, n, -1, -1, -1),
                masks,
                votes.expand(-1, n, -1, -1, -1),
            ],
            2,
        )
        shallow = self.local(v.reshape(-1, 13, h, w))
        deep = self.context(self.medium(shallow))
        # All candidates make one joint local label prediction.
        average = lambda x: x.reshape(b * p, n, *x.shape[1:]).mean(1)
        local = average(shallow)
        context = F.interpolate(
            average(deep), size=(h, w), mode="bilinear", align_corners=False
        )
        seg = self.decode(torch.cat([local, context], 1))
        f = torch.cat([deep.mean((2, 3)), deep.amax((2, 3))], 1).reshape(b, p, n, 64)
        mean = f.mean(2, keepdim=True)
        diff = f - mean
        scale = (diff.square().mean(2, keepdim=True) + 0.0025).sqrt()
        return self.encoder(torch.cat([f, diff, diff / scale], -1)), seg

    def aggregate(self, x):
        b, p, n, f = x.shape
        h = x.permute(0, 2, 1, 3)
        w = self.gate(h).softmax(2).transpose(-1, -2)
        u = (w @ h).reshape(b, n, -1)
        mean = h.mean(2)
        sd = ((h - mean[:, :, None]).square().mean(2) + 1.0e-5).sqrt()
        data = self.bag(torch.cat([u, mean, sd], 2))
        out = self.rank(self.order(data)).squeeze(-1)
        return out, self.loc(x).squeeze(-1)

    def forward(self, z):
        x, seg = self.encode(z)
        return (*self.aggregate(x), seg)


def objective(n, model, z, labels, dice):
    score, patch, seg = model(z)
    gt = labels.long()
    target = dice.argmax(1)
    loss = F.cross_entropy(score, target)
    err = (z[:, :, 3:].long() != gt[:, :, None]).float()
    bad = err.mean((3, 4))
    # Each local target shares probability across candidates with similar numbers of wrong pixels.
    target_patch = (-18 * bad).softmax(2)
    auxiliary = -(patch.log_softmax(2) * target_patch).sum(2).mean()
    same = err.sum(2)
    wt = 0.15 + (same > 0).float() + 0.5 * (same == n).float() + 0.5 * (gt == 3).float()
    pixel = (
        -seg.log_softmax(1)
        .gather(1, gt.reshape(-1, 1, *gt.shape[-2:]))
        .reshape(gt.shape)
    )
    return loss + 0.4 * auxiliary + 0.65 * (wt * pixel).sum() / wt.sum()


def train(n, folder=D):
    seed(7209 + n)
    rng = np.random.default_rng(7209 + n)
    if any((folder / f"net{n}_{e}.pt").exists() for e in SNAPS):
        raise FileExistsError(n)
    f = folder / f"train_{n}.csv"
    records = read(f)
    train = {
        r["case"]
        for r in read(ROOT.parent / "split_audit.csv")
        if r["group"] == "train"
    }
    total = len(records)
    if folder == D:
        assert total == 100 and train == {r["case"] for r in records}
    else:
        manifest = json.loads((folder / "fold.json").read_text())
        assert sha(f) == manifest["train"] and {r["case"] for r in records} == set(
            manifest["fit"]
        )
        assert set(manifest["fit"]).isdisjoint(manifest["held"]) and train == set(
            manifest["fit"] + manifest["held"]
        )
    x = torch.empty((total, 384, 3 + n, 24, 24), dtype=torch.uint8)
    y = torch.empty((total, 384, 24, 24), dtype=torch.uint8)
    d = torch.empty((total, n))
    for j, r in enumerate(records):
        path = D / "cache" / (r["case"] + f"_{n}.npz")
        assert r["sha256"] == sha(path)
        with np.load(path) as u:
            x[j] = torch.from_numpy(u["x"])
            y[j] = torch.from_numpy(u["y"])
            d[j] = torch.from_numpy(u["dice"])
    assert ((d == 1).sum(1) == int(n == 4)).all()
    model = Panel().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.012)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, SNAPS[-1], eta_min=0.00005)
    print(n, DEVICE, sum(p.numel() for p in model.parameters()), flush=True)
    history = []
    for e in range(1, SNAPS[-1] + 1):
        start = time.monotonic()
        track = []
        model.train()
        # 64 patches per image. All 384 locations used once in each six-epoch cycle.
        if e % 6 == 1:
            sampling = torch.from_numpy(
                np.stack([rng.permutation(384) for _ in range(total)])
            )
        for i in torch.randperm(total).split(5):
            j = (e - 1) % 6
            loc = sampling[i, j * 64 : (j + 1) * 64]
            a = x[i[:, None], loc].to(DEVICE)
            ref = y[i[:, None], loc].to(DEVICE)
            if rng.random() < 0.5:
                a = a.flip(-1)
                ref = ref.flip(-1)
            opt.zero_grad(set_to_none=True)
            value = objective(n, model, a, ref, d[i].to(DEVICE))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            track.append(value.detach())
        lr.step()
        loss = torch.stack(track).mean().item()
        assert np.isfinite(loss)
        history.append(loss)
        if e == 1 or e % 3 == 0:
            print(n, e, round(loss, 4), round(time.monotonic() - start, 1), flush=True)
        if e in SNAPS:
            save(
                dict(
                    n=n,
                    training=sha(f),
                    epoch=e,
                    model=model.state_dict(),
                    history=history,
                ),
                folder / f"net{n}_{e}.pt",
            )


def restore(n, folder=D):
    result = []
    for e in SNAPS:
        ck = torch.load(
            folder / f"net{n}_{e}.pt", map_location="cpu", weights_only=True
        )
        assert (
            ck["n"] == n
            and ck["epoch"] == e
            and ck["training"] == sha(folder / f"train_{n}.csv")
        )
        model = Panel()
        model.load_state_dict(ck["model"])
        result.append(model.eval().to(DEVICE))
    return result


@torch.inference_mode()
def infer(x, nets):
    a = torch.from_numpy(x.copy()).to(DEVICE)
    results = []
    for model in nets:
        xparts = [model.encode(p[None])[0] for p in a.split(96)]
        score, local = model.aggregate(torch.cat(xparts, 1))
        results.append(torch.stack([score[0], local[0].mean(0)]))
    return torch.stack(results).mean(0).cpu().numpy()


def predict(x, nets):
    # Canonical order only affects the order of floating-point reductions inside the network.
    n = x.shape[1] - 3
    ix = sorted(range(n), key=lambda j: hashlib.sha256(x[:, 3 + j].tobytes()).digest())
    a = infer(x[:, [0, 1, 2, *[k + 3 for k in ix]]], nets)
    return a[:, np.argsort(ix)].astype("float64")


def standard(a):
    z = a - a.mean()
    return z / max(1.0e-6, z.std())


def combine(raw, previous):
    # Give the bag score precedence over the local head. Weight the preceding ranker equally.
    global_score, local = raw
    transformed = standard(global_score) + 0.25 * standard(local)
    average = standard(transformed) + standard(previous)
    return dict(
        prior=previous,
        attention=global_score,
        local=local,
        panel=transformed,
        blended=average,
    )
