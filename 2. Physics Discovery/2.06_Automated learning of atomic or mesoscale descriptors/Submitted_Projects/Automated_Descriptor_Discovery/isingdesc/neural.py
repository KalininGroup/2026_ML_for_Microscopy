"""Neural baseline: a learned *soft codebook* trained end-to-end from simulations.

Architecture (fully convolutional, no symmetry or neighbourhood built in):

    image (384x384) --high-pass + standardise-->
    conv5x5(16) BN ReLU pool2 -> conv3x3(32) BN ReLU pool2 -> conv3x3(32) BN ReLU pool2
    -> conv3x3(32) BN ReLU -> conv1x1(K) BN                    : one K-vector per atom site (48x48)
    softmax over K                                       : soft assignment of each site to K "pattern types"
    mean over sites                                      : histogram h (K numbers) = the descriptor
    MLP(log h) -> parameters                             : regression head (training signal only)

The output grid has stride 8 = one cell per atom, and the receptive field is 40 px (5 sites), so the
network *can* use next-nearest neighbours but is not told to.  Training data are simulated
images at random parameters (seeds disjoint from all test targets).  The loss is
MSE(parameters) + lambda * mean per-site entropy; the entropy term makes the soft assignments
sharp, so h behaves like a codebook histogram.

The histogram h can be used exactly like any other codebook (statistical-distance fit to a
library), or the head can predict the parameters directly ("amortised" inference).
"""
import os
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage as ndi

from .inference import make_sample_set, process_pool


def preprocess(img):
    x = np.asarray(img, np.float32)
    x = x - ndi.gaussian_filter(x, 16)
    return (x - x.mean()) / (x.std() + 1e-6)


class SoftCodebookNet(nn.Module):
    def __init__(self, K=12, n_out=1, width=16):
        super().__init__()
        w = width
        self.enc = nn.Sequential(
            nn.Conv2d(1, w, 5, padding=2), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(),
            nn.Conv2d(2 * w, K, 1), nn.BatchNorm2d(K))           # unit-variance logits: no uniform start
        self.head = nn.Sequential(nn.Linear(K, 32), nn.ReLU(), nn.Linear(32, n_out))
        self.K = K

    def assignments(self, x):                    # (B,1,H,W) -> (B,K,H/8,W/8) probabilities
        return torch.softmax(self.enc(x), dim=1)

    def forward(self, x):
        a = self.assignments(x)
        h = a.mean((2, 3))
        return self.head(torch.log(h + 1e-4)), h, a


def _train_job(args):
    params, seed, noise_range, per_run, mc, amps = args
    rng = np.random.default_rng(seed)
    noise = float(rng.uniform(*noise_range))
    kw = dict(mc=mc) if mc else {}
    ss = make_sample_set(params, seed, noise=noise, keep_images=True, detect=False, amps=amps, **kw)
    pick = np.linspace(0, len(ss) - 1, per_run).round().astype(int)
    return [(preprocess(ss[i]['image'].astype(np.float32)), params) for i in pick]


def make_training_set(box, n_runs=200, per_run=3, noise_range=(0.12, 0.12), seed=0, mc=None, amps=None):
    """box: dict name -> (lo, hi). Parameters drawn uniformly. Seeds offset by 3e6 (disjoint)."""
    rng = np.random.default_rng(seed)
    jobs = []
    for r in range(n_runs):
        p = dict(w0=0.0, w1=0.0, dwx=0.0)
        p.update({k: float(rng.uniform(lo, hi)) for k, (lo, hi) in box.items()})
        jobs.append((p, 3_000_000 + seed * 10_000 + r, noise_range, per_run, mc, amps))
    with process_pool() as ex:
        res = sum(ex.map(_train_job, jobs), [])
    X = np.stack([r[0] for r in res])[:, None]
    Y = np.array([[r[1][k] for k in box] for r in res], np.float32)
    return X, Y


class NeuralCodebook:
    """Train once on simulations of a parameter family, then use as a descriptor."""

    def __init__(self, box, K=12, epochs=15, n_runs=160, per_run=3, noise_range=(0.12, 0.12),
                 ent_weight=0.05, lr=2e-3, batch=8, seed=0, mc=None, amps=None):
        self.mc, self.amps = mc, amps
        self.box, self.names = dict(box), list(box)
        self.K, self.epochs, self.n_runs, self.per_run = K, epochs, n_runs, per_run
        self.noise_range, self.ent_weight, self.lr, self.batch, self.seed = noise_range, ent_weight, lr, batch, seed
        self.n_bins, self.name = K, f'neural soft codebook ({K})'

    def fit(self, verbose=True):
        torch.manual_seed(self.seed)
        X, Y = make_training_set(self.box, self.n_runs, self.per_run, self.noise_range, self.seed,
                                 self.mc, self.amps)
        self.mu_, self.sd_ = Y.mean(0), Y.std(0) + 1e-6
        Yn = (Y - self.mu_) / self.sd_
        n_val = max(len(X) // 10, 1)
        Xt, Yt = torch.tensor(X[n_val:]), torch.tensor(Yn[n_val:])
        Xv, Yv = torch.tensor(X[:n_val]), torch.tensor(Yn[:n_val])
        self.net = SoftCodebookNet(self.K, len(self.names))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        self.history_ = []
        for ep in range(self.epochs):
            self.net.train()
            order = torch.randperm(len(Xt))
            tot = 0.0
            for i in range(0, len(Xt), self.batch):
                idx = order[i:i + self.batch]
                xb = Xt[idx]
                if torch.rand(1).item() < 0.5:          # only translations by whole sites are
                    xb = torch.roll(xb, shifts=8 * int(torch.randint(1, 47, (1,))), dims=3)  # used as augmentation
                pred, h, a = self.net(xb)
                ent = -(a * torch.log(a + 1e-8)).sum(1).mean()
                loss = ((pred - Yt[idx]) ** 2).mean() + self.ent_weight * ent
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(idx)
            sched.step()
            self.net.eval()
            with torch.no_grad():
                pv, _, av = self.net(Xv)
                vrmse = (((pv - Yv) ** 2).mean(0).sqrt().numpy() * self.sd_).tolist()
                vent = float(-(av * torch.log(av + 1e-8)).sum(1).mean())
            self.history_.append(dict(epoch=ep, train_loss=tot / len(Xt), val_rmse=vrmse, val_entropy=vent))
            if verbose:
                print(f'   epoch {ep:2d}  train loss {tot / len(Xt):.4f}  val RMSE {np.round(vrmse, 3)}  '
                      f'site entropy {vent:.2f} nats')
        self.net.eval()
        return self

    @torch.no_grad()
    def _run(self, image):
        x = torch.tensor(preprocess(image))[None, None]
        return self.net(x)

    def histogram(self, image):
        h = self._run(image)[1][0].numpy().astype(float)
        return h / h.sum()

    def predict(self, image):
        return self._run(image)[0][0].numpy() * self.sd_ + self.mu_

    def site_assignments(self, image):
        return self._run(image)[2][0].numpy()              # (K, 48, 48)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(state=self.net.state_dict(), mu=self.mu_, sd=self.sd_, box=self.box, K=self.K,
                        history=self.history_), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        obj = cls(d['box'], K=d['K'])
        obj.net = SoftCodebookNet(d['K'], len(d['box'])); obj.net.load_state_dict(d['state']); obj.net.eval()
        obj.mu_, obj.sd_, obj.history_ = d['mu'], d['sd'], d['history']
        return obj


def get_or_train(path, box, **kw):
    if os.path.exists(path):
        return NeuralCodebook.load(path)
    nc = NeuralCodebook(box, **kw).fit()
    nc.save(path)
    return nc
