"""Small U-Net used as (a) a learned denoiser and (b) a direct atom (heatmap) model."""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None


if torch is not None:

    class Block(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
            )

        def forward(self, x):
            return self.net(x)

    class UNet(nn.Module):
        def __init__(self, base=32, depth=3, dropout=0.0):
            super().__init__()
            ch = [base * 2**i for i in range(depth + 1)]
            self.down = nn.ModuleList([Block(1, ch[0])] + [Block(ch[i], ch[i + 1]) for i in range(depth)])
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
            self.dec = nn.ModuleList([Block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
            self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
            self.head = nn.Conv2d(ch[0], 1, 1)

        def forward(self, x):
            skips = []
            for i, blk in enumerate(self.down):
                x = blk(x if i == 0 else F.max_pool2d(x, 2))
                skips.append(x)
            x = self.drop(x)
            for up, dec, skip in zip(self.up, self.dec, reversed(skips[:-1])):
                x = dec(torch.cat([up(x), skip], 1))
            return self.head(x)


def normalise_pair(image):
    lo, hi = np.percentile(image, [1, 99])
    s = max(hi - lo, 0.05 * (float(np.max(image)) - lo), 1e-6)
    return ((np.asarray(image, np.float32) - lo) / s).astype(np.float32), lo, s


class Predictor:
    """Inference wrapper: pads to a multiple of 8, applies 8-fold dihedral TTA optionally."""

    def __init__(self, path, device=None, tta=False):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.cfg = ck["cfg"]
        self.model = UNet(self.cfg.get("base", 32), self.cfg.get("depth", 3), self.cfg.get("dropout", 0.0))
        self.model.load_state_dict(ck["state"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.task = self.cfg["task"]
        self.tta = tta

    @torch.no_grad()
    def __call__(self, image, mc_dropout=0):
        x, lo, s = normalise_pair(image)
        h, w = x.shape
        ph, pw = (-h) % 8, (-w) % 8
        xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
        t = torch.from_numpy(xp)[None, None].to(self.device)
        if self.tta:
            outs = []
            for k in range(4):
                for flip in (False, True):
                    tt = torch.rot90(t, k, (2, 3))
                    tt = torch.flip(tt, (3,)) if flip else tt
                    o = self.model(tt)
                    o = torch.flip(o, (3,)) if flip else o
                    outs.append(torch.rot90(o, -k, (2, 3)))
            out = torch.stack(outs).mean(0)
        else:
            out = self.model(t)
        out = out[0, 0, :h, :w].float().cpu().numpy()
        if self.task == "denoise":
            return out * s + lo
        return out


class Ensemble:
    """Mean and std of several heatmap U-Nets (seeds); std = epistemic disagreement."""

    def __init__(self, paths, device=None):
        self.members = [Predictor(p, device=device) for p in paths]

    def __call__(self, image):
        outs = np.stack([m(image) for m in self.members])
        return outs.mean(0), outs.std(0)
