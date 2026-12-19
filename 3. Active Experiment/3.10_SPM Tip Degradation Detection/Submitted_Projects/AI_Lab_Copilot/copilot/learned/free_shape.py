"""Track T, t13: a network that draws the tip as a free height map, and its live form for the demo.

    from copilot.learned.free_shape import LiveFreeShape
    live = LiveFreeShape(); live.reset(header); tip_map = live.step(record)        # TipMap or None, calls as LiveTipMap
    conda run -n microhack python -m copilot.learned.free_shape [checkpoint]       # self-check

Nothing in the output is round by construction: the map is drawn pixel by pixel, 0 at its highest point. Two readers feed it:
- the transformer of `tipnet` on the whole window (which lines belong to the newest tip, pixel size, noise);
- crops around the CROPS highest objects, at full pixel resolution. The image of an object much sharper than the tip is the tip itself,
  wider objects show it widened, so the crops are merged pixel by pixel with learned weights (no pooling over positions).
Training and evaluation: scratches/t13_free_shape.py, tips and images: scratches/t13_sim.py.
PyTorch's fast path for transformer layers is switched off in this module's forward: GPU and CPU give the same map.
"""
from __future__ import annotations

import os
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from copilot.contracts import TipMap
from copilot.learned.data import CONTEXT, WIDTH, prepare
from copilot.learned.tipnet import KERNEL_HALF, TipNet, TipNetDense

MODEL = Path(os.environ.get("T13_MODEL", Path(__file__).with_name("models") / "t13_free_shape.pt"))       # env T13_MODEL: other weights (gate)
HY, HX = KERNEL_HALF
CROPS = 12
CY, CX = 44, 76                                                      # half size of a crop: 88 x 152 px, divisible by 8


def _block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.GroupNorm(8, cout), nn.GELU())


def highest_objects(z, n=CROPS):
    """(row, column) of the n highest local maxima (9 x 9 px) of z (B, H, W), smoothed over 3 x 3 px."""
    s = F.avg_pool2d(z[:, None], 3, 1, 1, count_include_pad=False)
    top = torch.where(s == F.max_pool2d(s, 9, 1, 4), s, torch.full_like(s, -1e6)).flatten(1)
    i = top.topk(n, 1).indices
    return i // z.shape[2], i % z.shape[2]


def crops(x, n=CROPS):
    """x (B, 2, H, W) nm -> (B, n, 4, 2 CY, 2 CX): trace and retrace against the object's top (10 nm = 1), inside the window or not, line age."""
    B, _, H, W = x.shape
    z = x.mean(1)
    r, q = highest_objects(z, n)
    age = torch.arange(H - 1, -1, -1, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W) / H
    full = torch.cat([x, torch.ones_like(x[:, :1]), age], 1)
    full = F.pad(full, (CX, CX, CY, CY))
    rows = r[..., None] + torch.arange(2 * CY, device=x.device)      # the object sits at row CY, column CX of its crop
    cols = q[..., None] + torch.arange(2 * CX, device=x.device)
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = full.permute(0, 2, 3, 1)[b, rows[..., None], cols[:, :, None, :]].permute(0, 1, 4, 2, 3)
    peak = c[:, :, :2, CY - 1:CY + 2, CX - 1:CX + 2].mean((2, 3, 4), keepdim=True)
    heights = ((c[:, :, :2] - peak) / 10).clamp(-3, 1) * c[:, :, 2:3]
    return torch.cat([heights, c[:, :, 2:]], 2)


class FreeShapeNet(nn.Module):
    """with_crops=False: the plain map network (transformer, one vector, decoder)."""

    def __init__(self, with_crops: bool = True):
        super().__init__()
        self.with_crops = with_crops
        self.base = TipNetDense()
        if not with_crops:
            return
        self.base.dense = None
        w = (16, 48, 96, 128)
        self.e0 = _block(4, w[0])
        self.e1 = nn.Sequential(_block(w[0], w[1], 2), _block(w[1], w[1]))
        self.e2 = nn.Sequential(_block(w[1], w[2], 2), _block(w[2], w[2]))
        self.e3 = nn.Sequential(_block(w[2], w[3], 2), _block(w[3], w[3]))
        self.ask = nn.Linear(384, w[3])                              # what the whole window says, added to every crop
        self.vote = nn.ModuleList(nn.Conv2d(k, 1, 1) for k in w)     # weight of each crop, per pixel
        self.rank = nn.Linear(w[3], 1)                               # weight of each crop, as a whole
        self.merge = nn.ModuleList(nn.Conv2d(2 * k, k, 1) for k in w)
        self.mix = nn.Sequential(_block(w[3] + 64, w[3]), _block(w[3], w[3]))
        self.d2 = _block(w[3] + w[2], w[2])
        self.d1 = _block(w[2] + w[1], w[1])
        self.d0 = nn.Sequential(_block(w[1] + w[0], 32), nn.Conv2d(32, 1, 3, padding=1))

    def _merged(self, k, f, B, rank):
        """(B n, c, h, w) -> (B, c, h, w): weighted mean and maximum over the crops, pixel by pixel."""
        f = f.view(B, -1, *f.shape[1:])
        w = torch.softmax((self.vote[k](f.flatten(0, 1)).view(B, f.shape[1], 1, *f.shape[3:]) + rank).float(), 1).to(f.dtype)
        return self.merge[k](torch.cat([(w * f).sum(1), f.amax(1)], 1))

    def forward(self, x, pixel_nm):
        fast = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            o = TipNet.forward(self.base, x, pixel_nm)
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)
        h = o["_trunk"]
        g = self.base.dense_in(h).view(-1, 64, 11, 19)
        if self.with_crops:
            B = len(x)
            p = crops(x)
            f0 = self.e0(p.flatten(0, 1))
            f1 = self.e1(f0)
            f2 = self.e2(f1)
            f3 = self.e3(f2)
            f3 = f3 + self.ask(h).repeat_interleave(p.shape[1], 0)[..., None, None]
            rank = self.rank(F.gelu(f3.mean((2, 3)))).view(B, -1, 1, 1, 1)
            m = [self._merged(k, f, B, rank) for k, f in enumerate((f0, f1, f2, f3))]
            up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)      # noqa: E731
            t = self.mix(torch.cat([m[3], g.to(m[3].dtype)], 1))
            t = self.d2(torch.cat([up(t), m[2]], 1))
            t = self.d1(torch.cat([up(t), m[1]], 1))
            t = self.d0(torch.cat([up(t), m[0]], 1)).float()[:, 0]
            t = t[:, CY - HY:CY + HY + 1, CX - HX:CX + HX + 1]
        else:
            t = self.base.dense(g).float()[:, 0][:, 4:4 + 2 * HY + 1, 3:3 + 2 * HX + 1]
        d = F.softplus(t) * 10.0
        return {"kernel": d.flatten(1).amin(1).view(-1, 1, 1) - d, "log_err": o["log_err"]}


def recentred(k):
    """A map moved so that its highest pixel is the centre (contract); what comes in from outside is far below."""
    k = np.asarray(k, np.float32)
    y, x = np.unravel_index(int(k.argmax()), k.shape)
    out = np.full_like(k, min(float(k.min()), -100.0))
    dy, dx = y - k.shape[0] // 2, x - k.shape[1] // 2
    a0, a1, b0, b1 = max(dy, 0), min(k.shape[0] + dy, k.shape[0]), max(dx, 0), min(k.shape[1] + dx, k.shape[1])
    out[a0 - dy:a1 - dy, b0 - dx:b1 - dx] = k[a0:a1, b0:b1]
    return out - out[k.shape[0] // 2, k.shape[1] // 2]


def load(checkpoint=None, device="cpu") -> FreeShapeNet:
    ck = torch.load(Path(checkpoint or MODEL), map_location="cpu", weights_only=True)
    net = FreeShapeNet(ck["with_crops"])
    net.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return net.to(device).eval()


@lru_cache(maxsize=2)
def _loaded(checkpoint, device):
    return load(checkpoint, device)


@torch.no_grad()
def draw(net, x, px, mirror=True):
    """Maps (n, 2 HY + 1, 2 HX + 1) and log errors for prepared windows. mirror: mean with the answer to the mirrored window."""
    dev = next(net.parameters()).device
    x = torch.as_tensor(np.ascontiguousarray(x, np.float32)).to(dev)
    p = torch.full((len(x),), float(px), device=dev)
    o = net(x, p)
    k, e = o["kernel"], o["log_err"]
    if mirror:                                                       # trace and retrace change places when the columns are reversed
        o = net(x.flip(3).flip(1), p)
        k, e = 0.5 * (k + o["kernel"].flip(2)), 0.5 * (e + o["log_err"])
        k = k - k.flatten(1).amax(1).view(-1, 1, 1)
    return k.float().cpu().numpy(), e.float().cpu().numpy()


class LiveFreeShape:
    """One map every `every` lines from the recorded heights alone, the first after CONTEXT lines; calls as `tip_map.LiveTipMap`.
    Scans narrower than WIDTH columns give no maps. `alarm` is accepted and changes nothing: the network finds the change itself.
    device: "cpu" or "cuda". Best from about 40 lines after a change on."""

    def __init__(self, checkpoint=None, every: int = 16, device: str = "cpu", mirror: bool = True):
        self.every, self.device, self.mirror = int(every), device, bool(mirror)
        self.net = _loaded(str(checkpoint or MODEL), device)
        self.reset()

    def reset(self, header=None) -> None:
        self._trace, self._retrace = deque(maxlen=CONTEXT), deque(maxlen=CONTEXT)

    def alarm(self, line: int) -> None:
        pass

    def step(self, record) -> TipMap | None:
        self._trace.append(np.array(record.height_trace, np.float64))
        self._retrace.append(np.array(record.height_retrace, np.float64))
        line, n = int(record.line), self._trace[-1].size
        if len(self._trace) < CONTEXT or n < WIDTH or (line - CONTEXT + 1) % self.every:
            return None
        px = float(record.pixel_size_nm)
        t, r = np.stack(self._trace), np.stack(self._retrace)
        x = np.stack([prepare(t, r, CONTEXT - 1, q) for q in sorted({*range(0, n - WIDTH + 1, WIDTH // 2), n - WIDTH})])
        k, e = draw(self.net, x, px, self.mirror)
        j = int(e.argmin())
        lo, hi = np.percentile(x[j], [.1, 99.9])
        from copilot.learned.radius import map_radius
        k = recentred(k[j])
        return TipMap(line=line, first_line=line - CONTEXT + 1, pixel_size_nm=px, kernel=k, valid_depth_nm=max(float(hi - lo), .1),
                      radius_nm=max(float(map_radius(k, px)), .1), error_nm=max(float(np.exp(e[j])) - .05, 0.0), source="t13_free_shape")


def _self_check(checkpoint=None) -> None:
    import tempfile
    import time
    from copilot.contracts import LineRecord
    with tempfile.TemporaryDirectory() as tmp:
        if checkpoint is None and not MODEL.is_file():
            torch.manual_seed(0)
            checkpoint = Path(tmp) / "random.pt"
            torch.save({"model": FreeShapeNet().state_dict(), "with_crops": True}, checkpoint)
        rng = np.random.default_rng(0)
        z = np.zeros((1, 2, CONTEXT, WIDTH), np.float32) + rng.normal(0, .01, (1, 2, CONTEXT, WIDTH)).astype(np.float32)
        z[0, :, 59:62, 199:202] = 8.0                               # a crop has its object at the centre, right side on the right
        z[0, :, 60, 200] = 9.0
        z[0, :, 59:62, 229:232] = 4.0
        p = crops(torch.from_numpy(z))[0, 0]
        assert p[0].flatten().argmax() == CY * 2 * CX + CX and p[0, CY, CX + 30] > p[0, CY, CX - 30] + .2
        heights = np.cumsum(rng.normal(0, .3, (200, WIDTH)), 1)
        answers = []
        torch.set_num_threads(4)
        live = LiveFreeShape(checkpoint)
        ms = []
        for _ in range(2):
            live.reset()
            got = {}
            for y in range(200):
                t0 = time.perf_counter()
                m = live.step(LineRecord(y, 1.0, heights[y], heights[y]))
                if m:
                    got[y] = m
                    ms.append(1000 * (time.perf_counter() - t0))
            answers.append(got)
        assert list(answers[0]) == [127, 143, 159, 175, 191]
        assert all(np.array_equal(answers[0][y].kernel, answers[1][y].kernel) for y in answers[0])
        print(f"LiveFreeShape: repeatable; CPU {np.median(ms):.0f} ms per call (4 threads, with the mirrored window)")
        if torch.cuda.is_available():
            x = np.stack([prepare(heights, heights, 150, 0)])
            a, b = (draw(load(checkpoint or MODEL, d), x, 1.0)[0] for d in ("cpu", "cuda"))
            print(f"GPU against CPU: largest difference {np.abs(a - b).max():.1e} nm")
            assert np.abs(a - b).max() < .05
    print("all checks passed")


if __name__ == "__main__":
    import sys
    _self_check(sys.argv[1] if len(sys.argv) > 1 else None)
