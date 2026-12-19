"""Network: Ronchigrams of one area at a few known defocus offsets -> 10 aberrations with an uncertainty each."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.GELU(),
                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.s = nn.Identity() if i == o and stride == 1 else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
        self.a = nn.GELU()

    def forward(self, x):
        return self.a(self.f(x) + self.s(x))


class Net(nn.Module):
    """Output in units of pi/4 phase at 30 mrad: mean (b x 10) and log of the Laplace width (b x 10)."""

    def __init__(self, n_img, w=64):
        super().__init__()
        u = (torch.arange(256) + .5) / 128 - 1
        y, x = torch.meshgrid(u, u, indexing="ij")
        self.register_buffer("xy", torch.stack([x, y])[None], persistent=False)
        c = [w, w * 2, w * 4, w * 6, w * 8]
        self.net = nn.Sequential(
            nn.Conv2d(n_img + 2, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.GELU(), Block(w, w),
            Block(w, c[1], 2), Block(c[1], c[1]), Block(c[1], c[2], 2), Block(c[2], c[2]),
            Block(c[2], c[3], 2), Block(c[3], c[3]), Block(c[3], c[4], 2), Block(c[4], c[4]),
            nn.Conv2d(c[4], 96, 1), nn.GELU(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(96 * 64, 1024), nn.GELU(), nn.Linear(1024, 20))

    def forward(self, x):
        o = self.head(self.net(torch.cat([x, self.xy.expand(len(x), -1, -1, -1)], 1))).float()
        return torch.sinh(o[:, :10].clamp(-8, 8)), o[:, 10:].clamp(-7, 7)
