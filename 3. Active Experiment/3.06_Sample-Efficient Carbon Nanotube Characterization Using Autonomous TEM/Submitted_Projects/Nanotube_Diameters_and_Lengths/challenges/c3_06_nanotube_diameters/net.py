"""U-Net read per pixel: tube or not, mean ln(diameter) of the object there with its log error, ln(number of tubes)."""
import torch
from torch import nn


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, w=(32, 48, 96, 160, 224)):
        super().__init__()
        self.down = nn.ModuleList(block(i, o) for i, o in zip((1,) + w[:-1], w))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(w[:0:-1], w[-2::-1]))
        self.out = nn.Conv2d(w[0], 4, 1)

    def forward(self, x):
        x, skip = x / 3, []
        for k, d in enumerate(self.down):
            x = d(x if k == 0 else nn.functional.avg_pool2d(x, 2))
            skip.append(x)
        for u, s in zip(self.up, skip[-2::-1]):
            x = u(torch.cat([nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear"), s], 1))
        return self.out(x)
