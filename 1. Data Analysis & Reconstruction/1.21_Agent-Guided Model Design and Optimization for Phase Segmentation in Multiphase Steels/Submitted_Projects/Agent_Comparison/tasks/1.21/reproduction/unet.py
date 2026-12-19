"""U-Net blocks from the staged t121_b0.py baseline."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):
    def __init__(s, c=16):
        super().__init__(); s.e = nn.ModuleList([blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c), blk(4 * c, 8 * c)])
        s.u = nn.ModuleList([nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), nn.ConvTranspose2d(2 * c, c, 2, 2)])
        s.d = nn.ModuleList([blk(8 * c, 4 * c), blk(4 * c, 2 * c), blk(2 * c, c)]); s.o = nn.Conv2d(c, 2, 1)
    def forward(s, x):
        sk = []
        for i, e in enumerate(s.e):
            x = e(x if i == 0 else F.max_pool2d(x, 2)); sk.append(x)
        for i, (u, d) in enumerate(zip(s.u, s.d)): x = d(torch.cat([u(x), sk[-2 - i]], 1))
        return s.o(x)
