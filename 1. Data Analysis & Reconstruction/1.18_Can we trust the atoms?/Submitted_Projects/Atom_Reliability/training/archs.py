"""Denoising backbones. All take (B, in_ch, H, W) and return (B, 1, H, W) as a residual over the mean of the inputs."""
import torch, torch.nn as nn, torch.nn.functional as F


class UNet(nn.Module):  # same family as experiments 01/03
    def __init__(s, in_ch=1, c=32):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(.1), nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(.1))
        s.e1, s.e2, s.e3 = blk(in_ch, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), blk(4 * c, 2 * c)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), blk(2 * c, c)
        s.out = nn.Conv2d(c, 1, 1)

    def forward(s, x):
        a = s.e1(x); b = s.e2(F.max_pool2d(a, 2)); c = s.e3(F.max_pool2d(b, 2))
        b = s.d2(torch.cat([s.u2(c), b], 1)); a = s.d1(torch.cat([s.u1(b), a], 1))
        return x.mean(1, keepdim=True) + s.out(a)


# ---- NAFNet (Chen et al. 2022): activation-free blocks, SimpleGate + simplified channel attention ----
class LayerNorm2d(nn.Module):
    def __init__(s, c):
        super().__init__(); s.w, s.b = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(s, x):
        mu = x.mean(1, keepdim=True); var = (x - mu).pow(2).mean(1, keepdim=True)
        return (x - mu) / (var + 1e-6).sqrt() * s.w[:, None, None] + s.b[:, None, None]


class NAFBlock(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.n1, s.n2 = LayerNorm2d(c), LayerNorm2d(c)
        s.c1, s.dw, s.c3 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c), nn.Conv2d(c, c, 1)
        s.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        s.c4, s.c5 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        s.beta, s.gamma = nn.Parameter(torch.zeros(1, c, 1, 1)), nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(s, x):
        y = s.dw(s.c1(s.n1(x))); a, b = y.chunk(2, 1); y = a * b; y = s.c3(y * s.sca(y)); x = x + s.beta * y
        y = s.c4(s.n2(x)); a, b = y.chunk(2, 1); return x + s.gamma * s.c5(a * b)


class NAFNet(nn.Module):
    def __init__(s, in_ch=1, c=32, enc=(1, 1, 2), mid=2, dec=(1, 1, 1)):
        super().__init__()
        s.intro, s.ending = nn.Conv2d(in_ch, c, 3, padding=1), nn.Conv2d(c, 1, 3, padding=1)
        s.encs, s.downs, s.ups, s.decs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        ch = c
        for n in enc:
            s.encs.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)])); s.downs.append(nn.Conv2d(ch, 2 * ch, 2, 2)); ch *= 2
        s.mid = nn.Sequential(*[NAFBlock(ch) for _ in range(mid)])
        for n in dec:
            s.ups.append(nn.Sequential(nn.Conv2d(ch, 2 * ch, 1, bias=False), nn.PixelShuffle(2))); ch //= 2
            s.decs.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))

    def forward(s, x):
        h = s.intro(x); skips = []
        for e, d in zip(s.encs, s.downs): h = e(h); skips.append(h); h = d(h)
        h = s.mid(h)
        for u, d, sk in zip(s.ups, s.decs, skips[::-1]): h = d(u(h) + sk)
        return x.mean(1, keepdim=True) + s.ending(h)


ARCHS = {"unet": UNet, "nafnet": NAFNet}
