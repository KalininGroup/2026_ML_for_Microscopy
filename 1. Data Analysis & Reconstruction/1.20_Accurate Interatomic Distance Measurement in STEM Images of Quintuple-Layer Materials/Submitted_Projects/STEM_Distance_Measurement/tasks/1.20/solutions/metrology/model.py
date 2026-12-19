import torch
import torch.nn as nn
import torch.nn.functional as F


def block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1),
        nn.GroupNorm(8, co),
        nn.SiLU(),
        nn.Conv2d(co, co, 3, padding=1),
        nn.GroupNorm(8, co),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self, base=32, depth=4, outputs=1):
        super().__init__()
        ch = [base * 2**i for i in range(depth)]
        self.down = nn.ModuleList()
        c = 1
        for co in ch:
            self.down.append(block(c, co))
            c = co
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(
                nn.ModuleDict(
                    {
                        "t": nn.ConvTranspose2d(c, co, 2, stride=2),
                        "b": block(2 * co, co),
                    }
                )
            )
            c = co
        self.head = nn.Conv2d(c, outputs, 1)

    def forward(self, x):
        sk = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                sk.append(x)
                x = F.max_pool2d(x, 2)
        for u in self.up:
            x = u["b"](torch.cat([u["t"](x), sk.pop()], 1))
        return self.head(x)
