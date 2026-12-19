"""Train a small U-Net: target (+ adjoint prior) -> dose, with the differentiable forward model in the loop.

Training data: procedural lines/dots/rings, seeds 1000-1999 (train) and 2000-2039 (val).
Test seeds (100-103 held-out, 200-207 bowtie) and the bowtie family are never used here.
--mode nominal : always train at the nominal process
--mode robust  : domain randomisation of drift / gain / core width (planner still receives only the target)
"""
import argparse, time, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from twin_torch import *

FAMILIES = ('lines', 'dots', 'rings')
TRAIN_SEEDS, VAL_SEEDS = range(1000, 2000), range(2000, 2040)
CAP = NOMINAL.cap


def make_set(seeds):
    return torch.tensor(np.stack([geometry(f, s) for f in FAMILIES for s in seeds]), dtype=torch.float32)[:, None]


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())


class UNet(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.e1, self.e2, self.e3 = conv_block(2, c), conv_block(c, 2 * c), conv_block(2 * c, 4 * c)
        self.d2, self.d1 = conv_block(6 * c, 2 * c), conv_block(3 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.constant_(self.out.bias, -1.0)

    def forward(self, target, adj):
        x1 = self.e1(torch.cat([target, adj / 2], 1))
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        y2 = self.d2(torch.cat([F.interpolate(x3, size=x2.shape[-2:]), x2], 1))
        y1 = self.d1(torch.cat([F.interpolate(y2, size=x1.shape[-2:]), x1], 1))
        return CAP * torch.sigmoid(self.out(y1))


def plan(model, target, nominal_twin):
    return model(target, nominal_twin.adjoint(target))


def random_process(rng):
    return replace(NOMINAL, dx=int(rng.integers(0, 6)), dy=int(rng.integers(-3, 3)),
                   gain=float(rng.uniform(0.8, 1.1)), core=float(rng.uniform(1.0, 1.5)))


@torch.no_grad()
def hard_iou(twin, target, dose):
    p = (twin.forward(dose) >= 1).float()
    inter = (p * target).sum((1, 2, 3)); union = (p + target - p * target).sum((1, 2, 3))
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='nominal'); ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--threads', type=int, default=1); ap.add_argument('--out', default='weights/unet_nominal.pt')
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    train, val = make_set(TRAIN_SEEDS), make_set(VAL_SEEDS)
    nom = TorchTwin(NOMINAL); val_shift = TorchTwin(PUBLIC_SHIFT) if False else TorchTwin(replace(NOMINAL, dx=3, dy=1, gain=0.9, core=1.25))
    model = UNet(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.1)
    print(f'train {len(train)} val {len(val)} params {sum(p.numel() for p in model.parameters())}', flush=True)
    t0 = time.time(); best = -1
    for it in range(1, a.iters + 1):
        idx = torch.randint(0, len(train), (a.bs,)); tgt = train[idx]
        proc = NOMINAL if (a.mode == 'nominal' or rng.random() < 0.35) else random_process(rng)
        ev = TorchTwin(proc)
        dose = plan(model, tgt, nom)                     # planner only sees nominal process
        loss = fidelity_loss(ev.forward(dose), tgt, dose, CAP).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 100 == 0 or it == a.iters:
            model.eval()
            with torch.no_grad():
                d = plan(model, val, nom)
                vn, vs = hard_iou(nom, val, d).mean().item(), hard_iou(val_shift, val, d).mean().item()
            model.train()
            print(f'it {it:5d} loss {loss.item():.4f} val IoU nominal {vn:.3f} shifted {vs:.3f} [{time.time()-t0:.0f}s]', flush=True)
            score = vn + (vs if a.mode == 'robust' else 0)
            if score > best: best = score; torch.save(model.state_dict(), a.out)
    print('best val score', best)
