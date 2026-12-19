"""python train.py MODE STEPS: trains on ../../outputs/3.06/data/MODE_*.npz; seeds 900+ are validation only."""
import glob, sys, time
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from net import UNet

mode, steps = sys.argv[1], int(sys.argv[2])
D = "../../outputs/3.06"
files = sorted(glob.glob(f"{D}/data/{mode}_[0-9]*.npz"))
val = [f for f in files if int(f.split("_")[-1][:-4]) >= 900]


def load(fs):
    z = [np.load(f) for f in fs]
    return [torch.from_numpy(np.concatenate([q[k] for q in z])) for k in ("x", "y", "obj")]


def batch(d, idx, crop, train=True):
    xs, ys, os = [], [], []
    for k in idx:
        i, j = (np.random.randint(0, 1025 - crop, 2) if train else (0, 0))
        x, y = d[0][k, i:i+crop, j:j+crop], d[1][k, i:i+crop, j:j+crop]
        if train:
            r = np.random.randint(8)
            x, y = torch.rot90(x, r % 4), torch.rot90(y, r % 4)
            if r > 3:
                x, y = x.flip(0), y.flip(0)
        xs.append(x), ys.append(y), os.append(d[2][k])
    x = torch.stack(xs).cuda().float()[:, None] / 10
    y, o = torch.stack(ys).cuda().long(), torch.stack(os).cuda()
    t = torch.stack([o[b][y[b]] for b in range(len(idx))])  # per pixel: mean ln d, n, min d, length
    return x, (y > 0).float(), t[..., 0], t[..., 1].clamp(min=1).log()


def losses(p, m, lnd, lnn):
    p = p.float()
    s = torch.sigmoid(p[:, 0])
    seg = bce(p[:, 0], m, pos_weight=torch.tensor(3.0).cuda()) + 1 - (2 * (s * m).sum() + 1) / (s.sum() + m.sum() + 1)
    n = m.sum() + 1
    ls = p[:, 2].clamp(-5, 2)
    reg = (((p[:, 1] - lnd).abs() * torch.exp(-ls) + ls) * m).sum() / n
    cnt = ((p[:, 3] - lnn).abs() * m).sum() / n
    return seg + .5 * reg + .5 * cnt, (seg, ((p[:, 1] - lnd).abs() * m).sum() / n, cnt)


tr, va = load([f for f in files if f not in val]), load(val)
print(mode, "train", len(tr[0]), "val", len(va[0]), flush=True)
net = UNet().cuda()
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps, pct_start=.05)
t0 = time.time()
for it in range(1, steps + 1):
    x, *t = batch(tr, np.random.randint(0, len(tr[0]), 10), 512)
    with torch.autocast("cuda", torch.bfloat16):
        p = net(x)
    loss, _ = losses(p, *t)
    opt.zero_grad(), loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(), sch.step()
    if it % 1000 == 0 or it == steps:
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            q = [[float(v) for v in losses(net(b[0]), *b[1:])[1]] for b in (batch(va, range(k, k + 4), 1024, False) for k in range(0, len(va[0]), 4))]
        net.train()
        print(f"{it} {time.time()-t0:.0f}s val seg {np.mean([a[0] for a in q]):.3f} |dln d| {np.mean([a[1] for a in q]):.3f} |dln n| {np.mean([a[2] for a in q]):.3f}", flush=True)
        torch.save(net.state_dict(), f"{D}/{mode}.pt")
