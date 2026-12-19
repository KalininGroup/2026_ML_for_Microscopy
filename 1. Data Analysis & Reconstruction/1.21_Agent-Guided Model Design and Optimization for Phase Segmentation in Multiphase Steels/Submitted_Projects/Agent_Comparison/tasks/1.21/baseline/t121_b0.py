"""1.21 stand-in B0: small U-Net, ferrite(0)/martensite(1)/ignore(255), DP800 pairs from Zenodo 11224127 (nnU_Net/data).
Run: .venv/bin/python t121_b0.py [epochs]
Split: Zenodo 'testing' 7 pairs = internal test; 164 'training' pairs -> seeded 144 train / 20 val (organisers' 143/20/7 split file is not public).
"""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from skimage.filters import threshold_otsu
R = 't121/raw/nnU_Net/data'; EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'

def load(sub):
    X, Y, names = [], [], []
    for f in sorted(f for f in os.listdir(f'{R}/{sub}/output') if f.endswith('.png')):
        a = np.asarray(Image.open(f'{R}/{sub}/input/{f}').convert('L'))[:512, :512]
        m = np.asarray(Image.open(f'{R}/{sub}/output/{f}').convert('RGB'))[:512, :512].astype(int)
        y = np.full(m.shape[:2], 255, np.uint8)
        y[(np.abs(m - [62, 38, 168]).sum(-1) < 30)] = 0      # purple  = ferrite
        y[(np.abs(m - [20, 190, 184]).sum(-1) < 30)] = 1     # teal    = martensite ; yellow (damage) / black stay 255 = ignore
        X.append(a); Y.append(y); names.append(f)
    return np.stack(X).astype(np.float32) / 255, np.stack(Y), names

Xa, Ya, _ = load('training'); Xte, Yte, _ = load('testing')
perm = rng.permutation(len(Xa)); va, tr = perm[:20], perm[20:]
print(f"device {dev}; train {len(tr)} val {len(va)} test {len(Xte)}; image 512x512; class share ferrite {np.mean(Ya==0):.3f} martensite {np.mean(Ya==1):.3f} ignore {np.mean(Ya==255):.4f}")

def metrics(pred, y):
    k = y != 255; out = {}
    for c, n in ((0, 'ferrite'), (1, 'martensite')):
        out['iou_' + n] = float(((pred == c) & (y == c) & k).sum() / (((pred == c) | (y == c)) & k).sum())
    out['miou'] = (out['iou_ferrite'] + out['iou_martensite']) / 2
    fp = np.array([(p[kk] == 1).mean() for p, kk in zip(pred, k)]); ft = np.array([(t[kk] == 1).mean() for t, kk in zip(y, k)])
    out['mart_frac_mae_pp'] = float(np.abs(fp - ft).mean() * 100); out['mart_frac_signed_pp'] = float((fp - ft).mean() * 100)
    return out
fmt = lambda d: ' '.join(f"{k}={v:.4f}" if 'iou' in k else f"{k}={v:+.2f}" for k, v in d.items())

# no-training reference: per-image Otsu threshold, polarity chosen on the training set
ot = lambda X, s: np.stack([((x > threshold_otsu(x)) == s).astype(np.uint8) for x in X])
s = max((True, False), key=lambda s: metrics(ot(Xa[tr], s), Ya[tr])['miou'])
print('OTSU   val :', fmt(metrics(ot(Xa[va], s), Ya[va]))); print('OTSU   test:', fmt(metrics(ot(Xte, s), Yte)))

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
net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
print('params', sum(p.numel() for p in net.parameters()))

@torch.no_grad()
def predict(X):
    net.eval(); return np.concatenate([net(torch.from_numpy(X[i:i + 4, None]).to(dev)).argmax(1).cpu().numpy() for i in range(0, len(X), 4)])

Xt, Yt = torch.from_numpy(Xa[tr]), torch.from_numpy(Ya[tr].astype(np.int64)); t0 = time.time(); best = (-1, None)
for ep in range(EPOCHS):
    net.train(); te = time.time(); tot = 0
    for it in range(4 * len(tr) // 8):                      # 4 random 256px crops per image per epoch, batch 8
        idx = torch.randint(len(tr), (8,)); oy, ox = np.random.randint(0, 257, 2)
        x, y = Xt[idx, oy:oy + 256, ox:ox + 256], Yt[idx, oy:oy + 256, ox:ox + 256]
        if np.random.rand() < .5: x, y = x.flip(1), y.flip(1)
        if np.random.rand() < .5: x, y = x.flip(2), y.flip(2)
        loss = F.cross_entropy(net(x[:, None].to(dev)), y.to(dev), ignore_index=255)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    m = metrics(predict(Xa[va]), Ya[va])
    if m['miou'] > best[0]: best = (m['miou'], {k: v.detach().clone() for k, v in net.state_dict().items()}, ep + 1)
    print(f"epoch {ep+1:2d} loss {tot/(4*len(tr)//8):.4f} epoch_time {time.time()-te:.1f}s  val: {fmt(m)}", flush=True)
net.load_state_dict(best[1])
print(f"train wall time {time.time()-t0:.1f}s for {EPOCHS} epochs; best val epoch {best[2]}")
print('UNET   val :', fmt(metrics(predict(Xa[va]), Ya[va]))); print('UNET   test:', fmt(metrics(predict(Xte), Yte)))
