"""Leave-one-group-out training. --model unet34 | dino_s | dino_b. Fixed step count, last weights, no checkpoint selection.
Usage: .venv/bin/python bm111/train.py --model unet34 --steps 1500 --seed 0 --name unet34_s0"""
import argparse, time, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp, timm
from common import *
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--model", default="unet34"); A("--steps", type=int, default=1500); A("--bs", type=int, default=8); A("--crop", type=int, default=384)
A("--lr", type=float, default=5e-4); A("--seed", type=int, default=0); A("--name"); A("--cldice", type=float, default=0.); A("--folds", default=""); A("--selftrain", type=int, default=0)
a = ap.parse_args(); a.name = a.name or f"{a.model}_s{a.seed}"; dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CUDA = dev == "cuda"; amp = lambda: torch.autocast("cuda", torch.float16, enabled=CUDA)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
W = {i: work_pair(i) for i in IDS}; MU, SD = 0.449, 0.226
class Dino(nn.Module):
    """Frozen DINOv3 at 2x zoom (stride 8 in work px) from 4 depths + a small trainable conv stem for pixel detail."""
    def __init__(s, size):
        super().__init__(); n = dict(s="vit_small_patch16_dinov3.lvd1689m", b="vit_base_patch16_dinov3.lvd1689m")[size]
        s.v = timm.create_model(n, pretrained=True, num_classes=0, dynamic_img_size=True).eval().requires_grad_(False); d = s.v.embed_dim
        L = len(s.v.blocks); s.ix = [L // 4 - 1, L // 2 - 1, 3 * L // 4 - 1, L - 1]
        cb = lambda i, o, k=3, st=1: nn.Sequential(nn.Conv2d(i, o, k, st, k // 2), nn.GroupNorm(8, o), nn.GELU())
        s.pr = nn.Sequential(nn.Dropout2d(0.1), cb(4 * d, 128, 1), cb(128, 128)); s.s1 = cb(1, 32); s.s2 = cb(32, 64, 3, 2); s.s3 = cb(64, 64, 3, 2)
        s.d3 = cb(192, 96); s.d2 = cb(160, 64); s.d1 = cb(96, 32); s.o = nn.Conv2d(32, 1, 1)
    def train(s, m=True): super().train(m); s.v.eval(); return s
    def forward(s, x):
        with torch.no_grad():
            z = F.interpolate(x, scale_factor=2, mode="bilinear").repeat(1, 3, 1, 1)
            f = torch.cat(s.v.forward_intermediates(z, indices=s.ix, intermediates_only=True, norm=True), 1)
        up = lambda t, r: F.interpolate(t, size=r.shape[2:], mode="bilinear"); e1 = s.s1(x); e2 = s.s2(e1); e3 = s.s3(e2); p = s.pr(f)
        y = s.d3(torch.cat([up(p, e3), e3], 1)); y = s.d2(torch.cat([up(y, e2), e2], 1)); return s.o(s.d1(torch.cat([up(y, e1), e1], 1)))
def build():
    if a.model.startswith("dino"): return Dino(a.model[-1]).to(dev)
    return smp.Unet("resnet34" if a.model == "unet34" else a.model.split(":")[1], encoder_weights="imagenet", in_channels=1, classes=1).to(dev)
def sample(ids, src=None):
    i = ids[rng.integers(len(ids))]; im, m = (src or W)[i]; H, Wd = im.shape; c = a.crop
    if rng.random() < 0.6 and len(PTS.get(i, ())): y, x = PTS[i][rng.integers(len(PTS[i]))] + rng.integers(-c // 3, c // 3, 2)
    else: y, x = rng.integers(H), rng.integers(Wd)
    s = np.exp(rng.uniform(-0.4, 0.4)); th = rng.uniform(0, 360); M = cv2.getRotationMatrix2D((float(x), float(y)), th, s); M[:, 2] += c / 2 - np.array([x, y])
    if rng.random() < 0.5: M = np.array([[-1, 0, c - 1], [0, 1, 0]]) @ np.vstack([M, [0, 0, 1]])
    g = cv2.warpAffine(im, M, (c, c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    t = cv2.warpAffine(m.astype(np.float32), M, (c, c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101) > 0.5
    g = np.sign(g) * np.abs(g) ** np.exp(rng.uniform(-0.35, 0.35)); g = (g - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.15, 0.15)
    if rng.random() < 0.4: g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < 0.5: g = g + rng.normal(0, rng.uniform(0.01, 0.1), g.shape)
    if src is None: return g.astype(np.float32), t.astype(np.float32), np.ones((c, c), np.float32)
    w = cv2.warpAffine(SURE[i].astype(np.float32), M, (c, c), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return g.astype(np.float32), t.astype(np.float32), w
def unlabelled():
    """Plain TIFs without a mask, <= 16 nm/px, as {id: normalised work-scale image}."""
    import glob, logging, re, tifffile; logging.disable(50); U = {}
    for f in sorted(glob.glob(str(R / "dl_nomad/TEM_TIF_files/*.TIF"))):
        k = re.search(r"_(\d+)\.TIF", f)[1]
        if k in IDS: continue
        with tifffile.TiffFile(f) as t: n, d = t.pages[0].tags["XResolution"].value; px = d / n * 1e7; im = t.pages[0].asarray()[:2048]
        if px <= 16: U[k] = norm(to_work(im, px))
    return U
def allowed(U, held, thr=0.2):
    """Leak guard: drop every unlabelled image that directly shows tissue of a held-out image (overlap_verify.py full-area NCC >= thr).
    Pseudo-labels come from a teacher that never saw the held-out mask, so this only removes exposure to its pixels."""
    bad = {q for r, _, _, x, y, _ in json.load(open(B / "overlap_verified.json")) if r >= thr and (x in held or y in held) for q in (x, y)}
    return [k for k in U if k not in bad]
def skel(x, n=8):
    er = lambda z: -F.max_pool2d(-z, 3, 1, 1); op = lambda z: F.max_pool2d(er(z), 3, 1, 1); s = F.relu(x - op(x))
    for _ in range(n): x = er(x); d = F.relu(x - op(x)); s = s + F.relu(d - s * d)
    return s
def loss_fn(o, t, w=None):
    w = torch.ones_like(t) if w is None else w; p = o.sigmoid() * w; t = t * w; l = (F.binary_cross_entropy_with_logits(o, t, reduction='none') * w).sum() / w.sum().clamp(min=1) + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    if a.cldice:
        sp, st = skel(p), skel(t); tp, ts = ((sp * t).sum() + 1) / (sp.sum() + 1), ((st * p).sum() + 1) / (st.sum() + 1); l = l + a.cldice * (1 - 2 * tp * ts / (tp + ts))
    return l
def predict(net, im, c=512, st=256, tta=8):
    H, Wd = im.shape; ph, pw = max(c, int(np.ceil((H - c) / st)) * st + c if H > c else c), max(c, int(np.ceil((Wd - c) / st)) * st + c if Wd > c else c)
    x = np.pad(im, ((0, ph - H), (0, pw - Wd)), mode="reflect"); P = np.zeros_like(x); N = np.zeros_like(x)
    w = np.outer(np.hanning(c + 2)[1:-1], np.hanning(c + 2)[1:-1]).astype(np.float32) + 1e-3; net.eval()
    with torch.no_grad(), amp():
        for y in range(0, ph - c + 1, st):
            for z in range(0, pw - c + 1, st):
                t = torch.from_numpy((x[y:y + c, z:z + c][None, None] - MU) / SD).to(dev); q = 0
                for k in range(4 if tta == 8 else 1):
                    for fl in ((0, 1) if tta == 8 else (0,)):
                        u = torch.rot90(t, k, (2, 3)); u = u.flip(3) if fl else u; o = net(u).float().sigmoid(); o = o.flip(3) if fl else o; q = q + torch.rot90(o, -k, (2, 3)) / tta
                P[y:y + c, z:z + c] += w * q[0, 0].float().cpu().numpy(); N[y:y + c, z:z + c] += w
    return (P / N)[:H, :Wd]
PTS = {i: np.argwhere(W[i][1]) for i in IDS}
if __name__ == "__main__":
    out, base, U, SURE, t0 = {}, {}, None, {}, time.time(); use = [FOLDS[int(k)] for k in a.folds.split(",")] if a.folds else FOLDS
    for k, f in enumerate(use):
        tr = [i for i in IDS if i not in f]; net = build(); ps = [p for p in net.parameters() if p.requires_grad]
        def fit(steps, lr, pseudo=None):
            opt = torch.optim.AdamW(ps, lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.1); net.train(); scaler = torch.amp.GradScaler("cuda", enabled=CUDA)
            for s in range(steps):
                g, t, w = zip(*[sample(list(pseudo), pseudo) if pseudo and j % 2 else sample(tr) for j in range(a.bs)])
                x = torch.from_numpy((np.stack(g)[:, None] - MU) / SD).to(dev); t, w = (torch.from_numpy(np.stack(v)[:, None]).to(dev) for v in (t, w))
                with amp(): o = net(x)
                l = loss_fn(o.float(), t, w); opt.zero_grad(); scaler.scale(l).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(ps, 1.0); scaler.step(opt); scaler.update(); sch.step()
                if s % 100 == 0: print(f"{a.name} fold{k} {'self ' if pseudo else ''}step{s} loss {l.item():.3f} {time.time()-t0:.0f}s", flush=True)
        fit(a.steps, a.lr)
        if a.selftrain:
            for i in f: base[i] = predict(net, W[i][0])
            U = U or unlabelled(); ok = allowed(U, f); SURE, PL = {}, {}
            for u in ok: q = predict(net, U[u], tta=1); PL[u] = (U[u], q > 0.5); SURE[u] = (q < 0.2) | (q > 0.8); PTS[u] = np.argwhere(q > 0.8)
            print(f"  fold{k} held {f}: {len(ok)} of {len(U)} unlabelled images used: {ok}", flush=True)
            if ok: fit(a.selftrain, a.lr / 2, PL)
        for i in f: out[i] = predict(net, W[i][0]); print("  ", i, "dice@0.5 work", round(float(dice(out[i] > 0.5, W[i][1])), 3), flush=True)
    if not a.folds:
        evaluate(a.name, out)
        if base: evaluate(a.name + '_teacher', base)
    print("total s", round(time.time() - t0))
