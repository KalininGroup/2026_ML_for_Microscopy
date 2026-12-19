"""1.11 few-shot basement-membrane segmentation: FROZEN foundation encoder + light conv head.
Same data, 3 image-level folds and full-res Dice scorer as scripts/bm_unet_cv.py (via bm_common).
Backbones: dinov2_s, dinov3_s, dinov3_b (timm), microsam_em (micro-SAM vit_b_em_organelles image encoder), sam_b.
Usage (from data-access-b): .venv/bin/python -I scripts/bm_fm_cv.py <backbone> [scale=1.0] [iters=2500] [seed=0] [method_id]
Features of the 4 rotations of every image are computed once (no labels involved); only the head is trained,
on training-fold images only. Probability threshold fixed at 0.5 (not tuned)."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
from scipy.ndimage import gaussian_filter
from bm_common import load, folds, dice_iou, down, log_result

BB = sys.argv[1]; SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2500; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
MID = sys.argv[5] if len(sys.argv) > 5 else f"fm-{BB}"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
G = 1024  # DS=2 working grid, as in the baseline
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def get_encoder():
    if BB.startswith("dino"):
        import timm
        name = {"dinov2_s": "vit_small_patch14_dinov2.lvd142m", "dinov3_s": "vit_small_patch16_dinov3.lvd1689m",
                "dinov3_b": "vit_base_patch16_dinov3.lvd1689m", "dinov2_b": "vit_base_patch14_dinov2.lvd142m"}[BB]
        m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True).eval().to(dev)
        p = m.patch_embed.patch_size[0]; npre = m.num_prefix_tokens
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

        def enc(x):  # x: (h,w) float 0..1 tensor, h,w multiples of p
            h, w = x.shape
            y = ((x[None].expand(3, h, w) - mean) / std)[None]
            t = m.forward_features(y)[:, npre:]
            return t.reshape(1, h // p, w // p, -1).permute(0, 3, 1, 2)[0]
        return enc, p, 64
    if BB in ("microsam_em", "sam_b"):
        from segment_anything import sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=None)
        if BB == "microsam_em":
            sd = torch.load(os.path.join(ROOT, "weights", "microsam_vit_b_em_organelles.pt"), map_location="cpu", weights_only=False)
            sd = sd.get("model_state", sd.get("model", sd)) if isinstance(sd, dict) else sd
        else:
            sd = torch.load(os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth"), map_location="cpu")
        print("load", sam.load_state_dict(sd, strict=False))
        e = sam.image_encoder.eval().to(dev)
        mean = torch.tensor([123.675, 116.28, 103.53], device=dev)[:, None, None] / 255; std = torch.tensor([58.395, 57.12, 57.375], device=dev)[:, None, None] / 255

        def enc(x):  # SAM wants exactly 1024x1024
            h, w = x.shape
            y = ((x[None].expand(3, h, w) - mean) / std)[None]
            if (h, w) != (1024, 1024): y = F.pad(y, (0, 1024 - w, 0, 1024 - h))
            return e(y)[0][:, : h // 16, : w // 16]
        return enc, 16, 64
    raise SystemExit("unknown backbone " + BB)


@torch.no_grad()
def featmap(enc, p, tmax, img):
    """img (2048,2048) 0..1 -> (C,N,N) feature map covering the whole image (resized to N*p, tiled into k x k)."""
    N0 = round(img.shape[0] * SCALE / p); k = math.ceil(N0 / tmax); m = math.ceil(N0 / k); N = k * m
    im = cv2.resize(img, (N * p, N * p), interpolation=cv2.INTER_AREA if N * p < img.shape[0] else cv2.INTER_LINEAR)
    x = torch.from_numpy(im).to(dev)
    rows = []
    for a in range(k):
        rows.append(torch.cat([enc(x[a * m * p:(a + 1) * m * p, b * m * p:(b + 1) * m * p]) for b in range(k)], 2))
    return torch.cat(rows, 1).half()


class Head(nn.Module):
    def __init__(s, C):
        super().__init__()
        s.low = nn.Sequential(nn.Conv2d(C, 128, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True))
        s.img = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(True), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(True))
        s.fuse = nn.Sequential(nn.Conv2d(80, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, 1, 1))

    def forward(s, f, grid, im):  # f (B,C,N,N), grid (B,h,w,2) normalized over the full image, im (B,1,h,w)
        lo = F.grid_sample(s.low(f), grid, mode="bilinear", align_corners=False)
        return s.fuse(torch.cat([lo, s.img(im)], 1))


def grid_for(y0, x0, h, w):
    ys = (torch.arange(y0, y0 + h, device=dev) + 0.5) / G * 2 - 1; xs = (torch.arange(x0, x0 + w, device=dev) + 0.5) / G * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], -1)


T0 = time.time()
data = load(os.path.join(ROOT, "dl_nomad"))
ids = [d[0] for d in data]; full_m = [d[2] for d in data]
im_s = [down(d[1]) for d in data]; mk_s = [down(d[2].astype(np.float32)) > 0.5 for d in data]
sm_full = [gaussian_filter(d[1], 4) for d in data]
t = time.time()
CF = os.path.join(ROOT, "cache", f"feat_{BB}_{SCALE}.pt")  # label-free feature cache (image -> encoder output)
if os.path.exists(CF):
    FE = [[x.to(dev) for x in row] for row in torch.load(CF)]
else:
    enc, p, tmax = get_encoder()
    FE = []  # FE[i][r] = features of rot90(image_i, r)
    for d in data:
        FE.append([featmap(enc, p, tmax, np.ascontiguousarray(np.rot90(d[1], r))) for r in range(4)])
    os.makedirs(os.path.dirname(CF), exist_ok=True); torch.save([[x.cpu() for x in row] for row in FE], CF)
    del enc; torch.mps.empty_cache() if dev == "mps" else None
C = FE[0][0].shape[0]; Nt = FE[0][0].shape[1]
print(f"backbone {BB} scale {SCALE} | feat C={C} grid {Nt}x{Nt} (stride {2048/Nt:.1f} px full-res) | features {time.time()-t:.0f}s", flush=True)
IMR = [[torch.from_numpy(np.ascontiguousarray(np.rot90(im_s[i], r))).to(dev) for r in range(4)] for i in range(len(data))]
MKR = [[np.ascontiguousarray(np.rot90(mk_s[i], r)) for r in range(4)] for i in range(len(data))]

P, BS = 256, 8
rows = []
for f, te in enumerate(folds(len(data))):
    tr = [i for i in range(len(data)) if i not in te]
    ths = np.arange(0.2, 0.8, 0.01)
    best = max(ths, key=lambda th: np.mean([dice_iou(sm_full[i] < th, full_m[i])[0] for i in tr]))
    net = Head(C).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    net.train(); t0 = time.time()
    for it in range(ITERS):
        fs, gs, ims, ys = [], [], [], []
        for _ in range(BS):
            i = tr[rng.integers(len(tr))]; r = int(rng.integers(4)); mk = MKR[i][r]
            if rng.random() < 0.7 and mk.any():
                yy, xx = np.nonzero(mk); j = rng.integers(len(yy))
                y0 = int(np.clip(yy[j] - rng.integers(P), 0, G - P)); x0 = int(np.clip(xx[j] - rng.integers(P), 0, G - P))
            else:
                y0, x0 = int(rng.integers(G - P + 1)), int(rng.integers(G - P + 1))
            fs.append(FE[i][r]); gs.append(grid_for(y0, x0, P, P))
            a = IMR[i][r][y0:y0 + P, x0:x0 + P]
            a = torch.clamp((a - 0.5) * float(rng.uniform(0.8, 1.25)) + 0.5 + float(rng.uniform(-0.1, 0.1)), 0, 1)
            ims.append(a); ys.append(torch.from_numpy(mk[y0:y0 + P, x0:x0 + P].astype(np.float32)))
        fb = torch.stack(fs).float(); gb = torch.stack(gs); ib = torch.stack(ims)[:, None]; yb = torch.stack(ys)[:, None].to(dev)
        for g in opt.param_groups: g["lr"] = 1e-3 * (0.5 * (1 + math.cos(math.pi * it / ITERS)) * 0.95 + 0.05)
        lg = net(fb, gb, ib); pr = torch.sigmoid(lg)
        loss = F.binary_cross_entropy_with_logits(lg, yb) + 1 - (2 * (pr * yb).sum() + 1) / (pr.sum() + yb.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    for i in te:
        with torch.no_grad():
            acc = 0
            for r in range(4):
                pr = torch.sigmoid(net(FE[i][r][None].float(), grid_for(0, 0, G, G)[None], IMR[i][r][None, None]))
                acc = acc + torch.rot90(pr, -r, (2, 3))
            pr = F.interpolate(acc / 4, size=full_m[i].shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        np.save(os.path.join(ROOT, "preds", f"{MID}_s{SEED}_{ids[i]}.npy"), (pr * 255).astype(np.uint8)) if os.path.isdir(os.path.join(ROOT, "preds")) else None
        g = full_m[i]; d, j = dice_iou(pr > 0.5, g); dt, _ = dice_iou(sm_full[i] < best, g)
        rows.append((ids[i], d, j, dt))
        print(f"fold {f} img {ids[i]} | {BB} dice {d:.3f} iou {j:.3f} | threshold dice {dt:.3f}", flush=True)
    print(f"fold {f}: {ITERS} iters {time.time()-t0:.0f}s", flush=True)
r = np.array([x[1:] for x in rows]); rt = time.time() - T0
print(f"=== {BB} scale {SCALE}: mean Dice {r[:,0].mean():.3f} (sd {r[:,0].std():.3f}, min {r[:,0].min():.3f}, max {r[:,0].max():.3f}) | mean IoU {r[:,1].mean():.3f} | threshold baseline {r[:,2].mean():.3f} | wins {int((r[:,0]>r[:,2]).sum())}/9 | wall {rt:.0f}s")
cmd = f"cd data-access-b && .venv/bin/python -I scripts/bm_fm_cv.py {' '.join(sys.argv[1:])}"
None if MID == "smoke" else log_result("1.11", MID, "mean Dice, 3-fold image CV, full-res (bm_unet_cv.py scorer)", float(r[:, 2].mean()), float(r[:, 0].mean()), cmd, SEED, rt,
           {"per_image": {a: round(float(b), 4) for a, b, *_ in rows}, "backbone": BB, "scale": SCALE, "iters": ITERS})
