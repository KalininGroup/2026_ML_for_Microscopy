"""3.19 test on all HCCI images. Each image is read only by the four pair-trained networks that never saw its state. No training, no tuning.
predict() and norm() are copied unchanged from retrain/run.py. The 48 known images are run too and must reproduce res_gpu*.json."""
import csv, glob, io, json, os, subprocess, sys, time, zipfile
OUT = "/kaggle/working"
def find(p): q = sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True)); assert q, p; return q[0]
if len(sys.argv) < 2 or not sys.argv[1].isdigit():
    T0 = time.time(); subprocess.run("pip install -q segmentation-models-pytorch 'openpyxl>=3.1' 2>&1 | tail -2; nvidia-smi -L", shell=True)
    subprocess.run("find /kaggle/input -maxdepth 6 | head -80; ls -la $(dirname $(find /kaggle/input -name hcci.zip | head -1))", shell=True)
    import torch; n = max(torch.cuda.device_count(), 1)
    P = [subprocess.Popen(f"CUDA_VISIBLE_DEVICES={g} python -u {os.path.abspath(__file__)} {g} {n} 2>&1 | tee {OUT}/gpu{g}.log", shell=True) for g in range(n)]
    [p.wait() for p in P]
    R = [r for g in range(n) for r in json.load(open(f"{OUT}/test_gpu{g}.json"))]
    old = {(r["roi"], r["view"], r["arch"], r["seed"]): r for f in sorted(glob.glob("/kaggle/input/**/res_gpu*.json", recursive=True)) for r in json.load(open(f)) if len(r["train"]) == 2}
    d = [abs(q["hard"] - old[k]["hard"]) * 100 for r in R if r["known"] for q in r["nets"] for k in [(r["roi"], r["known"], q["arch"], q["seed"])]]
    print("KNOWN CHECK: networks x images", len(d), "max difference pp", max(d) if d else None); print("ALL DONE", len(R), "images", round(time.time() - T0), "s"); sys.exit()

import numpy as np, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
from PIL import Image
from scipy import ndimage as ndi
G, N = int(sys.argv[1]), int(sys.argv[2]); dev = "cuda"; SPEC = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
ARCH = [("resnet34", 0), ("efficientnet-b3", 1), ("resnet34", 2), ("efficientnet-b3", 3)]
def norm(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / max(hi - lo, 1e-6), -0.2, 1.2).astype(np.float32)
pre = lambda x: ((x - .45) / .25).repeat(1, 3, 1, 1)
@torch.no_grad()
def predict(net, a):
    x = torch.tensor(norm(a), device=dev)[None, None].clamp(0, 1); P = []
    for s in (.375, .5, .6875):
        n = int(round(a.shape[0] * s / 32)) * 32; y = F.interpolate(x, (n, n), mode="bilinear", antialias=True); p = 0
        for k in range(4):
            for f in (0, 1):
                z = torch.rot90(y, k, (2, 3)); z = z.flip(3) if f else z
                with torch.autocast("cuda"): q = net(pre(z)).float().sigmoid()
                q = q.flip(3) if f else q; p = p + torch.rot90(q, -k, (2, 3)) / 8
        P.append(F.interpolate(p, (512, 512), mode="bilinear", antialias=True)[0, 0])
    return torch.stack(P)
NET = {}
for h in SPEC:                                              # h = state of the test image: networks trained on the OTHER two states only
    t = "+".join(s for s in SPEC if s != h); NET[h] = []
    for a, s in ARCH:
        net = smp.Unet(a, encoder_weights=None); net.load_state_dict(torch.load(find(f"w_{t}_{a}_{s}.pt"), map_location="cpu")); NET[h].append((a, s, net.to(dev).eval()))
def otsu(a):
    h, e = np.histogram(a, 256); c = (e[1:] + e[:-1]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); w2 = w[-1] - w
    with np.errstate(all="ignore"): s = w * w2 * (m / w - (m[-1] - m) / w2) ** 2
    return c[np.nanargmax(s[:-1])]
def edge(g, M, ok):
    """Mean grey level against signed distance (px) from the reference outline; + is inside the carbide. Bins of 1 px, -60..60."""
    d = np.where(M, ndi.distance_transform_edt(M) - .5, .5 - ndi.distance_transform_edt(~M)); b = np.floor(d).astype(int); k = (np.abs(d) < 60) & ok; i = b[k] + 60
    n = np.bincount(i, minlength=120); s = np.bincount(i, g[k].astype(float), minlength=120); return (s / np.maximum(n, 1)).round(3).tolist(), n.tolist()
z = zipfile.ZipFile(find("hcci.zip")); have = set(z.namelist()); SEL = {}
import openpyxl
v = list(openpyxl.load_workbook(io.BytesIO(z.read("Metadata_All_Samples.xlsx")), read_only=True, data_only=True).active.values); META = [dict(zip(v[0], r)) for r in v[1:] if r[0] is not None]
old = {(r["roi"], r["view"]) for f in glob.glob("/kaggle/input/**/res_gpu*.json", recursive=True) for r in json.load(open(f))}
rd = lambda n: np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB")); res = []; keep = {}; t0 = time.time()
def crop(a): h, w = a.shape[:2]; return a[(h - min(h, 1024)) // 2:, (w - min(w, 1024)) // 2:][:1024, :1024]
META = [m for m in META if f"Images/{m['File Name']}.png" in have and f"Masks/{m['File Name']}_Mask.png" in have]
for i, m in enumerate(META[G::N]):
    f = m["File Name"]; g = np.ascontiguousarray(crop(rd(f"Images/{f}.png"))[..., 0]); M = np.all(crop(rd(f"Masks/{f}_Mask.png")) == (255, 0, 255), -1); assert g.shape == M.shape == (1024, 1024), (f, g.shape, M.shape)
    roi = f"{m['Sample']}_{m['Kind']}_{m['Etching']}"; y2 = M.reshape(512, 2, 512, 2).mean((1, 3)) >= .5; Q = []; mean = 0; vw = f"{str(m['Detector']).lower()}_{m['Dwell Time cat']}"
    known = vw if m["SEM"] == "Helios NanoLab" and int(m["Voltage"]) == 10000 and (roi, vw) in old else ""
    for a, s, net in NET[m["Sample"]]:
        p = predict(net, g); q = p.mean(0); h = (q > .5).cpu().numpy(); mean = mean + q / 4
        Q.append(dict(arch=a, seed=s, hard=float(h.mean()), soft=float(q.mean()), hard_scales=[float((x > .5).float().mean()) for x in p], iou=float((h & y2).sum() / max((h | y2).sum(), 1))))
    keep[str(f)] = (mean * 255).round().byte().cpu().numpy(); e0 = g == 0; lab, _ = ndi.label(e0); ar = np.bincount(lab.ravel()); bad = [x for x in np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]) if x and ar[x] > 500]; ok = ~np.isin(lab, bad)
    sm = ndi.gaussian_filter(g.astype(float), 2); pr, cn = edge(g, M, ok)
    res.append(dict(id=f, roi=roi, specimen=m["Sample"], kind=m["Kind"], etch=m["Etching"], sem=m["SEM"], det=m["Detector"], kv=int(m["Voltage"]) // 1000, dwell_cat=m["Dwell Time cat"], dwell=float(m["Dwell Time"]), known=known, true=float(M.mean()), empty=float(1 - ok.mean()), otsu_dark=float((sm < otsu(sm[ok]))[ok].mean()), prof=pr, cnt=cn, nets=Q))
    if i % 25 == 0: print(G, i, round(time.time() - t0), "s", flush=True); json.dump(res, open(f"{OUT}/test_gpu{G}.json", "w"))
json.dump(res, open(f"{OUT}/test_gpu{G}.json", "w")); np.savez_compressed(f"{OUT}/maps_gpu{G}.npz", **keep); print(G, "finished", len(res), flush=True)
