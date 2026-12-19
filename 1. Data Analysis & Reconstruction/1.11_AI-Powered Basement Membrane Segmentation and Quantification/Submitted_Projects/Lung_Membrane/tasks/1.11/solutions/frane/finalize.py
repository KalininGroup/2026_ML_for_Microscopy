"""CPU step after the jobs: average the final models, measure every image, draw overlays, test on the SBF-SEM expert mask.
Threshold: best mean Dice of the cross-validated run named by --cv on the 9 TEM masks (not tuned on SBF-SEM).
Usage: python bm111/finalize.py --cv <cv run name> --out <dir>"""
import argparse, glob, logging; logging.disable(50)
import h5py; from common import *; from morph import measure; from final_io import stack
ap = argparse.ArgumentParser(); ap.add_argument("--cv"); ap.add_argument("--out"); a = ap.parse_args(); O = Path(a.out); (O / "masks").mkdir(parents=True, exist_ok=True); (O / "overlay").mkdir(exist_ok=True); (O / "prob").mkdir(exist_ok=True)
th = 0.5
if (B / f"cache/prob_{a.cv}.npz").exists():
    z = np.load(B / f"cache/prob_{a.cv}.npz"); D = []
    for i in IDS: g = load(i)[1]; p = cv2.resize(z[i].astype(np.float32), g.shape[::-1]); D.append([dice(p > t, g) for t in TS])
    th = float(TS[int(np.mean(D, 0).argmax())])
M = sorted(glob.glob(str(B / "cache/final_*"))); res = dict(threshold=th, models=[Path(m).name for m in M], images={}); print(res, flush=True)
for k, im, px in stack():
    F_ = [f for m in M if (f := Path(m) / f"{k}.npz").exists()]
    if not F_: continue
    P = np.mean([np.load(f)["p"].astype(np.float32) for f in F_], 0); np.savez_compressed(O / f"prob/{k}.npz", p=np.round(P * 255).astype(np.uint8), px=px); P = cv2.resize(P, im.shape[::-1]); m = remove_small_objects(P > th, max_size=int(0.4 * 1000 * 80 / px ** 2))
    s, br, G = measure(im, m, px, P); res["images"][k] = dict(px_nm=round(px, 3), **s, gap_list=G); print(k, {q: s.get(q) for q in ("length_um", "thick_median_nm", "measured_frac", "gaps", "continuity")}, flush=True)
    cv2.imwrite(str(O / f"masks/{k}.png"), m.astype(np.uint8) * 255); r = 1000 / im.shape[1]; v = np.repeat(im[..., None], 3, 2).copy(); v[m] = (0.4 * v[m] + 0.6 * np.array([40, 60, 255])).astype(np.uint8)
    for g in G: cv2.line(v, *[tuple(int(c) for c in g[e][::-1]) for e in "ab"], (0, 255, 255), max(2, int(4 / r)))
    cv2.imwrite(str(O / f"overlay/{k}.jpg"), cv2.resize(v, None, fx=r, fy=r, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
    if k == "SBF_0031":
        with h5py.File(glob.glob(str(R / "dl_nomad/SEM_nxs_files/*Basal*.nxs"))[0]) as h: g = h["entry1/measurement/event2/image1/image_2d/real"][()] > 0
        n = [min(x) for x in zip(g.shape, m.shape)]; res["sbf_external_test"] = dict(mask_shape=list(g.shape), image_shape=list(m.shape), mask_pct=round(100 * float(g.mean()), 2), **metrics(m[:n[0], :n[1]], g[:n[0], :n[1]], px)); print("SBF external test", res["sbf_external_test"], flush=True)
    json.dump(res, open(O / "final_measurements.json", "w"), indent=1)
