"""Post-hoc: where is the reference carbide that the networks do not call carbide? High-dwell BSE only, all 12 regions. Prints numbers, saves no image."""
import glob, io, json, zipfile, numpy as np
from PIL import Image
from scipy import ndimage as ndi
f1 = lambda p: sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True)); z = zipfile.ZipFile(f1("hcci.zip")[0]); maps = [np.load(p) for p in f1("maps_gpu*.npz")]; R = [r for p in f1("test_gpu*.json") for r in json.load(open(p))]; out = []
crop = lambda a: a[(a.shape[0] - 1024) // 2:, (a.shape[1] - 1024) // 2:][:1024, :1024]; rd = lambda n: crop(np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB")))
for r in R:
    if r["det"] != "BSE" or r["dwell_cat"] != "high": continue
    i = r["id"]; g = ndi.gaussian_filter(rd(f"Images/{i}.png")[..., 0].astype(float), 1.5); M = np.all(rd(f"Masks/{i}_Mask.png") == (255, 0, 255), -1); m = next(q[str(i)] for q in maps if str(i) in q.files)
    P = np.asarray(Image.fromarray(m).resize((1024, 1024), Image.BILINEAR)) > 127; miss = M & ~P; extra = P & ~M; dp = ndi.distance_transform_edt(~P); dm = ndi.distance_transform_edt(~M); core = np.median(g[M & P]); mat = np.median(g[~M & ~P]); con = core - mat
    v = lambda k: float(((g[k] - mat) / con).mean()) if k.any() else None                        # 1 = looks like carbide, 0 = looks like matrix
    lab, n = ndi.label(M); ar = ndi.sum_labels(np.ones_like(g), lab, range(1, n + 1)); hit = ndi.mean(P, lab, range(1, n + 1)); whole = np.isin(lab, np.flatnonzero(hit < .1) + 1)
    row = dict(id=i, roi=r["roi"], sem=r["sem"], kv=r["kv"], contrast=float(con), ref=100 * float(M.mean()), net=100 * float(P.mean()), miss=100 * float(miss.mean()), extra=100 * float(extra.mean()), miss_rim4=100 * float((miss & (dp <= 4)).mean()), miss_far=100 * float((miss & (dp > 4)).mean()), miss_whole=100 * float((miss & whole).mean()), extra_rim4=100 * float((extra & (dm <= 4)).mean()), look_miss=v(miss), look_miss_rim=v(miss & (dp <= 4)), look_miss_far=v(miss & (dp > 4)), look_miss_whole=v(miss & whole), look_extra=v(extra), ref_matrixlike=100 * float((M & ((g - mat) / con < .5)).mean()), nonref_carbidelike=100 * float((~M & ((g - mat) / con > .5)).mean()), n_parts=int(n), n_whole=int((hit < .1).sum())); out.append(row)
json.dump(out, open("/kaggle/working/maskdiag.json", "w"))
for roi in sorted({r["roi"] for r in out}):
    q = [r for r in out if r["roi"] == roi]; print(roi.ljust(28), len(q), {k: round(float(np.median([x[k] for x in q if x[k] is not None])), 2) for k in q[0] if isinstance(q[0][k], float)})
print("DONE")
