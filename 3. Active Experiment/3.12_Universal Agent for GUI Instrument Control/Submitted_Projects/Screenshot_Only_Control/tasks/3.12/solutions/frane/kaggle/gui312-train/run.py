"""3.12 detector: YOLO on screenshots of the twins' GUIs (outputs of the gui312-gen-* kernels), classes = what a control does. Both T4s."""
import collections, glob, json, os, random, shutil, subprocess, sys, time, zipfile
T0 = time.time(); W = "/kaggle/tmp/d"; OUT = "/kaggle/working"; os.makedirs(W, exist_ok=True); HOURS = float(os.environ.get("HOURS", 2.3))
subprocess.run("pip install -q ultralytics onnx onnxruntime onnxslim 2>&1 | tail -2; nvidia-smi -L", shell=True, check=True)
Z = sorted(glob.glob("/kaggle/input/**/shard*.zip", recursive=True)); print(Z)
raw = W + "/raw"; [zipfile.ZipFile(z).extractall(raw) for z in Z]; J = sorted(glob.glob(raw + "/*.json")); STATE = {"act:valve", "act:gvOpen", "act:coarse", "act:fine", "act:unfreeze"}
def near(a, b): return sum(abs(p - q) for p, q in zip(a, b)) < 8
def items(d):
    out = []
    for e in d["ids"]: out.append((e["id"] + (":on" if e["on"] and e["id"] in STATE else ""), e["bbox"], None))
    for e in d["elements"]:
        k = next((i for i, o in enumerate(out) if near(o[1], e["bbox"])), None)
        if k is None: out.append(("type:" + e["type"], e["bbox"], e))
        else: out[k] = (out[k][0], e["bbox"], e)
    return out
D = {j: json.load(open(j)) for j in J}; C = collections.Counter(c for d in D.values() for c, _, _ in items(d)); typ = collections.defaultdict(collections.Counter); voc = collections.defaultdict(collections.Counter)
keep = {c for c, n in C.items() if n >= 40 or (c.startswith(("type:", "menu:open")) and n >= 8)}; names = sorted(keep); ix = {c: i for i, c in enumerate(names)}; print(len(D), "screens", len(names), "classes; rare dropped:", len(C) - len(names))
for s in ("train", "val"): os.makedirs(f"{W}/{s}/images"); os.makedirs(f"{W}/{s}/labels")
from PIL import Image
for j, d in D.items():
    s = "val" if d["seed"] % 12 == 0 else "train"; n = os.path.basename(j)[:-5]; L = []
    for c, b, e in items(d):
        if c not in ix:
            if not e: continue
            c = "type:" + e["type"]
        k = c.removesuffix(":on")
        if e: typ[k][e["type"]] += 1; voc[k][e["label"]] += 1
        x0, y0, x1, y1 = b; L.append(f"{ix[c]} {(x0+x1)/3200:.5f} {(y0+y1)/2000:.5f} {(x1-x0)/1600:.5f} {(y1-y0)/1000:.5f}")
    open(f"{W}/{s}/labels/{n}.txt", "w").write("\n".join(L)); shutil.move(j[:-5] + ".jpg", f"{W}/{s}/images/{n}.jpg")
json.dump(dict(names=names, type={k: v.most_common(1)[0][0] for k, v in typ.items()}, vocab={k: dict(v.most_common(400 if k.startswith("type:") else 40)) for k, v in voc.items()}, count=dict(C)), open(OUT + "/meta.json", "w"))
json.dump(dict(path=W, train="train/images", val="val/images", names=dict(enumerate(names))), open(W + "/d.yaml", "w")); print("data", round(time.time() - T0), "s", flush=True)
import torch
from ultralytics import YOLO
m = YOLO("yolo11s.pt"); n = torch.cuda.device_count()
m.train(data=W + "/d.yaml", imgsz=1600, epochs=40, time=HOURS, batch=4 * max(n, 1), device=list(range(n)) if n > 1 else 0, project=OUT, name="y", mosaic=0, fliplr=0, flipud=0, scale=.08, translate=.04, erasing=0, hsv_h=.02, hsv_s=.4, hsv_v=.25, auto_augment=None, degrees=0, cos_lr=True, lr0=.01, warmup_epochs=1, workers=2, plots=False, val=True, cache=False, max_det=400)
best = OUT + "/y/weights/best.pt"; m = YOLO(best); r = m.val(data=W + "/d.yaml", imgsz=1600, batch=4, device=0, plots=False, max_det=400)
print("mAP50", round(float(r.box.map50), 4), "mAP50-95", round(float(r.box.map), 4)); A = {names[int(c)]: round(float(a), 3) for c, a in zip(r.box.ap_class_index, r.box.ap50)}; json.dump(dict(map50=float(r.box.map50), map=float(r.box.map), ap50=A, screens=len(D)), open(OUT + "/val.json", "w"), indent=0)
print("weakest", sorted(A.items(), key=lambda t: t[1])[:40]); p = m.export(format="onnx", imgsz=[1024, 1600], simplify=True, opset=17); shutil.copy(p, OUT + "/gui.onnx"); print("ALL DONE", round(time.time() - T0), "s")
