"""TileBac: load test images + COCO masks, run pretrained 640-YOLOv11-ULDM, report pixel IoU per class.
Usage: python tilebac_infer.py <test_dir_with__annotations.coco.json> <model.pt> [n_images]"""
import sys, time, json, os, numpy as np, torch
from pycocotools.coco import COCO
from ultralytics import YOLO
from PIL import Image
d, w = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1
coco = COCO(os.path.join(d, "_annotations.coco.json"))
cats = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
print("coco categories", cats, "images", len(coco.imgs), "annotations", len(coco.anns))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = YOLO(w); print("model task", model.task, "names", model.names, "device", dev)
inter = {}; union = {}; t0 = time.time(); npred = 0
for k, iid in enumerate(sorted(coco.imgs)[:n]):
    im = coco.imgs[iid]; path = os.path.join(d, im["file_name"])
    H, W = im["height"], im["width"]
    gt = {}
    for a in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
        nm = cats[a["category_id"]]; gt[nm] = gt.get(nm, np.zeros((H, W), bool)) | coco.annToMask(a).astype(bool)
    r = model.predict(path, imgsz=640, device=dev, verbose=False, retina_masks=True)[0]
    pr = {}
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            nm = model.names[int(c)]; pr[nm] = pr.get(nm, np.zeros((H, W), bool)) | (m > 0.5); npred += 1
    if k == 0:
        print("first image", im["file_name"][:60], (H, W), "gt classes", {a: int(b.sum()) for a, b in gt.items()}, "pred classes", {a: int(b.sum()) for a, b in pr.items()})
        ov = np.array(Image.open(path).convert("RGB")); 
        for nm, col in (("IM", (255, 0, 0)), ("OM", (0, 255, 0))):
            if nm in pr: ov[pr[nm]] = (0.5 * ov[pr[nm]] + 0.5 * np.array(col)).astype(np.uint8)
        Image.fromarray(ov).save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tilebac_pred_overlay.png"))
    z = np.zeros((H, W), bool)
    gt["OM_ring(GT OM minus IM)"] = gt.get("OM", z) & ~gt.get("IM", z); pr["OM_ring(GT OM minus IM)"] = pr.get("OM", z)
    gt["OM_enclosed(pred IM|OM)"] = gt.get("OM", z); pr["OM_enclosed(pred IM|OM)"] = pr.get("OM", z) | pr.get("IM", z)
    for nm in set(gt) | set(pr):
        g = gt.get(nm, np.zeros((H, W), bool)); p = pr.get(nm, np.zeros((H, W), bool))
        inter[nm] = inter.get(nm, 0) + int((g & p).sum()); union[nm] = union.get(nm, 0) + int((g | p).sum())
print("images", min(n, len(coco.imgs)), "pred_instances", npred, "wall_s", round(time.time() - t0, 2))
for nm in sorted(union): print(f"pixel IoU {nm}: {inter[nm] / max(union[nm], 1):.3f}")
