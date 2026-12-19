import glob, json, time, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "agent")
from eyes import *
for f in sorted(glob.glob("runs/screens/*_max.png")):
    im = np.asarray(Image.open(f).convert("RGB")); tr = [t for t in json.load(open(f[:-3] + "json")) if t["type"] in ("button", "text_field") and t["bbox"][1] > 54 and t["bbox"][3] < 998]
    t0 = time.time(); bs = boxes(im); t1 = time.time(); tx = read_text(im); t2 = time.time()
    hit = [any(iou(t["bbox"], b) > .5 for b in bs) for t in tr]
    print(f[13:], "boxes", len(bs), "found", sum(hit), "/", len(tr), "%.1fs ocr %.1fs" % (t1 - t0, t2 - t1), "missed:", [t["label"] for t, h in zip(tr, hit) if not h][:14])
    if "tem200_1" in f or "tem300_0" in f: print("   ", [i.text for i in tx][:70])
