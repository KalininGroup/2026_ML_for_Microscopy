"""Draw what the agent sees: every control it found, on a saved screenshot. Usage: draw_view.py in.png out.jpg [width]"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent as A


class Still:                                             # a saved screenshot in place of a live screen
    def __init__(self, img): self.img, self.size = img, (img.shape[1], img.shape[0])
    def screenshot(self): return self.img


img = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
found = A.parse_gui(Still(img), {"instrument": "SEM", "level": 1})
out = img.copy()
C = {"button": (255, 79, 46), "text_field": (40, 200, 255), "menu_item": (255, 205, 40), "title_bar": (170, 120, 255), "image": (90, 255, 140)}
for e in found:
    x0, y0, x1, y1 = [int(round(q)) for q in e["bbox"]]
    cv2.rectangle(out, (x0, y0), (min(x1, 1598), y1), C[e["type"]], 2)
if "SEM" in "".join(e["label"] for e in found):
    v = A.View(Still(img)); a = A.live_image(v)
    if a:
        for x, y, r in A.balls(v, a)[:12]:
            cv2.circle(out, (int(x), int(y)), int(r) + 5, (90, 255, 140), 2)
w = int(sys.argv[3]) if len(sys.argv) > 3 else 1600
Image.fromarray(out).resize((w, int(w * img.shape[0] / img.shape[1])), Image.LANCZOS).save(sys.argv[2], quality=84)
print(len(found), "controls", {t: sum(e["type"] == t for e in found) for t in C})
