"""Dev only: practice layouts (never the test seed). Save start screenshot+truth (parse training data), then maximise
and scroll the control column, recording every control's visible label and accessible name (vocabulary)."""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from PIL import Image
from mlm3 import gui_agent as ga
ga.GUIS["tem300"].update(port=7526, link=8779, wb=8782)
OUT = "../gui312/data/"
os.makedirs(OUT, exist_ok=True)
gui, seeds, level = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], int(sys.argv[3])
PL = ga.PLACEMENTS
for i, sd in enumerate(seeds):
    pl = PL[i % 3]
    b = ga.Bench(gui, pl, True, "random", sd, level)
    chk = ga.Checker(b); ga.prepare(chk); S = b.screen
    S.wait(5)
    tag = "%s_s%d_L%d" % (gui, sd, level)
    Image.fromarray(S.screenshot()).save(OUT + tag + "_start.png")
    T = ga.gui_elements(b); json.dump(T, open(OUT + tag + "_start.json", "w"))
    bar = [e for e in T if e["type"] == "title_bar" and e["label"].endswith(("kV)", "twin"))][0]["bbox"]
    S.double_click(800, (bar[1] + bar[3]) / 2); S.wait(1.5)
    allv = []
    for k in range(8):
        T = ga.gui_elements(b)
        Image.fromarray(S.screenshot()).save(OUT + tag + "_max%d.png" % k); json.dump(T, open(OUT + tag + "_max%d.json" % k, "w"))
        allv += T
        btn = [e for e in T if e["type"] == "button" and e["bbox"][1] > 120]
        # scroll over the leftmost-or-rightmost column of buttons (dev: placed by truth)
        xs = sorted(((e["bbox"][0] + e["bbox"][2]) / 2, (e["bbox"][1] + e["bbox"][3]) / 2) for e in btn)
        col = [p for p in xs if p[0] < 400] or [p for p in xs if p[0] > 1200]
        if not col:
            break
        prev = json.dumps(T)
        S.scroll(col[len(col) // 2][0], col[len(col) // 2][1], dy=500); S.wait(0.8)
        if json.dumps(ga.gui_elements(b)) == prev:
            break
    voc = sorted({(e["type"], e["label"], e["name"]) for e in allv})
    json.dump(voc, open(OUT + tag + "_vocab.json", "w"), indent=0)
    b.close(); print(tag, len(voc), flush=True)
