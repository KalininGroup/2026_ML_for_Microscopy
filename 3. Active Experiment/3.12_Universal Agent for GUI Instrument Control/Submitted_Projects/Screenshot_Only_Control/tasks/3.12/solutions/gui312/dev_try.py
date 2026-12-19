"""Dev only: open a GUI on the bench (practice seed) and run a snippet of Screen actions from a file, saving shots."""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from PIL import Image
from mlm3 import gui_agent as ga
ga.GUIS["tem300"].update(port=7526, link=8779, wb=8782)
gui, lseed, level, snippet = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
px, py = (int(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "40,20").split(","))
b = ga.Bench(gui, (px, py), True, "random", lseed, level)
chk = ga.Checker(b); ga.prepare(chk)
S = b.screen
OUT = "../gui312/dev/"
n = [0]
def shot(name):
    Image.fromarray(S.screenshot()).save(OUT + name + ".png"); print("shot", name)
def truth(name):
    json.dump(ga.gui_elements(b), open(OUT + name + ".json", "w"), indent=0)
exec(open(snippet).read())
b.close()
