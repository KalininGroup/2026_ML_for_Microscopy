"""Dev only (never inside the agent): open one GUI on the bench, save the screenshot and the DOM truth
(gui_elements, which the README offers for practice and training data). Practice seeds only, never 2026."""
import json, os, sys
sys.path.insert(0, os.getcwd())
from PIL import Image
from mlm3 import gui_agent as ga
ga.GUIS["tem300"].update(port=7526, link=8779, wb=8782)

def main(gui, lseed, level=1, px=40, py=20, out="../gui312/dev"):
    b = ga.Bench(gui, (px, py), True, "random", lseed, level)
    chk = ga.Checker(b); ga.prepare(chk)
    b.screen.wait(2)
    tag = "%s_s%d_L%d_%d_%d" % (gui, lseed, level, px, py)
    Image.fromarray(b.screen.screenshot()).save(f"{out}/{tag}.png")
    json.dump(ga.gui_elements(b), open(f"{out}/{tag}.json", "w"), indent=0)
    b.close()
    print(tag)

if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]) if len(a) > 2 else 1, int(a[3]) if len(a) > 3 else 40, int(a[4]) if len(a) > 4 else 20)
