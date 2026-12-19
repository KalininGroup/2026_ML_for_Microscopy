"""Development helper: scroll the side panel and page to see where the remaining controls are."""
import sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MLM3_Challenges"))
from mlm3 import gui_agent as g
out = Path("runs/scroll"); out.mkdir(parents=True, exist_ok=True)
for gui, seed, px in [("tem300", 9000, 150), ("tem200", 9011, 1450), ("sem", 9021, 1450)]:
    b = g.Bench(gui, g.PLACEMENTS[0], True, "random", seed, 1); s = b.screen
    c = g.Checker(b); g.prepare(c); s.wait(3)
    s.double_click(700, 32); s.wait(1.5)
    Image.fromarray(s.screenshot()).save(out / f"{gui}_a.png")
    s.scroll(px, 500, dy=800); s.wait(1); Image.fromarray(s.screenshot()).save(out / f"{gui}_b.png")
    s.scroll(px, 500, dy=3000); s.wait(1); Image.fromarray(s.screenshot()).save(out / f"{gui}_c.png")
    m0 = c.mag(); s.scroll(700, 500, dy=-100); s.wait(1.5); print(gui, "wheel over image: mag", m0, "->", c.mag())
    b.close()
