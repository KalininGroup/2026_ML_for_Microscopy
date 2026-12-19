"""Development helper: save what the agent sees (screenshots) plus the truth used only for practice scoring."""
import sys, json
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MLM3_Challenges"))
from mlm3 import gui_agent as g
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for gui in ["tem300", "tem200", "sem"]:
    for k in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
        b = g.Bench(gui, g.PLACEMENTS[k], True, "random", 9000 + 10 * list(g.GUIS).index(gui) + k, 1)
        Image.fromarray(b.screen.screenshot()).save(out / f"{gui}_{k}.png")
        (out / f"{gui}_{k}.json").write_text(json.dumps(g.gui_elements(b)))
        b.screen.double_click(700, g.PLACEMENTS[k][1] + 12); b.screen.wait(2)
        Image.fromarray(b.screen.screenshot()).save(out / f"{gui}_{k}_max.png")
        (out / f"{gui}_{k}_max.json").write_text(json.dumps(g.gui_elements(b)))
        b.close()
