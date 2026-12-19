"""Development helper: open each panel in one layout and report which controls the agent finds."""
import sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, "MLM3_Challenges"); sys.path.insert(0, "agent")
from mlm3 import gui_agent as g
import agent as A
out = Path("runs/panels"); out.mkdir(parents=True, exist_ok=True)
gui, seed, level = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1
b = g.Bench(gui, g.PLACEMENTS[0], True, "random", seed, level); c = g.Checker(b); g.prepare(c)
h = A.Hands(b.screen, {"instrument": b.kind, "level": level})
F = {"mag": A.tem_mag, "focus": A.tem_focus, "illum": A.tem_beam, "beam": A.tem_valve, "camera": A.tem_acquire, "stage": A.stage_fields} if b.kind == "TEM" else {
    "mag": lambda v: A.field(v, ("Mag",)), "focus": lambda v: A.field(v, ("mm", "WD mm")), "stage": A.stage_fields, "gun": lambda v: v.find("Open", "Valve Open"), "scan": lambda v: v.find("Photo", "Capture", "Grab", "Acquire"), "auto": lambda v: v.find("AF", "Auto focus")}
for k, f in F.items():
    try:
        v = h.open_panel(k); Image.fromarray(v.img).save(out / f"{gui}_{seed}_{level}_{k}.png"); print(k, "->", f(v))
    except Exception as e:
        print(k, "ERR", e)
b.close()
