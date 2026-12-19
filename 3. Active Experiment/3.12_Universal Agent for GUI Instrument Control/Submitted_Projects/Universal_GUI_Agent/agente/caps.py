"""Herramienta de desarrollo: capturas de una GUI en varias disposiciones + verdad DOM (solo para practicar)."""
import sys, json
from pathlib import Path
from PIL import Image
from mlm3 import gui_agent as ga
import banco
import os; OFF=int(os.environ.get("OFF","0")); gui=sys.argv[1]; level=int(sys.argv[2]); seeds=[int(s) for s in sys.argv[3:]]
PR=ga.start_twins([gui]) if os.environ.get('START') else []
for i,s in enumerate(seeds):
    b=ga.Bench(gui, ga.PLACEMENTS[(i+OFF)%3], True, "random", s, level)
    c=ga.Checker(b); ga.prepare(c); b.screen.wait(2)
    n=f"caps/{gui}_L{level}_{s}"
    Image.fromarray(b.screen.screenshot()).save(n+".png")
    Path(n+".json").write_text(json.dumps(ga.gui_elements(b),ensure_ascii=False,indent=0),encoding="utf-8")
    b.screen.double_click(min(max(5,ga.PLACEMENTS[(i+OFF)%3][0])+400,1500), ga.PLACEMENTS[(i+OFF)%3][1]+14); b.screen.wait(1)
    Image.fromarray(b.screen.screenshot()).save(n+"_max.png")
    b.close(); print(n)
for q in PR: q.terminate()
