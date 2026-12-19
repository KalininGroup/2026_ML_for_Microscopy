"""Practica: tabla de resultados para los documentos: tabla.py en|es <carpeta con result.json> ..."""
import json, os, sys
NAMES = {"sem": "SEM", "tem200": "TEM 200 kV", "tem300": "TEM 300 kV"}
es = sys.argv[1] == "es"
cells, seeds = {}, []
for d in sys.argv[2:]:
    r = json.load(open(os.path.join(d, "result.json")))
    seed = os.path.basename(os.path.normpath(d)).split("_")[1]
    seeds += [seed] * (seed not in seeds)
    for g, s in r["per_gui"].items():
        rows = [t for t in r["runs"] if t["gui"] == g and t["task"] != "parse_gui"]
        parse = [float(t["ok"]) for t in r["runs"] if t["gui"] == g and t["task"] == "parse_gui"]
        cells[r["level"], g, seed] = "%.3f (%d/%d)" % (s, sum(bool(t["ok"]) for t in rows), len(rows))
        print(d, g, "nivel", r["level"], "%.4f" % s, "parse", parse, [(t["layout_seed"], t["task"]) for t in rows if not t["ok"]], file=sys.stderr)
c = lambda s: s.replace(".", ",") if es else s
head = ["Nivel" if es else "Level", "Microscopio" if es else "Microscope"] + [("semilla " if es else "seed ") + s for s in seeds]
print("| " + " | ".join(head) + " |\n" + "|---" * len(head) + "|")
for lv in (1, 2):
    for g in NAMES:
        if any((lv, g, s) in cells for s in seeds):
            print("| %d | %s | " % (lv, NAMES[g]) + " | ".join(c(cells.get((lv, g, s), "-")) for s in seeds) + " |")
