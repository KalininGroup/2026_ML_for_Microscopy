"""Practica: ver.py <carpeta con result.json> ... : una linea por tarea."""
import json, sys, time, os
for f in sys.argv[1:]:
    f = os.path.join(f, "result.json"); r = json.load(open(f)); print(f, time.ctime(os.path.getmtime(f)), "nivel", r["level"], r["per_gui"])
    for t in r["runs"]:
        print("  ", t["layout_seed"], t["task"], t["arg"] if t["task"] != "run_api_sequence" else "", "->", t["ok"], "|", t["note"][:110], "|", (t["error"] or "")[:160], "%.0fs" % t["seconds"])
