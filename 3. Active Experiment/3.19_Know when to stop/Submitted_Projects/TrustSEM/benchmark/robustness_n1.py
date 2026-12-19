# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""DESCRIPTIVE: N1 (Fable, frozen constants) against ALL the BSE images of the held-out specimen. Tunes nothing.
Same 12 fields under other conditions: it is not an independent test. Usage: python benchmark/robustness_n1.py -> results/robustez_n1/filas.csv"""
import csv, os, sys
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
os.environ["EXTRA"] = "0"
import raiz_n1_fable as n1
import extra_data, harness
ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
salida = AQUI / "results/robustez_n1"; salida.mkdir(parents=True, exist_ok=True)
campos = ["specimen","id","sem","voltage","mag","dwell","etching","kind","truth","pred","fallback","error_pp","signed_pp"]
with (salida / "filas.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=campos); w.writeheader()
    for ret in sorted({r["specimen"] for r in ds.regions}):
        m = n1.Metodo(); m.fit(harness.VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] != ret]))
        extra = extra_data.DatosExtra({ret}); filas = extra.filas(detector="BSE")
        for k, f in enumerate(filas, 1):
            try: img, mascara = extra.cargar(f["id"], lado=1024)
            except FileNotFoundError: continue
            mk, info = n1.segmentar(img, m.oscuro)
            fb = mk is None; pred = m.media if fb else float(mk.mean()); v = float(mascara.mean())
            w.writerow({"specimen": ret, "id": f["id"], "sem": f["sem"], "voltage": f["voltage"]//1000, "mag": f["mag"], "dwell": f["dwell"],
                        "etching": f["etching"], "kind": f["kind"], "truth": round(v,5), "pred": round(pred,5), "fallback": int(fb),
                        "error_pp": round(100*abs(pred-v),3), "signed_pp": round(100*(pred-v),3)})
            fh.flush()
print("listo")
