# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""DESCRIPTIVE: the frozen method B against ALL the BSE images of the held-out specimen in the full dataset
(other voltages, microscopes, magnifications). Trains on the 2 training specimens (10 kV crops) and measures on the third.
Tunes nothing. The images are the SAME 12 fields under other conditions: it is not an independent test.
Usage: python benchmark/robustness.py  ->  results/robustez/filas.csv"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
os.environ["EXTRA"] = "0"
import claude_code_r2 as b
import extra_data
import harness

ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
salida = AQUI / "results/robustez"; salida.mkdir(parents=True, exist_ok=True)
campos = ["specimen", "id", "sem", "voltage", "mag", "dwell", "etching", "kind", "truth", "pred", "error_pp"]
with (salida / "filas.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=campos); w.writeheader()
    for retenida in sorted({r["specimen"] for r in ds.regions}):
        b.VISTA = "bse_low"
        m = b.Metodo(); m.fit(harness.VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] != retenida]))
        extra = extra_data.DatosExtra({retenida})
        filas = extra.filas(detector="BSE")
        for n, f in enumerate(filas, 1):
            try:
                img, mascara = extra.cargar(f["id"], lado=1024)
            except FileNotFoundError:   # 3 images listed in the metadata are not in the dataset
                print("falta la imagen", f["id"], flush=True); continue
            x = b._rasgos(b.normalize(img)).reshape(-1, 14)
            idx = np.random.default_rng(b.SEMILLA + 1).choice(len(x), size=min(b.SUBMUESTRA_PREDICCION, len(x)), replace=False)
            pred = float(np.mean(m.bosque.predict_proba(x[idx])[:, m.pos] > 0.5)); verdad = float(mascara.mean())
            w.writerow({"specimen": retenida, "id": f["id"], "sem": f["sem"], "voltage": f["voltage"] // 1000, "mag": f["mag"], "dwell": f["dwell"],
                        "etching": f["etching"], "kind": f["kind"], "truth": round(verdad, 5), "pred": round(pred, 5), "error_pp": round(100 * abs(pred - verdad), 3)})
            fh.flush()
            if n % 20 == 0: print(retenida, n, "de", len(filas), flush=True)
print("listo")
