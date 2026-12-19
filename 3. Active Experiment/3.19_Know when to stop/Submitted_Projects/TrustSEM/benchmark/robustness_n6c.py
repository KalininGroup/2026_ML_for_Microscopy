# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""DESCRIPTIVE: N6c (MiMo, MODE=fase_mixpg) against ALL the BSE images of the held-out specimen. Tunes nothing; same 12 fields."""
import csv, os, sys
from pathlib import Path
os.environ["EXTRA"] = "0"; os.environ.setdefault("MODE", "fase_mixpg"); os.environ.setdefault("SEED", "12345")
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
import adapt_mimo as a, confirmation as c, extra_data, harness
ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
salida = AQUI / "results/robustez_n6c"; salida.mkdir(parents=True, exist_ok=True)
campos = ["specimen","id","voltage","mag","dwell","etching","kind","truth","pred","error_pp","signed_pp"]
with (salida / "filas.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=campos); w.writeheader()
    for ret in sorted({r["specimen"] for r in ds.regions}):
        m = a.Metodo(); m.fit(harness.VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] != ret]))
        ex = extra_data.DatosExtra({ret})
        for k, f in enumerate(ex.filas(detector="BSE"), 1):
            try: img, mk = ex.cargar(f["id"], lado=1024)
            except FileNotFoundError: continue
            d = m.decidir(c.Imagen(img)); v = float(mk.mean())
            w.writerow({"specimen": ret, "id": f["id"], "voltage": f["voltage"]//1000, "mag": f["mag"], "dwell": f["dwell"], "etching": f["etching"], "kind": f["kind"],
                        "truth": round(v,5), "pred": round(d["fraction"],5), "error_pp": round(100*abs(d["fraction"]-v),3), "signed_pp": round(100*(d["fraction"]-v),3)})
            fh.flush()
            if k % 30 == 0: print(ret, k, flush=True)
print("listo")
