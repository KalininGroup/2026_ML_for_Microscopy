# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""PROTOCOL-AUTONOMY.md (D1): confirms or not the U-Net per-object entropy on the 24 new 5 and 20 kV images."""
import csv, os, sys
from pathlib import Path
os.environ["EXTRA"] = "0"
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
import confirmation as c
import extra_data
import unet_u1 as u
import unet_risk_r1 as d1
from harness import Dataset, VistaEntrenamiento
SALIDA = AQUI / "results" / "confirmacion_d1"

def medir():
    ds = Dataset(AQUI.parent / "repos/michack3-reliable-sem/data/processed")
    muestras = sorted({r["specimen"] for r in ds.regions})
    extra = extra_data.DatosExtra(set(muestras))
    nuevas = sorted((f for f in extra.filas(detector="BSE", dwell="low") if f["sem"] == "Helios NanoLab" and f["voltage"] in (5000, 20000)), key=lambda f: int(f["id"]))
    assert len(nuevas) == 24, len(nuevas)
    imgs = {f["id"]: extra.cargar(f["id"], lado=1024) for f in nuevas}
    filas = []
    SALIDA.mkdir(parents=True, exist_ok=True)
    for semilla in c.SEMILLAS:
        u.SEMILLA = semilla
        for ent in muestras:
            m = d1.Metodo(); m.fit(VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] == ent]))
            for f in nuevas:
                if f["sample"] == ent: continue
                img, mascara = imgs[f["id"]]
                d = m.decidir(c.Imagen(img)); verdad = float(mascara.mean())
                filas.append({"metodo": "d1", "semilla": semilla, "entrena": ent, "muestra": f["sample"], "id": f["id"], "kv": f["voltage"], "mag": f["mag"],
                              "ataque": f["etching"], "verdad": verdad, "fraccion": d["fraction"], "riesgo": d["risk"], "error_pp": 100 * abs(d["fraction"] - verdad)})
            print(f"semilla {semilla}, entrena {ent}: listo", flush=True)
            with (SALIDA / "filas.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)

def informe():
    import numpy as np
    filas = list(csv.DictReader((SALIDA / "filas.csv").open()))
    print(f"error medio en las imágenes nuevas: {np.mean([float(f['error_pp']) for f in filas]):.2f} pp")
    for clave, nombre in (("riesgo", "entropía por objeto"), ("fraccion", "proxy: fracción predicha")):
        obs, gan, p, por = c.probar(filas, "d1", clave)
        print(f"  {nombre:26s} aceptadas {obs:5.2f} pp | ganancia {gan:+.2f} | p={p:.3f} | por entrenamiento " + " ".join(f"{x:+.2f}" for x in por))

if __name__ == "__main__":
    if "--informe" not in sys.argv: medir()
    informe()
