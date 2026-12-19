# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""PROTOCOL-DISPERSION.md: confirms (or not) the between-tree dispersion on the 24 new 5 and 20 kV images."""
import csv
import os
import sys
from pathlib import Path

os.environ["EXTRA"] = "0"
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
import confirmation as c  # noqa: E402  (reuses the image loading and the permutation test)
import extra_data  # noqa: E402
import mimo2_s9_sem as s9  # noqa: E402
from harness import Dataset, VistaEntrenamiento  # noqa: E402

SALIDA = AQUI / "results" / "confirmacion_s9"


def medir():
    ds = Dataset(AQUI.parent / "repos/michack3-reliable-sem/data/processed")
    muestras = sorted({r["specimen"] for r in ds.regions})
    extra = extra_data.DatosExtra(set(muestras))
    nuevas = sorted((f for f in extra.filas(detector="BSE", dwell="low")
                     if f["sem"] == "Helios NanoLab" and f["voltage"] in (5000, 20000)), key=lambda f: int(f["id"]))
    assert len(nuevas) == 24, len(nuevas)
    imgs = {f["id"]: extra.cargar(f["id"], lado=1024) for f in nuevas}
    filas = []
    for semilla in c.SEMILLAS:
        s9.SEMILLA = semilla
        for ent in muestras:
            m = s9.Metodo(); m.fit(VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] == ent]))
            for f in nuevas:
                if f["sample"] == ent:
                    continue
                img, mascara = imgs[f["id"]]
                d = m.decidir(c.Imagen(img)); verdad = float(mascara.mean())
                filas.append({"metodo": "s9", "semilla": semilla, "entrena": ent, "muestra": f["sample"], "id": f["id"], "kv": f["voltage"],
                              "mag": f["mag"], "ataque": f["etching"], "verdad": verdad, "fraccion": d["fraction"], "riesgo": d["risk"],
                              "error_pp": 100 * abs(d["fraction"] - verdad)})
            print(f"semilla {semilla}, entrena {ent}: listo", flush=True)
            SALIDA.mkdir(parents=True, exist_ok=True)
            with (SALIDA / "filas.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)


def informe():
    filas = list(csv.DictReader((SALIDA / "filas.csv").open()))
    import numpy as np
    print(f"error medio en las imágenes nuevas: {np.mean([float(f['error_pp']) for f in filas]):.2f} pp")
    for clave, nombre in (("riesgo", "dispersión entre árboles"), ("fraccion", "proxy: fracción predicha")):
        obs, gan, p, por = c.probar(filas, "s9", clave)
        print(f"  {nombre:26s} aceptadas {obs:5.2f} pp | ganancia {gan:+.2f} | p={p:.3f} | por entrenamiento " + " ".join(f"{x:+.2f}" for x in por))


if __name__ == "__main__":
    if "--informe" not in sys.argv:
        medir()
    informe()
