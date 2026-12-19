# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""PROTOCOL-CONFIRMATION.md: trains U1 and the baseline on one specimen (10 kV) and evaluates on 5 and 20 kV images of the others."""
import csv
import os
import sys
from pathlib import Path

import numpy as np

os.environ["EXTRA"] = "0"
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates")]
import claude_code_r2 as base  # noqa: E402
import claude_code_u1 as u1  # noqa: E402
import extra_data  # noqa: E402
from harness import Dataset, VistaEntrenamiento  # noqa: E402

SALIDA = AQUI / "results" / "confirmacion"
SEMILLAS = (12345, 1, 2, 3)
SORTEOS = 20000


class Imagen:
    def __init__(self, img):
        self.image = img

    def request(self, _vista):
        return self


def medir():
    ds = Dataset(AQUI.parent / "repos/michack3-reliable-sem/data/processed")
    muestras = sorted({r["specimen"] for r in ds.regions})
    extra = extra_data.DatosExtra(set(muestras))
    nuevas = sorted((f for f in extra.filas(detector="BSE", dwell="low")
                     if f["sem"] == "Helios NanoLab" and f["voltage"] in (5000, 20000)), key=lambda f: int(f["id"]))
    assert len(nuevas) == 24, len(nuevas)
    imgs = {f["id"]: extra.cargar(f["id"], lado=1024) for f in nuevas}
    filas = []
    for semilla in SEMILLAS:
        base.SEMILLA = semilla
        for ent in muestras:
            vista = VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] == ent])
            for nombre, clase in (("u1", u1.Metodo), ("base", base.Metodo)):
                m = clase()
                m.fit(vista)
                for f in nuevas:
                    if f["sample"] == ent:
                        continue
                    img, mascara = imgs[f["id"]]
                    d = m.decidir(Imagen(img))
                    verdad = float(mascara.mean())
                    filas.append({"metodo": nombre, "semilla": semilla, "entrena": ent, "muestra": f["sample"],
                                  "id": f["id"], "kv": f["voltage"], "mag": f["mag"], "ataque": f["etching"],
                                  "verdad": verdad, "fraccion": d["fraction"], "riesgo": d["risk"],
                                  "error_pp": 100 * abs(d["fraction"] - verdad)})
            print(f"semilla {semilla}, entrena {ent}: listo", flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    with (SALIDA / "filas.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)


def probar(filas, metodo, clave):
    """One test: risk and error averaged over seeds; permutation within specimen and kV."""
    g = {}
    for f in filas:
        if f["metodo"] == metodo:
            g.setdefault((f["entrena"], f["id"]), []).append(f)
    rng = np.random.default_rng(0)
    obs, nulo, ganancias = [], np.zeros(SORTEOS), []
    for ent in sorted({k[0] for k in g}):
        ks = [k for k in sorted(g) if k[0] == ent]
        err = np.array([np.mean([float(x["error_pp"]) for x in g[k]]) for k in ks])
        r = np.array([np.mean([float(x[clave]) for x in g[k]]) for k in ks])
        estrato = [(g[k][0]["muestra"], str(g[k][0]["kv"])) for k in ks]
        o = err[np.argsort(r, kind="stable")[:8]].mean()
        mezcla = np.tile(r, (SORTEOS, 1))
        for s in sorted(set(estrato)):
            i = [j for j, e in enumerate(estrato) if e == s]
            mezcla[:, i] = rng.permuted(mezcla[:, i], axis=1)
        n = err[np.argsort(mezcla, axis=1, kind="stable")[:, :8]].mean(axis=1)
        obs.append(o); nulo += n; ganancias.append(n.mean() - o)
    nulo /= len(obs)
    return np.mean(obs), float(np.mean(ganancias)), float(np.mean(nulo <= np.mean(obs) + 1e-9)), ganancias


def informe():
    filas = list(csv.DictReader((SALIDA / "filas.csv").open()))
    for metodo in ("u1", "base"):
        err = np.mean([float(f["error_pp"]) for f in filas if f["metodo"] == metodo])
        print(f"\n== {metodo}: error medio en las imágenes nuevas {err:.2f} pp")
        for clave, nombre in (("riesgo", "duda del bosque"), ("fraccion", "proxy: fracción predicha")):
            obs, gan, p, por = probar(filas, metodo, clave)
            print(f"  {nombre:25s} aceptadas {obs:5.2f} pp | ganancia {gan:+.2f} | p={p:.3f} | por entrenamiento "
                  + " ".join(f"{x:+.2f}" for x in por))
        for kv in ("5000", "20000"):
            s = [f for f in filas if f["metodo"] == metodo and f["kv"] == kv]
            print(f"  {int(kv) // 1000:2d} kV: riesgo medio {np.mean([float(f['riesgo']) for f in s]):.3f}, error {np.mean([float(f['error_pp']) for f in s]):.2f}")


if __name__ == "__main__":
    if "--informe" not in sys.argv:
        medir()
    informe()
