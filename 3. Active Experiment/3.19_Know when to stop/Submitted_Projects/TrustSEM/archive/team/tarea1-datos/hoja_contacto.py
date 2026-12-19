"""Tarea 1: hoja de contacto por región + comprobaciones de calidad.
Uso:  python hoja_contacto.py --datos RUTA/processed --salida salida_t1
Necesita: numpy, matplotlib. Crea un PNG por región y `resumen_regiones.csv`.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VISTAS = ["bse_low", "bse_high", "se_low", "se_high"]


def contraste(a):  # rango entre percentiles 1 y 99
    return float(np.percentile(a, 99) - np.percentile(a, 1))


def ruido(a):  # estimación simple: mediana de |diferencia entre vecinos| / sqrt(2)
    d = np.abs(np.diff(a.astype(np.float32), axis=1))
    return float(np.median(d) / np.sqrt(2))


def mejor_desplazamiento(a, b, rango=5):
    """Desplazamiento (dy,dx) que maximiza |correlación| entre a y b. (0,0) = alineadas."""
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    mejor = (0, 0, -1.0)
    c = 64  # recorte para que los desplazamientos no metan bordes
    A = a[c:-c, c:-c]
    for dy in range(-rango, rango + 1):
        for dx in range(-rango, rango + 1):
            B = b[c + dy:b.shape[0] - c + dy, c + dx:b.shape[1] - c + dx]
            r = abs(float(np.mean(A * B)))
            if r > mejor[2]:
                mejor = (dy, dx, r)
    return mejor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datos", required=True, help="carpeta processed (con index.json, images/, labels/)")
    p.add_argument("--salida", default="salida_t1")
    a = p.parse_args()
    d, out = Path(a.datos), Path(a.salida)
    out.mkdir(exist_ok=True, parents=True)
    idx = json.loads((d / "index.json").read_text())
    filas = []
    for reg in idx["regions"]:
        roi = reg["roi"]
        im = {v: np.load(d / "images" / f"{roi}__{v}.npy") for v in VISTAS}
        lab = np.load(d / "labels" / f"{roi}.npy").astype(bool)
        fig, ax = plt.subplots(1, 6, figsize=(24, 4.4))
        for i, v in enumerate(VISTAS):
            ax[i].imshow(im[v], cmap="gray"); ax[i].set_title(f"{v}  (contraste {contraste(im[v]):.0f})")
        ax[4].imshow(lab, cmap="gray"); ax[4].set_title(f"máscara de carburo: {100*lab.mean():.1f} %")
        ov = np.stack([im["bse_high"]] * 3, -1).astype(np.float32) / 255
        ov[lab] = 0.5 * ov[lab] + 0.5 * np.array([1, 0, 1]); ax[5].imshow(ov); ax[5].set_title("BSE alta + máscara")
        for x in ax: x.axis("off")
        fig.suptitle(f"{roi}  ({reg['specimen']})"); fig.tight_layout()
        fig.savefig(out / f"{roi}.png", dpi=70); plt.close(fig)
        dy, dx, r = mejor_desplazamiento(im["bse_low"].astype(np.float32), im["se_low"].astype(np.float32))
        fila = {"roi": roi, "specimen": reg["specimen"], "fraccion_real_pct": round(100 * lab.mean(), 2),
                "desplazamiento_bse_se(dy,dx)": f"({dy},{dx})", "correl_bse_se": round(r, 3)}
        for v in VISTAS:
            fila[f"contraste_{v}"] = round(contraste(im[v]), 1); fila[f"ruido_{v}"] = round(ruido(im[v]), 2)
        filas.append(fila)
    with open(out / "resumen_regiones.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print("listo:", out)


if __name__ == "__main__":
    main()
