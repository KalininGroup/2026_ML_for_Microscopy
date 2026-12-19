#!/usr/bin/env python3
"""Tarea 2 — Evaluación y gráficos (versión de SaulCr0c0).

Genera, a partir de los CSV ya calculados del banco INTERNO (no entrena nada):
  - error_vs_coste.png       gráfico error–coste–cobertura
  - error_por_especimen.png  barras del error por espécimen
  - tabla_por_especimen.csv  error por espécimen, macro_promedio y cobertura
  - casos.md                 cuándo ayudó la foto cara y errores "con confianza"

Uso:
  python grafico.py [--resultados DIR] [--salida DIR]
  (por defecto lee ../../team/tarea2-evaluacion/results y escribe ./salida_t2)

Qué cambié respecto de archive/team/tarea2-evaluacion/grafico.py:
  1. Nombres legibles en las figuras (diccionario NOMBRES); el nombre del archivo
     original se conserva en la tabla para poder comprobar los números.
  2. La cobertura (columna accept) entra en el gráfico: el tamaño del marcador es
     proporcional a la cobertura y los métodos que se abstienen muestran también
     el error SOLO sobre las medidas que aceptaron (puede ser muy distinto).
  3. Arreglo del coste de la curva "mejoras al azar": antes sumaba las primeras k
     diferencias de coste; ahora usa realmente las regiones sorteadas en cada semilla.
  4. En casos.md, "errores con confianza": antes eran las 3 de riesgo más bajo (que
     eran aciertos); ahora son las de riesgo por debajo de la mediana con mayor error.
  5. Figuras a dpi=200 y tamaño apto para PDF, rejilla, ejes con unidades y nota de
     que es el banco interno ("entrena con 1 espécimen; NO es la evaluación final").
  6. Las rutas por defecto se calculan desde la ubicación del script, así que se
     puede ejecutar desde cualquier carpeta.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Etiqueta legible -> se usa en las figuras. El nombre del CSV queda en la tabla.
NOMBRES = {
    "A_otsu_riesgo": "A · umbral de Otsu + riesgo",
    "B_vista_baja": "B · bosque, BSE barata",
    "B_vista_alta": "B · bosque, BSE cara",
    "C_contraccion": "C · contracción a la media",
    "D_riesgo_ridge": "D · riesgo con regresión ridge",
    "E_mezcla_con_puerta": "E · mezcla de vistas con puerta",
}
COLORES = {
    "A_otsu_riesgo": "#0072B2",
    "B_vista_baja": "#D55E00",
    "B_vista_alta": "#E69F00",
    "C_contraccion": "#009E73",
    "D_riesgo_ridge": "#CC79A7",
    "E_mezcla_con_puerta": "#56B4E9",
}
NOTA_BANCO = "Banco INTERNO: entrena con 1 espécimen; NO es la evaluación final."

RAIZ = Path(__file__).resolve().parents[3]
DEF_RESULTADOS = RAIZ / "archive/team" / "tarea2-evaluacion" / "results"
DEF_SALIDA = Path(__file__).resolve().parent / "salida_t2"


def num(x, dec=1):
    """Número con coma decimal, como en el resto de la documentación del equipo."""
    return f"{x:.{dec}f}".replace(".", ",")


def leer(p):
    """En el banco interno cada región aparece 2 veces (se evalúa con 2 pliegues de
    entrenamiento distintos). La clave es roi#n (n-ésima aparición), el mismo orden
    en todos los archivos."""
    vistos, out = {}, {}
    with open(p) as f:
        for r in csv.DictReader(f):
            vistos[r["roi"]] = vistos.get(r["roi"], 0) + 1
            out[f'{r["roi"]}#{vistos[r["roi"]]}'] = r
    return out


def resumen(filas):
    """Devuelve (error sobre todas las medidas, error solo sobre las aceptadas,
    cobertura). Ojo: los números que cita el equipo son sobre TODAS las medidas;
    si un método se abstiene, el error sobre lo que acepta puede ser muy distinto."""
    err = float(np.mean([float(r["error_pp"]) for r in filas]))
    aceptadas = [r for r in filas if r["accept"] == "True"]
    cobertura = len(aceptadas) / len(filas)
    err_aceptadas = (
        float(np.mean([float(r["error_pp"]) for r in aceptadas])) if aceptadas else float("nan")
    )
    return err, err_aceptadas, cobertura


def mejoras_al_azar(e_baja, c_baja, e_alta, c_alta, semillas=20):
    """Simula pagar la foto cara en k regiones elegidas al azar (semillas 0..19).
    Devuelve (coste medio por región, error medio, desviación típica)."""
    n = len(e_baja)
    costes, medias, sds = [], [], []
    for k in range(n + 1):
        errores, costes_k = [], []
        for s in range(semillas):
            rng = np.random.default_rng(s)
            sel = rng.permutation(n)[:k]
            e, c = e_baja.copy(), c_baja.copy()
            e[sel], c[sel] = e_alta[sel], c_alta[sel]
            errores.append(float(e.mean()))
            costes_k.append(float(c.mean()))
        costes.append(float(np.mean(costes_k)))
        medias.append(float(np.mean(errores)))
        sds.append(float(np.std(errores)))
    return np.array(costes), np.array(medias), np.array(sds)


def figura_error_coste(cands, ctrl, ruta):
    """Gráfico error–coste–cobertura: x = coste, y = error, tamaño = cobertura."""
    baja, alta = cands["B_vista_baja"], cands["B_vista_alta"]
    claves = sorted(baja)
    e_b = np.array([float(baja[r]["error_pp"]) for r in claves])
    c_b = np.array([float(baja[r]["cost"]) for r in claves])
    e_a = np.array([float(alta[r]["error_pp"]) for r in claves])
    c_a = np.array([float(alta[r]["cost"]) for r in claves])
    costes, medias, sds = mejoras_al_azar(e_b, c_b, e_a, c_a)

    etiquetas = []
    for nombre, c in cands.items():
        err, err_acc, cob = resumen(list(c.values()))
        etiquetas.append((nombre, err, err_acc, cob))

    # Banda vertical: donde se juega la decisión (errores de todos los métodos).
    y0 = min(e for _, e, _, _ in etiquetas) - 1.8
    y1 = max(e for _, e, _, _ in etiquetas) + 1.8

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.set_xscale("log")
    ax.set_ylim(y0, y1)
    ax.grid(True, which="both", ls=":", alpha=0.3)

    ax.plot(
        costes, medias, "-", color="0.35", lw=1.8,
        label="mejorar k regiones al azar con la foto cara (media ± 1 dp, 20 semillas)",
    )
    ax.fill_between(costes, medias - sds, medias + sds, color="0.6", alpha=0.3, label="_nolegend_")
    for k in (6, 12, 18):
        ax.annotate(f"k={k}", (costes[k], medias[k]), textcoords="offset points",
                    xytext=(0, -14), fontsize=8, color="0.35", ha="center")
    ax.axhline(ctrl["training_mean"], ls="--", color="black", lw=1.2,
               label=f"media de entrenamiento (control, {num(ctrl['training_mean'], 2)} pp)")

    # Desplazamientos para que las etiquetas no se pisen (hay 3 puntos en x ~ 1e7).
    despl = {
        "A_otsu_riesgo": (12, 16), "B_vista_baja": (12, -30), "B_vista_alta": (12, 10),
        "C_contraccion": (12, 10), "D_riesgo_ridge": (12, 10), "E_mezcla_con_puerta": (12, -46),
    }
    for nombre, err, err_acc, cob in etiquetas:
        filas = list(cands[nombre].values())
        coste = float(np.mean([float(r["cost"]) for r in filas]))
        # Tamaño proporcional a la cobertura: 0 % -> 70, 100 % -> 330.
        ax.scatter(coste, err, s=70 + 260 * cob, color=COLORES[nombre], zorder=4,
                   edgecolor="white", linewidth=0.8)
        texto = f"{NOMBRES[nombre]}\ncobertura {num(100 * cob, 0)} %"
        if np.isfinite(err_acc) and cob < 1:
            texto += f"\n(solo medidas aceptadas: {num(err_acc)} pp)"
        if cob == 0:
            texto = f"{NOMBRES[nombre]}\ncobertura 0 % (no acepta ninguna)"
        ax.annotate(texto, (coste, err), textcoords="offset points",
                    xytext=despl[nombre], fontsize=8.5, color=COLORES[nombre],
                    ha="left", va="center")

    # Leyenda de los marcadores (la cobertura no está en los ejes).
    ax.scatter([], [], s=70 + 260, color="0.25", label="cobertura 100 % (tamaño del marcador ∝ cobertura)")
    ax.scatter([], [], s=70, color="0.25", label="cobertura 0 %")

    ax.set_xlabel("coste medio por región (proxy dwell × píxeles; eje logarítmico)")
    ax.set_ylabel("error medio de la fracción (pp)")
    ax.set_title(f"Error vs coste vs cobertura\n{NOTA_BANCO}", fontsize=12)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def figura_error_especimen(cands, ruta):
    """Segundo gráfico: barras del error por espécimen (media de 8 medidas)."""
    esp = sorted({r["specimen"] for c in cands.values() for r in c.values()})
    nombres = sorted(cands)
    anchos = 0.8 / len(nombres)
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.grid(True, axis="y", ls=":", alpha=0.3)
    for i, nombre in enumerate(nombres):
        filas = list(cands[nombre].values())
        vals = [np.mean([float(r["error_pp"]) for r in filas if r["specimen"] == s]) for s in esp]
        pos = np.arange(len(esp)) - 0.4 + (i + 0.5) * anchos
        barras = ax.bar(pos, vals, width=anchos, color=COLORES[nombre],
                        label=NOMBRES[nombre], edgecolor="white", linewidth=0.5)
        for b, v in zip(barras, vals):
            ax.annotate(num(v), (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", fontsize=7, rotation=90)
    ax.set_xticks(np.arange(len(esp)))
    ax.set_xticklabels(esp)
    ax.set_ylabel("error medio de la fracción (pp)")
    ax.set_ylim(0, max(float(np.mean([float(r["error_pp"]) for r in c.values() if r["specimen"] == s]))
                       for c in cands.values() for s in esp) * 1.25)
    ax.set_title(f"Error por espécimen (media de 8 medidas por columna)\n{NOTA_BANCO}", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)


def escribir_tabla(cands, ruta):
    """Tabla por espécimen. Los nombres de columna originales se conservan para
    poder comprobar: B_vista_baja macro_promedio = 13,96 y B_vista_alta = 13,20."""
    esp = sorted({r["specimen"] for c in cands.values() for r in c.values()})
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidato", "nombre_figura"] + esp + ["macro_promedio", "cobertura_pct", "macro_promedio_aceptadas"])
        for nombre, c in sorted(cands.items()):
            filas = list(c.values())
            err, err_acc, cob = resumen(filas)
            por_esp = [np.mean([float(r["error_pp"]) for r in filas if r["specimen"] == s]) for s in esp]
            w.writerow(
                [nombre, NOMBRES[nombre]]
                + [round(float(x), 2) for x in por_esp]
                + [round(float(np.mean(por_esp)), 2), round(100 * cob, 1),
                   round(err_acc, 2) if np.isfinite(err_acc) else ""]
            )


def escribir_casos(cands, ruta):
    """Ejemplos: cuándo la foto cara ayudó / perjudicó y errores 'con confianza'."""
    baja, alta = cands["B_vista_baja"], cands["B_vista_alta"]
    claves = sorted(baja)
    mejora = sorted(claves, key=lambda r: float(baja[r]["error_pp"]) - float(alta[r]["error_pp"]),
                    reverse=True)
    with open(ruta, "w") as f:
        f.write("# Casos\n")
        f.write(f"{NOTA_BANCO} Cada región aparece 2 veces (2 pliegues de entrenamiento "
                "distintos); el sufijo #1/#2 indica cuál. Error en pp.\n\n")

        f.write("## 1. Regiones donde pagar la foto cara ayudó más (B barata -> B cara)\n")
        for r in mejora[:3]:
            f.write(f"- {r}: {num(float(baja[r]['error_pp']))} -> {num(float(alta[r]['error_pp']))} pp\n")
        f.write("\n## 2. Regiones donde la foto cara EMPEORÓ\n")
        for r in mejora[::-1][:3]:
            f.write(f"- {r}: {num(float(baja[r]['error_pp']))} -> {num(float(alta[r]['error_pp']))} pp\n")

        f.write("\n## 3. Errores «con confianza» de B vista baja (riesgo por debajo de la "
                "mediana y error grande)\n")
        riesgos = [float(baja[r]["risk"]) for r in claves]
        mediana = float(np.median(riesgos))
        seguros = [r for r in claves if float(baja[r]["risk"]) <= mediana]
        for r in sorted(seguros, key=lambda r: float(baja[r]["error_pp"]), reverse=True)[:3]:
            f.write(f"- {r}: riesgo {num(float(baja[r]['risk']), 2)}, "
                    f"error {num(float(baja[r]['error_pp']))} pp\n")

        f.write("\n## 4. Lo que aceptan los métodos que se abstienen (A y E)\n")
        f.write("Aquí el riesgo más bajo NO significa menos error: aceptan justo las medidas "
                "en las que se equivocan más.\n")
        for nombre in ("A_otsu_riesgo", "E_mezcla_con_puerta"):
            c = cands[nombre]
            err, err_acc, cob = resumen(list(c.values()))
            f.write(f"\n### {NOMBRES[nombre]} — cobertura {num(100 * cob, 0)} %, "
                    f"error sobre sus medidas aceptadas {num(err_acc)} pp\n")
            for clave in sorted(c, key=lambda k: float(c[k]["risk"])):
                r = c[clave]
                if r["accept"] == "True":
                    f.write(f"- {clave}: riesgo {num(float(r['risk']), 2)}, "
                            f"error {num(float(r['error_pp']))} pp, vistas {r['vistas']}\n")


def main():
    ap = argparse.ArgumentParser(description="Tarea 2: gráficos error–coste–cobertura.")
    ap.add_argument("--resultados", default=str(DEF_RESULTADOS))
    ap.add_argument("--salida", default=str(DEF_SALIDA))
    a = ap.parse_args()
    R, out = Path(a.resultados), Path(a.salida)
    out.mkdir(exist_ok=True, parents=True)

    ctrl = json.loads((R / "controles.json").read_text())
    cands = {p.stem: leer(p) for p in sorted(R.glob("*.csv"))}

    figura_error_coste(cands, ctrl, out / "error_vs_coste.png")
    figura_error_especimen(cands, out / "error_por_especimen.png")
    escribir_tabla(cands, out / "tabla_por_especimen.csv")
    escribir_casos(cands, out / "casos.md")

    # Comprobación del paso 3 de la TAREA (valores esperados: 13,96 y 13,20).
    with open(out / "tabla_por_especimen.csv") as f:
        for row in csv.DictReader(f):
            if row["candidato"] in ("B_vista_baja", "B_vista_alta"):
                print(f'COMPROBACIÓN {row["candidato"]}: macro_promedio = {row["macro_promedio"]}')
    print("listo:", out)


if __name__ == "__main__":
    main()
