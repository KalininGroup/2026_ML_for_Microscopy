# Tarea 1 — Observaciones de datos e imágenes (reto 3.19)
Fecha: 16 dic 2026. Hojas de contacto en [`hojas_contacto/`](hojas_contacto/).

Las 12 regiones se ven con el mismo encuadre en SE y BSE, pero los números no permiten confirmar la alineación al píxel en las regiones Nital. BSE es la vista que mejor separa el carburo, y la diferencia de carburo entre especímenes (hasta 23 puntos porcentuales) es mucho mayor que la tolerancia de 5 pp.

## 1. ¿Están alineadas SE y BSE?
- **A ojo:** en las 12 hojas de contacto las formas coinciden en SE y BSE; no se ve un encuadre distinto.
- **Script de la tarea:** `correl_bse_se` va de 0.07 a 0.50, y en 4 regiones el desplazamiento cae justo en el límite de búsqueda (±5): AsCast_Detail_Nital, AsCast_Overview_Nital, Q980_0h_WC_Overview_Nital y Q980_9h_AC_Overview_Nital. Con la correlación de intensidades no se puede concluir: SE y BSE tienen contraste distinto, así que se parecen poco aunque estén alineadas.
- **Chequeo extra** (`chequeo_alineacion.py`: correlación de bordes, rango ±20 px). Solo 3 regiones tienen correlación de bordes BSE_low–SE_low de 0.45 o más, y todas son Detail-Vilella: el desplazamiento es de 0 a 1 px. En las otras 9 el pico es débil (0.03 a 0.42) y salta hasta 14 px, así que no es medida fiable.
- **Control con el mismo detector:** SE_low contra SE_high da (0,0) en 10 de 12 regiones y nunca pasa de 3 px. BSE_low contra BSE_high da 3 px o menos en 8 de 12; las otras 4 son todas Nital (AsCast_Overview_Nital, Q980_0h_WC_Overview_Nital, Q980_9h_AC_Detail_Nital, Q980_9h_AC_Overview_Nital) y dan de 5 a 15 px. Puede ser deriva entre barridos o brillo distinto entre low y high; este chequeo no lo distingue.
- **Sugerencia para la fusión SE+BSE:** unir las fotos píxel a píxel es arriesgado en las regiones Nital. Combinar las fracciones estimadas por vista (por ejemplo, la mediana) no depende de la alineación. Esto no demuestra que la desalineación explique que SE+BSE como rasgos no sirviera (14,81 en el banco interno).

## 2. ¿Qué vista distingue mejor los carburos?
- **BSE.** En las 12 regiones el carburo se ve como la fase gris, lisa y más oscura, frente a una matriz más clara y con textura. En SE los bordes del carburo tienen un halo brillante y SE_low es la más ruidosa; en Q980_9h_AC_Overview_Nital el carburo casi no se distingue en SE_low.
- **Dwell alto reduce el ruido:** mediana de la columna `ruido` de BSE 7.8 (low) a 4.2 (high), y de SE 12.0 (low) a 4.2 (high).
- **No cambió con el espécimen.** Con el ataque, en AsCast_Detail_Vilella y Q980_0h_WC_Detail_Vilella la matriz tiene puntos oscuros finos que un umbral podría confundir con carburo.
- **El brillo y el contraste cambian entre low y high de la misma región** (columna `contraste`, rango entre percentiles 1 y 99): BSE de Q980_0h_WC_Overview_Vilella pasa de 225 a 127, y SE de AsCast_Overview_Vilella de 246 a 158. En BSE_high de AsCast_Detail_Vilella y Q980_0h_WC_Detail_Vilella el contraste llega a 255, el máximo de 8 bits.

## 3. Regiones raras
| Región | Qué se ve |
|---|---|
| AsCast_Overview_Vilella | SE_low (y algo SE_high) tiene una zona rectangular más oscura abajo a la derecha; BSE no la muestra y la máscara no cambia |
| Q980_0h_WC_Detail_Nital | Dos manchas negras redondas en BSE. La de la derecha está sobre el borde del carburo y la máscara la incluye. La de abajo a la izquierda está en la matriz y la máscara no la incluye: un umbral por oscuridad la contaría como carburo |
| Q980_9h_AC_Detail_Nital | Mancha negra dentro del carburo (incluida en la máscara), partícula blanca muy brillante y una mancha oscura cerca del borde del carburo en SE |
| Q980_9h_AC_Overview (Nital y Vilella) | En la superposición, la máscara parece algo más ancha que la zona oscura en varios bordes. En las Detail la máscara es muy suave y cubre también el borde negro del carburo |

La máscara es aproximada, así que parte del error de unos pocos pp puede venir de la máscara y no del modelo. Esto es una lectura a ojo; conviene que otra persona del equipo la confirme.

## 4. Fracción real de carburo por espécimen (%)
| Espécimen | Detail Nital | Detail Vilella | Overview Nital | Overview Vilella | Media |
|---|---|---|---|---|---|
| AsCast | 62.05 | 45.81 | 41.12 | 32.54 | 45.38 |
| Q980_0h_WC | 41.69 | 40.00 | 21.83 | 26.55 | 32.52 |
| Q980_9h_AC | 27.84 | 19.32 | 20.86 | 21.63 | 22.41 |

**AsCast es el espécimen con más carburo.** Las medias difieren en 12.9 pp (AsCast contra Q980_0h_WC), 10.1 pp (Q980_0h_WC contra Q980_9h_AC) y 23.0 pp (AsCast contra Q980_9h_AC), del mismo orden que el error de unos 15 pp de la media de entrenamiento. En AsCast y Q980_0h_WC las regiones Detail tienen de 13 a 21 pp más carburo que las Overview del mismo ataque; en Q980_9h_AC la diferencia es de +7 pp (Nital) y −2 pp (Vilella).

## 5. Hallazgo extra: el dwell
`index.json` trae el dwell numérico. Low es 0.3 µs en las regiones Nital y 0.5 µs en las Vilella (tanto SE como BSE); high es 10 µs en todas. La razón de coste es 33× en Nital y 20× en Vilella, por región. El "25×" del repo es el cociente de los costes medios (10.49 M contra unos 0.42 M µs·píxel).
