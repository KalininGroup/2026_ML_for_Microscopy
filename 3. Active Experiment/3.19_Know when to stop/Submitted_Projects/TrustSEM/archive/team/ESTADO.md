# Estado del proyecto (actualizado: 16 dic 2026, tarde, Bolivia)
**Entrega oficial:** jueves 17 dic 23:59 EST (viernes 00:59 Bolivia). **Meta interna:** jueves 20:00 Bolivia.

## Resultado final (evaluación externa, ejecutada una vez)
| Método | Error (pp) | Coste |
|---|---|---|
| Constante (control) | 14,26 | — |
| **B con BSE barata (principal)** | **11,82** | 1× |
| B con BSE cara | 11,13 | 25× |
| No supervisado (secundario) | 12,01 | 1× |

B mejora a la constante en los 3 especímenes, pero el externo no es totalmente independiente. Ver [detalle y avisos](../../benchmark/HELD-OUT-RESULTS.md).

**Aviso:** B casi no sigue la verdad región por región (correlación −0,31 en el externo): mejora a la constante sobre todo por el nivel, no porque mida bien cada imagen.

Para regenerar la tabla por región y el gráfico: `python benchmark/reproduce.py` ([salidas](../../benchmark/results/reproduccion/)).

## Banco interno (desarrollo) (banco interno: entrena con 1 espécimen; NO es la evaluación final)
| Método | Error (pp) | Coste |
|---|---|---|
| Adivinar la media de entrenamiento | 15,36 | 0 imágenes útiles |
| **B con BSE barata** (principal) | **13,96** | 1× |
| B con BSE cara | 13,20 | 25× |
| No supervisado por imagen (MiMo, secundario) | 12,01 (frágil: ver abajo) | 1× |
| SE+BSE juntas | 14,81 (no sirvió) | 2× |
| Corrección de prevalencia (EM) | 17,46 (no sirvió) | 1× |

Ninguna regla para decidir cuándo pedir la imagen cara superó a elegir al azar.
Con solo 3 especímenes, las diferencias de 1–2 pp no están demostradas.

**Abstenerse por riesgo (16 dic):** con la BSE cara, rechazar la mitad más dudosa baja el error interno de 13,2 a 8,2 pp,
pero sobre todo porque elige la muestra fácil. No detecta qué medición concreta está mal. Siguiente paso: buscar una señal
que distinga imágenes dentro de una misma muestra.

**Sobre el 12,01:** gana sobre todo en un espécimen, pierde en AsCast y es la mejor de varias variantes. No es el método principal.

## Pendiente
- [x] Evaluación externa, una sola vez
- [x] Gráfico error–coste–cobertura (SaulCr0c0)
- [ ] Hoja de imágenes y observaciones (equipo)
- [ ] Resumen de 1–2 páginas ([borrador del 16 dic](../contributions/coordinacion/borradores/SUMMARY_EN.md), sin revisar)
- [ ] Video de ~2 minutos (borrador de guion)
- [ ] Notebook ejecutable final

Tareas siguientes: [archive/team/siguientes-tareas.md](siguientes-tareas.md).
