# NOTAS — Candidato H (DeepSeek, ronda 2, encargo H)

## Idea
Regresión directa de la fracción de carburos desde el histograma de intensidades
normalizado por rango (percentiles 1–99 → [0,1]), SIN segmentar: ridge/PLS sobre el
histograma (crudo o CDF) + contracción hacia la media de entrenamiento. Familia
distinta a G (mezcla gaussiana) y a B (bosque de píxeles).

## Qué probé de verdad (5 intentos, banco interno)
| n | variante | vista | MAE(todas) | coste | observación |
|---|---|---|---|---|---|
| 1 | ridge, alpha por cross-fit | bse_low | 20,78 | 0,42 M | memoriza el prior del espécimen de entrenamiento |
| 2 | CDF + ridge + contracción w=0,5 | bse_low | 16,10 | 0,42 M | peor que la media (15,36) |
| 3 | PLS 1 comp + contracción w=0,5 | bse_low | 17,30 | 0,42 M | — |
| 4 | contracción w por cross-fit | bse_low | 18,68 | 0,42 M | el cross-fit de w sobreajusta |
| 5 | CDF + ridge + contracción | bse_high | **15,29** | 10,5 M | empata la media a 25× coste |

Controles del banco: training_mean 15,36 · always_low 15,67 · always_high 14,41.

## Resultado (interno) vs controles
Mejor variante (v5, bse_high): MAE(todas) **15,29 pp**, cobertura 1,00, coste 10,5 M.
Por espécimen: AsCast 18,78 · Q980_0h_WC 11,23 · Q980_9h_AC 15,87. No empeora
claramente frente a la media en ningún espécimen, pero no gana a `always_high` (14,41)
y cuesta 25× más que `always_low`. No cumple la regla del ganador.

## Qué falló / por qué
- **La relación histograma→fracción deriva entre especímenes** (consistente con
  LECCIONES #4 y #7): entrenado con 1 espécimen (modo interno), el regresor se ancla
  al prior de ese espécimen y falla sistemáticamente en el otro (AsCast subestimado
  ~19 pp). La contracción hacia la media no corrige el anclaje; solo amortigua.
- El cross-fit del peso de contracción sobre una región (v4) sobreajusta y empeora.
- `bse_high` es lo único que iguala la media, pero no compensa su coste (~25×).

## Verificado / inferido / desconocido
- **Verificado:** las 5 cifras de la tabla (ejecutadas con el banco); que el histograma
  normalizado por rango, por sí solo, no transfiere la fracción entre especímenes.
- **Inferido:** que el anclaje al prior es el mecanismo del fallo (mismo patrón que B
  intento 1 y que los candidatos A–E de la ronda 1).
- **Desconocido:** si con 2 especímenes de entrenamiento (modo externo, que no puedo
  correr) el cross-fit entre especímenes rescata la señal; el banco interno no lo ejercita.

## Supuestos y límites
n=3 especímenes; sin significancia. Vistas correlacionadas. No hay fuga: `fit()` solo
lee `entrenamiento`; todo parámetro se fija en entrenamiento. No declaro mejora alguna:
la familia H no es prometedora en interno.
