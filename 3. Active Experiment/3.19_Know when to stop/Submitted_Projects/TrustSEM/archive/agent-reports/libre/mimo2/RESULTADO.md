# RESULTADO — reto 3.19 "cuándo parar" (MiMo, copia mimo2)

Base: método B (`claude_code_r2.py`, bosque por píxel con rasgos por rango, sin datos extra: no hay `datos_extra`
en esta copia). Interno (`harness.py --interno`): **MAE(todas) = 13,95 pp** (coincide con 13,96). Paso obligatorio
(declarado en PREREGISTRO.md antes de calcular): aceptando el 50 % de menor riesgo, ganancia ≥ 1 pp y P5 ≤ 0,05.

## Qué probé: 10 señales nuevas, todas declaradas antes de calcular (PREREGISTRO.md)

Protocolo común: 24 filas internas (6 pliegues internos), riesgo = señal, medidas con `senal.informe`. MAE(todas)=13,95.

| # | señal (física) | aceptadas 50 % | ganancia | P2 p | P5 p | veredicto |
|---|----------------|---------------:|---------:|-----:|-----:|-----------|
| S1 | contorno: fracción de píxeles de frontera de la máscara (±1 px de contorno mueve la fracción) | 9,78 | 4,17 | 0,017 | 0,106 | no P5 |
| S2 | neff: 1/N_eff de objetos predichos (varianza muestral con pocos carburos grandes) | 17,41 | −3,46 | 0,958 | 0,930 | no |
| S3 | escala: cuánto se mueve la fracción al remuestrear la máscara 2×2 y 4×4 (carburos en el límite de resolución) | 9,17 | 4,78 | 0,006 | 0,112 | no P5 |
| S4 | extremos: píxeles crudos ≤3/≥250 + pico del histograma (saturación borra contraste de fase) | 10,02 | 3,93 | 0,024 | 0,189 | no P5 |
| S5 | aniso: anisotropía del residuo de alta frecuencia (deriva de barrido direccional) | 16,00 | −2,05 | 0,837 | 0,955 | no |
| S6 | surco_se: surco de ataque en SE en los bordes predichos (pide se_low) | 14,63 | −0,68 | 0,630 | 0,248 | no |
| S7 | islas: masa de carburo en objetos <100 px (todo frontera) | 14,00 | −0,05 | 0,510 | 0,466 | no |
| S8 | recorte: objetos que tocan el marco del recorte (carburos cortados, mal acotados) | 16,35 | −2,40 | 0,876 | 0,901 | no |
| S9 | dispersion_arbol: desviación típica de la fracción que predice cada árbol | **9,07** | **4,88** | **0,005** | **0,009** | **PASA** |
| S10 | orientacion: \|f − f_traspuesta\| (la medida no debe depender del eje de barrido) | 10,91 | 3,04 | 0,070 | 0,395 | no |

## Pasó: S9 `dispersion_arbol` (única de 10)

- **Qué es:** cada árbol del bosque da una fracción f_t (media de su probabilidad de carburo sobre 100k píxeles);
  riesgo = desviación típica de los 120 valores f_t. Mide la incertidumbre de la **medida agregada**, no la de cada
  píxel de frontera (los errores de borde se cancelan; si los árboles no se ponen de acuerdo en la fracción, la
  medida es inestable). Distinta de la ambigüedad por píxel 4p(1-p) ya refutada: esa se dispara con bordes dudosos
  aunque los árboles coincidan en el total; S9 se dispara cuando subpoblaciones de árboles discrepan en la masa
  (p. ej. polaridad de fase aprendida de forma opuesta), aunque cada píxel parezca seguro.
- **Cifras oficiales (`harness.py trabajo-3.19/candidatos/mimo2_s9.py --interno`):** MAE(todas) 13,95; al aceptar el
  50 % de menor riesgo **9,07 pp (ganancia 4,88 pp)**; P2 p=0,005; **P5 p=0,009**. Controles: media entrenamiento
  15,36 · siempre bajo 15,67 · siempre alto 14,41. Spearman riesgo-error dentro de cada muestra:
  +0,80 −0,80 +0,80 −0,40 +1,00 +0,40 (media +0,30): ordena bien 4 de 6 muestras, al revés en 2.
- **Política con umbral absoluto** (aceptar si riesgo ≤ 0,01 = "los árboles discrepan en menos de 1 pp", fijo sin
  mirar errores): cobertura 0,58 (14/24), MAE(aceptadas) 13,45 macro (≈0,5 pp mejor que todas), 50 % de todas las
  regiones son paradas erróneas (>5 pp) de las aceptadas. El orden es bueno; la **escala del riesgo no está
  calibrada entre especímenes**, así que un umbral fijo se queda corto frente al 50 % por ranking (9,07).

## Candidato exacto

`trabajo-3.19/candidatos/mimo2_s9.py` (contrato del banco: fit/decidir). Repetir con:
`.venvs/sem319/bin/python3 trabajo-3.19/harness.py trabajo-3.19/candidatos/mimo2_s9.py --interno`
Señales y protocolo: `PREREGISTRO.md`. Diagnóstico de las 10 en una pasada: `diag_senales.py` (S1-S8) y
`diag_senales2.py` (S9-S10), filas en `trabajo-3.19/resultados/diag_senales/`. Nunca se ejecutó el banco sin
`--interno`; no se miraron máscaras de especímenes externos.

## Intentos y límites (lo que no sé)

- 10 señales declaradas y probadas (máximo) en 2 pasadas de diagnóstico + 2 ejecuciones del banco oficial (la
  primera falló por un bug: `replay.request` devuelve `Observation`, no un array; corregido antes de medir nada).
  Nada se tocó de lo ya refutado (dos tonos, ambigüedad por píxel, bordes, lisura, desacuerdos, fracción, etc.).
- **No sé** si S9 sobrevive a más especímenes: son 3 muestras y 24 filas; P5 p=0,009 sale de 20000 mezclados, pero el
  Spearman intra-muestra falla en 2 grupos de 4. Con más datos el signo puede no ser estable.
- **No sé** si S9 es "variante" de la ambigüedad del bosque (misma fuente, el bosque; objeto medido distinto). Si el
  coordinador la considera variante, **las 10 señales quedan refutadas** y no hay hallazgo.
- S1, S3 y S4 pasan P2 con buena ganancia (4-4,8 pp) pero no P5: reconocen la muestra, no ordenan dentro de ella.
- La señal no pide vistas extra (coste = una vista baja, 419430 unidades proxy). Queda sin probar: usar S9 para
  decidir **cuándo pedir** bse_high y medir si la vista cara reduce el riesgo de forma útil (rama C del árbol).
