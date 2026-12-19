# RESULTADO.md — señal NUEVA de "cuándo parar" (reto 3.19)

## Qué hice
Busqué una señal `risk` de imagen (sin máscaras de prueba) que, absteniéndose en el 50 % de más riesgo, baje el
error de las aceptadas >= 1 pp frente a la base B (13,96 pp interno) Y pase P5 (azar dentro de cada muestra, p <= 0,05).
Exploración previa: el oráculo `|verdad − media_entrenamiento|` predice el error casi perfecto (7,66 pp, P5 p=0,001),
así que la señal "correcta" es la desviación de la fracción verdadera a la media de entrenamiento. El problema es
ESTIMAR esa fracción sin comprimirla: el bosque de B queda comprimido hacia la media y no ordena bien dentro de la muestra.

## Señales probadas (9 distintas, declaradas en PREREGISTRO.md) — todas fallan P5
Base B = 13,96 pp aceptando todo. "aceptadas" = 50 % de menor riesgo; P2 = azar global, P5 = azar dentro de la muestra.

| # | Señal (riesgo) | aceptadas 50 % | P2 p | P5 p |
|---|---|---|---|---|
| S1 | \|frac(bosque bse_high) − media\| | 11,22 pp | 0,095 | 0,070 |
| S2 | \|frac(bosque se_low) − media\| | 15,81 pp | 0,811 | 0,338 |
| S3 | \|frac(bse_high) − frac(se_low)\| | 17,85 pp | 0,975 | 0,919 |
| S4 | lisura (gradiente medio bse_low) | 11,90 pp | 0,163 | 0,264 |
| S5 | \|frac(GMM K=2) − media\| | 13,87 pp | 0,480 | 0,923 |
| S6 | zona dudosa (gris intermedio) | 13,24–17,5 pp | — | 0,179–0,832 |
| S7 | \|media_gris − media\| | 9,18 pp | 0,006 | 0,124 |
| S8 | frac(bse_high) directa | 12,25 pp | 0,208 | 0,267 |
| S9 | \|heterogeneidad espacial (std por teselas) − med_train\| | 11,42 pp | 0,114 | 0,085 |
| ref | oráculo \|verdad − media\| (NO es imagen) | 7,66 pp | 0,000 | 0,001 |

S1, S2, S3, S7, S8 confirmadas con `harness.py --interno`; S4, S5, S6, S9 con el mismo protocolo offline (senal.py
sobre filas internas). Ninguna cumple la regla 4 (mejora >= 1 pp Y P5 p <= 0,05): S7 y S1 mejoran (4,8 y 2,7 pp) pero
P5 no baja de 0,05.

## Cuántos intentos
9 señales distintas (más variantes de cada una: distintos umbrales de la zona dudosa, signo del gradiente, semillas).
Cada señal con su hipótesis física escrita en PREREGISTRO.md antes de calcular.

## ¿Pasó algo?
No. Ninguna señal supera P5. Además S1 y S8 son sensibles a la semilla del bosque de diagnóstico (p.ej. S1: P5 0,070
con semilla 12356 vs 0,141 con 12345), señal de que no es robusta. La causa de fondo: con 12 regiones / 3 especímenes,
el error está dominado por el sesgo de transferencia entre especímenes y la fracción verdadera no se estima dentro de
la muestra con la precisión necesaria.

## Candidato exacto para repetirlo
`trabajo-3.19/candidatos/deepseek_senal.py` (importa la base B de `claude_code_r2.py` y devuelve `risk` según la
variable de entorno SIGNAL). Reproducir:
```
.venvs/sem319/bin/python trabajo-3.19/harness.py trabajo-3.19/candidatos/deepseek_senal.py --interno   # SIGNAL=S1..S8
```
Los números base de la señal se recomputan en `senal.py` (P2/P5) sobre las 24 filas internas.

## Lo que no sé
- Si existe una señal imagen que pase P5: el oráculo dice que sí con la fracción verdadera, pero no encontré un
  estimador imagen lo bastante fiable (mejor intento: bosque bse_high, corr. Spearman dentro de la muestra +0,60).
- Si más datos (más especímenes) o un estimador de fracción mejor (p.ej. fusión BSE+SE o alta dwell) cambiaría el P5.
- Si la sensibilidad a la semilla se debe a un bosque de diagnóstico subóptimo o a ausencia real de señal.

## Estado del preregistro
PREREGISTRO.md actualizado con el resultado de cada señal. El resultado principal sigue siendo B aceptando todo (13,96 pp).
