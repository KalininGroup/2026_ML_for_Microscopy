# CRÍTICA independiente — reto 3.19 (mimo_c_critica, 2026-12-16)

Fuentes: CONTEXTO.md, PREREGISTRO-MIMO.md, PREREGISTRO-SE-BSE.md, CONGELADO.md, harness.py, candidatos/claude_code_r2.py, intentos.log, resultados/*. Sin ejecutar el banco.

## 1. Qué correr en el externo
1. El conjunto de CONGELADO (constante + B bse_low + B bse_high, una pasada, publicar todo) es correcto: sin puertas refutadas.
2. Ahorro verificado: la constante ya la imprime el banco (`training_mean`, harness.py:117). Bastan 2 corridas (B baja y B alta); no hace falta un candidato "constante".
3. No añadir nada más. La puerta preregistrada (MAE ≤ 12,5) no la cumple nadie (mejores internos: claude_code 12,79 con cobertura 0,17 y coste 24×; mimo_r2 13,88). Añadirlos ahora sería post-hoc.
4. Mantener: EXTRA=0, SEED=12345, sha256 congelado, sin repetir salvo fallo de ejecución.

## 2. Lo que NO se puede afirmar
- [verificado] El externo no es virgen: `--interno` rota los 3 especímenes (harness.py:155-159) y el externo es el mismo leave-one-out sobre esos 3. n efectivo = 3; confirmación, no validación independiente.
- [verificado] Las 24 filas internas no son 24 muestras: cada ROI se puntúa 2 veces con modelos de entrenamiento distinto (pseudoréplica).
- [verificado] 13,92–14,09 entre semillas NO es la incertidumbre real: el mismo ROI cambia hasta 18,9 pp según el espécimen de entrenamiento (semilla1: 0,297 vs 0,486).
- [verificado] B casi no mide la región: en un pase predice 0,256–0,303 para todas las ROIs (verdad 0,19–0,62). La mejora sobre la media es pequeña (14,00 vs 15,36).
- [inferido] La constante externa (media de 2 especímenes) vale ≈14,3 pp calculada con las verdades ya públicas. B puede empatar o perder con la constante en el protocolo final. Ese es el número que un jurado mirará primero.
- [desconocido] Si B externo < constante externa. No afirmar "B generaliza" hasta verlo.
- [verificado] Riesgo/accept: Spearman ≈ 0 (lecciones); accept=True fijo. Con tolerancia 5 pp, paradas erróneas ≈ 0,83–0,87 de todas. No presentar risk como señal de parada.
- [verificado] bse_high (13,20) cuesta 25× y empata con el azar al mismo coste (13,51 ± 0,21). No recomendarlo como mejora.
- [verificado] Refutados y no reabrir: SE+BSE (14,81), EM (17,46), EXTRA (14,53–15,01), mezcla con media (14,66), puertas de estabilidad/desacuerdo/ambigüedad.
- [inferido] Winner's curse: B se eligió entre ~20 ejecuciones del banco sobre los mismos 3 especímenes (intentos.log). Esperar regresión; <1 pp de diferencia no es creíble.

## 3. Experimentos baratos que faltan (antes del externo; 0 corridas de banco)
- Sesgo con signo por espécimen y pliegue desde filas.csv existentes (hoy solo hay MAE).
- Estimar la constante externa (≈14,3 pp) y compararla con 14,00 de B: define si el externo es sorpresa o confirmación.
- Bootstrap sobre las 24 filas → banda de incertidumbre del MAE.
- Contabilidad: intentos.log tiene 20 ejecuciones (7 de claude_code_r2 con configs distintas). Aclarar presupuesto y autorización de cada una.
- Opcional (1 corrida interna): reproducir con el .py congelado el 14,00 de referencia. Hoy conviven 13,96 (PREREGISTRO-MIMO) y 14,00 ± 0,07 (PREREGISTRO-SE-BSE) como "B bse_low": unificar antes de publicar.

## 4. Qué pondría en duda un jurado
- El reto se llama "Know when to stop" y la entrega para siempre. Enmarcarlo como resultado negativo honesto ("no hay señal de parada con ~14 pp de error"), no como sistema de decisión.
- Que el primario pueda perder con la media de entrenamiento en el protocolo final.
- El origen del umbral 12,5: si se fijó tras ver 12,79, es un corte conveniente. Documentarlo.
- Rankings por 0,1–0,5 pp (mimo_r2 13,88 vs B 14,00) sin intervalos.
- Coste fuera de la métrica principal: informar MAE y coste juntos, con el control de azar al mismo coste.
- Interno entrena 1 espécimen; externo entrena 2: el 14,00 interno no predice con sesgo cero el externo.

## Veredicto
Proceder con el externo congelado (2 corridas + control que imprime el banco). Antes, los análisis de coste cero de §3. Publicar salga como salga, con las advertencias de §2 tal cual.

---
