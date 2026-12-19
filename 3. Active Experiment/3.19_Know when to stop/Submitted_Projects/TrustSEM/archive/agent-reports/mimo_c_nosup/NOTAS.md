# NOTAS — mimo_c_nosup · familia: segmentación NO supervisada por imagen
Regla: hipótesis + criterio de refutación ANTES de cada ejecución del banco. Máx. 5.
No repite: umbrales/Otsu como estimador, puertas de riesgo (estabilidad/desacuerdo/ambigüedad/ridge), mezcla con la media, datos extra, SE como estimador, EM de prevalencia.
Hecho verificado: el interno son 6 pliegues (entrena con 1 espécimen, valida en otro; 4 regiones de validación por pliegue, n=8 por espécimen).

## Ejecución 1 (hecha) — GMM K=2 sobre 15 rasgos de rango intra-imagen
- MAE=13,97 · AsCast 8,49 · 0h 8,83 · 9h_AC 24,58. ≈ B, sin mejora real.

## Ejecución 2 (hecha) — GMM K=2 sobre 6 rasgos BRUTOS (blur 1/2/4/8 + var_local 2/4)
- MAE=12,01 · AsCast 19,38 · 0h 10,42 · 9h_AC 6,21. Fallos COMPLEMENTARIOS al run 1.

## Ejecución 3 (hecha) — GMM K=2 sobre 15 canales Z-SCORE (refutado)
- MAE=14,25 · AsCast 21,26 · 0h 9,60 · 9h_AC 11,88. El z-score NO es intermedio entre rango y bruto: AsCast exige marginales de rango; 9h_AC exige la forma del histograma bruto.

## Ejecución 4 (hecha) — media fija 50/50 de los estimadores 1 y 2 (refutado como mejora)
- MAE=12,05 · AsCast 12,80 · 0h 9,12 · 9h_AC 14,23. Los errores se cancelan solo en parte; no supera al run 2 (12,01).

## Ejecución 5 (hecha) — run 2 con covariancia FULL en el GMM
- MAE=11,84 · AsCast 18,27 · 0h 11,79 · 9h_AC 5,45. Mejora 12,01→11,84 (9h 6,21→5,45; AsCast 19,38→18,27; 0h 10,42→11,79). ES EL ENTREGABLE (candidato.py en disco = este run, sin prints).

## Resumen (formato entrega)
- Idea: segmentación NO supervisada por imagen (GMM K=2, cov. full, 6 canales brutos de intensidad/textura) + B solo elige el componente carburo (mayor p-media); fracción = masa blanda; 1 vista `bse_low`.
- Comando y resultado: `PYTHONDONTWRITEBYTECODE=1 .venvs/sem319/bin/python trabajo-3.19/harness.py borradores/mimo_c_nosup/candidato.py --interno --salida borradores/mimo_c_nosup` → MAE(todas)=11,84 pp (controles: media 15,36 · siempre-alta 14,41 · B 13,96); AsCast 18,27 · 0h 11,79 · 9h 5,45. Cumple el umbral preregistrado (<=12,5); mejora a B en 0h y 9h (2 de 3; desglose de B desconocido).
- Ejecuciones del banco: 5 exactas (familia completa).
- Lección: la geometría del GMM decide qué espécimen acierta (rango→AsCast; bruto→9h_AC; z-score sirve a ninguno); la covariancia full mejora al diag; la media de dos geometrías no supera a la mejor.
- Fallo: AsCast sigue en 18,27 pp (el supuesto recuento en defecto no se corrige solo con correlación brillo-textura).
- Verificado: 5 MAE internos con desglose por espécimen; protocolo de 6 pliegues entrena-1/valida-en-otro; cota MAE(media)≤(MAE1+MAE2)/2. Inferido: AsCast falla por recuento en defecto en espacio bruto (parcialmente refutado por run 5). Desconocido: desglose por espécimen de B; por qué AsCast solo funciona con marginales de rango.
