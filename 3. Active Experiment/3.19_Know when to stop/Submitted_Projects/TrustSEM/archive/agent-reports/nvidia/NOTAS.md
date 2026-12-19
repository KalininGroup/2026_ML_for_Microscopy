# Candidato D (Nemotron) — Notas

## Idea
Modelo de riesgo supervisado: Ridge regression sobre features (stability, noise, contrast) del ThresholdModel Otsu para predecir error absoluto de fracción. Cross-fit entre especímenes (>=2) o LOO (1 espécimen). Política secuencial: bse_low → si riesgo alto, se_low como señal → bse_high (siempre accept).

## Qué se probó (13 intentos internos)
1. Cross-fit con 5 features (stability, noise, contrast, thresh_disagreement, thresh_sensitivity), tau optimizado MAE+cobertura → falló (1 espécimen en interno).
2. Fallback a pesos fijos → MAE=15.67 (igual a always_low).
3. Tau más agresivo → MAE=14.41 pero cobertura=0 (rechaza todo).
4. Acepta en bse_high siempre → MAE=14.41, cobertura=1, coste altísimo (11.3M).
5. Tau relajado → MAE=14.38, cobertura=0.75, coste 10.4M.
6. Cross-specimen + LOO single specimen → MAE=18.02 (peor).
7. Tau fijo alto (0.12) → MAE=14.41, cobertura=0.
8. Regla heurística simple → MAE=14.38, cobertura=0.08, MAE aceptadas 51 pp.
9. Regla heurística más permisiva + accept final en bse_high → MAE=14.41, cobertura=1, coste 11.3M.
10. Igual que 9.
11. Solo 3 features (stability, noise, contrast), Ridge alpha=10, sin early accept (solo bse_low) → MAE=16.36, coste 0.92M.
12. Igual que 11.
13. Early accept en bse_low/se_low + bse_high final → MAE=15.69, cobertura=1, coste 1.8M.

## Resultado final (banco interno)
- **MAE(todas)=15.69 pp** vs training_mean=15.36 / always_high=14.41
- **Cobertura=1.00**
- **Coste medio=1.8M** (vs always_low=0.42M)

## Veredicto
**No supera los controles**. El MAE es peor que training_mean y always_high. El modelo de riesgo no discrimina bien: las features de Otsu (stability, noise, contrast) no predicen el error lo suficiente para justificar el gasto en bse_high. La cobertura 1.00 es trivial (accept=True al final).

## Supuestos y límites
- Ridge lineal insuficiente para relación no lineal features-error.
- Otsu en bse_low ya satura el error sistemático (~14-15 pp); features no capturan sesgo por espécimen.
- 3 especímenes y 12 regiones: cross-fit ruidoso, tau inestable.
- SE views empeoran la predicción (ruido alto, contraste bajo).

## Verificado / Inferido / Desconocido
- **Verificado**: 13 ejecuciones del harness interno; MAE, cobertura, coste reportados son reales.
- **Inferido**: Las features de ThresholdModel no contienen señal predictiva útil del error absoluto.
- **Desconocido**: Si un modelo no lineal (ej. Random Forest) o features multiescala mejorarían la predicción de error.