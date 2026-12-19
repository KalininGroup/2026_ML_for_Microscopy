[0m
> consejero · nvidia/nemotron-3-ultra-550b-a55b
[0m
**a) Qué probar y en qué orden**

1. **Validar "dos tonos" como señal de duda** (verificado: rho −0,51 en 5/6 grupos). Entrenar un clasificador binario *solo* con eta de Otsu y umbral fijo; éxito = AUC > 0,7 en leave-one-sample-out. Si falla, descartar en 30 min.
2. **Corregir desfase por imagen** (inferido: pendiente ~1, intercepto variable). Probar regresión lineal simple: fracción_carburo ≈ α·fracción_oscuros_BSE + β_imagen. Estimar β_imagen con 3–5 ROIs manuales por imagen (coste bajo). Éxito = error medio < 8 pp en leave-one-sample-out.
3. **Quitar surcos + lisura** (verificado: AsCast surcos, templadas matriz rugosa). Umbral de textura (p. ej. varianza local) para enmascarar surcos antes de contar. Éxito = reducir error AsCast de 18,9 a < 10 pp en 5 kV.
4. **Regla de tres decisiones** (idea 5). Solo si 1–3 dan señal usable: umbrales fijos pre-declarados (p. ej. eta > 0,6 → "pedir otra vista"; incertidumbre > 12 pp → "abstenerse"). Éxito = matriz de confusión supera azar en leave-one-sample-out.

Criterio único escrito antes: **error medio leave-one-sample-out < 10 pp y al menos una decisión no-"aceptar" con precisión > 60 %**.

**b) Decidir sobre 4 y 5**

- **4 (corregir desfase)**: SÍ, es el único camino físico con pendiente ~1 verificada. Implementar versión mínima (β por imagen con 3 ROIs) hoy; si no baja de 10 pp, documentar como "no resuelto".
- **5 (tres decisiones)**: SÍ, pero *solo* con regla experimental declarada y métrica de éxito escrita *antes* de ejecutar. El jurado valora honestidad sobre teatro; una regla simple y transparente gana a "siempre acepta".

**c) Diferenciador de la entrega**

**"Física interpretable sobre caja negra"**: mostrar que *entender* los dos fallos físicos (surcos en AsCast, rugosidad invertida en templadas) permite una regla de decisión simple (eta Otsu + corrección de desfase) que supera al random forest de 14 rasgos en leave-one-sample-out. No sobreafirmar: presentar el error residual honesto y el espacio de mejora (p. ej. 20 kV no disponible en banco).

**d) Cómo contar lo que no funcionó**

Tabla breve: *Hipótesis → prueba → resultado (cifra) → por qué falla físicamente*. Ej.: "Añadir rasgos sin rango → corr. 0,62 por imagen pero muestra AsCast 16→19,8 pp → los rasgos capturan textura de matriz, no carburo". El jurado ve rigor, no excusas.

**Dato decisivo que falta**: ¿cuántas ROIs manuales por imagen son factibles en 2 h? Sin eso, no sé si la corrección de desfase (4) es viable en el plazo.
