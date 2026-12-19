

1) **B** es la más sólida. Señala que el diagnóstico es casi una tautología (el corte óptimo se elige con la máscara, justo la información que falta en producción) y mira lo que puntúa de verdad: el riesgo de B va plano (0,33–0,53) mientras el error varía de ≈0 a 34 puntos; sin confianza que prediga el error no hay "know when to stop". Su "no" está mejor fundado que los "sí".

2) Mayor punto ciego: **A**. Refuta sobre las mismas 8 imágenes cuyas máscaras definen el corte óptimo que intenta predecir —circularidad—, y su listón (11,82) sale de la evaluación final ya vista. Además ignora confianza y parada, que es lo que se evalúa.

3) Pasaron por alto todas (D, solo en parte): que el éxito es error-coste-cobertura con tolerancia de 5 puntos en las paradas y "no descartar casi todo", no el MAE de fracción. Todas fijan refutación en MAE; ninguna ata su corte a la puerta de calidad ni a la cobertura. Corolario que casi todas incumplen: comparar contra 11,82/11,13/12,01 (evaluación final ya vista) en vez de 13,96 (desarrollo) contamina la evidencia; solo D respeta el protocolo.
