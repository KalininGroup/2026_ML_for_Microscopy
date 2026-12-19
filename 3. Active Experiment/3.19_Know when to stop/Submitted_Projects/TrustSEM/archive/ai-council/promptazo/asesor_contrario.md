[0m
> consejero · gpt-6-astra
[0m
**El fallo grave es convertir una búsqueda adaptativa en una prueba de validez.**

**Verificado en el texto, no reproducido:** cinco IAs pueden proponer DOS señales y realizar cinco ejecuciones cada una; todas reciben resultados sobre las mismas 12 regiones de tres muestras. **Inferido:** seleccionar por P5 ≤ 0,10 favorece hallazgos fortuitos. Prohibir máscaras durante inferencia no impide ajustar indirectamente al espécimen retenido mediante sus resultados.

**Agregar:** «Prerregistrar fórmula, signo, parámetros, cobertura y criterio antes de ejecutar. Las cinco ejecuciones son un presupuesto computacional, no cinco oportunidades de selección. Registrar todas las variantes y cambios. El coordinador evaluará la multiplicidad de toda la ronda; ningún resultado constituye confirmación».

### P5 está sobreinterpretada y subespecificada

**Verificado:** las mismas regiones reaparecen en grupos con distintos entrenamientos. Falta el dato decisivo: cómo implementa P5 las permutaciones, la agregación y los empates. Debe preservar la dependencia entre predicciones de una misma región. Además, aumento y ataque diferencian las cuatro regiones: su intercambiabilidad no está justificada.

**Quitar:** «Si no pasa: el efecto de P2 es identificar la muestra fácil».

**Sustituir por:** «No se detectó señal intramuestra con esta prueba; eso no demuestra su ausencia ni identifica por sí solo el origen del efecto».

P5 ≤ 0,10 tampoco garantiza utilidad: exigir magnitud de mejora, cobertura por muestra y errores de aceptación. Mantener 50 % como evaluación exploratoria no demuestra que se evita descartar demasiado.

### Los ángulos no son independientes ni igualmente ejecutables

- **GPT:** el acuerdo barata–cara exige comprar la cara. No puede justificar retrospectivamente esa compra; solo evaluar fiabilidad después de adquirirla.
- **Deepseek:** perturbaciones se solapan con ruido y estabilidad ya probados. Exigir diferencia explícita.
- **MiMo y NVIDIA:** bordes, islas y morfología se solapan; pueden confundir microestructura legítima con fallo. La calibración espacial es desconocida: no admitir tamaños físicos.
- **Gemini:** con cuatro regiones por muestra, separar ataque y aumento deja evidencia escasa; no venderlo como validación independiente.

**Agregar:** «Declarar observaciones disponibles, momento de decisión y coste acumulado; mantener fija la fracción base para comparar señales».

### Hay inconsistencias operativas y de alcance

**Verificado:** «25x» simplifica indebidamente costes: el oficial distingue dwell bajo de 0,3/0,5 y alto de 10, cobrando ambas vistas. El interno entrena con una muestra; el oficial, con dos. No presentar sus resultados como equivalentes.

Modificar solo `risk` no especifica cómo implementar adquisición adicional. Aclarar interfaz y resolver el conflicto entre `mkdir` y las reglas generales de comandos. Las 25 líneas deben ser resumen, no sustituir registros completos.

**Veredicto:** sirve como exploración acotada, no como filtro de «funciona/no funciona». Sobran conclusiones categóricas; faltan un protocolo estadístico común y una separación explícita entre diagnóstico, adquisición y aceptación.
