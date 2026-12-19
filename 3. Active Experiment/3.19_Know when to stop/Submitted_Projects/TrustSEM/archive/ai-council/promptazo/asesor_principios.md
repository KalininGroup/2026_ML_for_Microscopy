[0m
> consejero · deepseek-v4-pro
[0m
El promptazo no está bien planteado y, tal como está, la ronda producirá sobre todo ruido y falsos negativos.

**Qué está mal o engaña.** La pregunta pide señales que distingan regiones *dentro* de una muestra, pero la evidencia ya contenida en el propio documento sugiere que eso es casi inalcanzable: la señal más natural (ambigüedad del bosque, 4p(1-p)) pasa P2 en bse_high (8,16 vs 13,20 pp) pero fracasa en P5 (p=0,25) porque identifica la muestra fácil (Q980_0h), no las regiones. Inferido: con 4 regiones por muestra, la variación dominante es entre muestras (estado de preparación), no dentro de ella; el margen real de señal intrasujeto es mínimo. Pedir "dentro de muestra" como objetivo central es pedir justo lo que el sistema tiene menos capacidad de distinguir, y descarta una señal útil para el reto real (la generalización a especímenes nuevos *es* distinguir muestras).

**Los límites con 12 regiones.** P5 con p ≤ 0,10 permuta el riesgo entre las 4 regiones de cada muestra: solo 24 configuraciones por grupo. Con n efectivo = 3 muestras y regiones no independientes (el propio preregistro lo admite: p optimista), ese umbral es inalcanzable salvo ordenación casi perfecta; las 5 ejecuciones por IA (×5 IAs ×2 señales ≈ 10 señales totales) agravan el problema de comparaciones múltiples que el texto dice querer evitar, sin corregirlo (esperaríamos ~1 falso positivo por azar solo en P5).

**Ángulos.** Deepseek (perturbar), mimo (bordes/islas) y nvidia (forma/tamaño) son señales calculables sin máscara y con sentido físico; son las únicas viables. El ángulo de gpt (acuerdo vista barata/cara) exige la vista cara, que es justo lo que se decide si pedir: circular, y contradice "calculable sin máscara" a bajo coste. El de gemini (ataque químico y aumento) no es una señal de la imagen sino covariables conocidas; llevará a "descubrir" diferencias Nital/Vilella que no responden a la pregunta.

**Qué falta.** Un criterio de adopción explícito en RONDA-PRUEBAS.md: las IAs no saben qué resultado es "útil" (el preregistro sí define P2 como regla, pero no se traslada). Falta decidir si "solo distingue muestras" es un resultado válido (debería serlo).

**Cambios concretos.** (1) Reformular la pregunta para aceptar señales que distingan muestras, con P5 como "deseable, no puerta". (2) Sustituir p ≤ 0,10 en P5 por un umbral alcanzable o declarar P5 descriptivo. (3) Corregir comparaciones múltiples sobre las ~10 señales totales. (4) Quitar los ángulos gpt y gemini. (5) Añadir el criterio de éxito de la ronda.

**Dato decisivo faltante:** el criterio de adopción que las IAs deben alcanzar.
