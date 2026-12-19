[0m
> consejero · nvidia/nemotron-3-ultra-550b-a55b
[0m
El promptazo tiene **tres problemas graves** y varias omisiones que sesgarán la ronda.

**1. "Sin éxito" es falso para la ambigüedad del bosque (B2).**  
El árbol dice: "B2 ambigüedad del bosque … con vista cara P2 pasa, P5 no (p 0,25): reconoce la muestra". El promptazo lo lista en "Ya probado como señal de duda, sin éxito" (línea 52-53). **Verificado**: P2 pasó (8,16 vs 13,20, p=0,002); P5 falló (p=0,25). **Inferido**: el promptazo confunde "no distingue regiones dentro de muestra" con "no sirve como señal de duda". Eso llevará a los agentes a descartar una señal que sí abstiene bien.

**2. P5 con p ≤ 0,10 y 12 regiones es estadísticamente impotente.**  
P5 permuta el riesgo **solo entre las 4 regiones de la misma muestra** (línea 167-168). Con n=4 por permutación, 20 000 sorteos dan una resolución de p ≈ 0,00005, pero la **potencia** para detectar un efecto real es casi nula. Las semillas 1-3 dieron p = 0,16 / 0,25 / 0,27 —**verificado**—. Pedir p ≤ 0,10 con este diseño garantiza falsos negativos. **Falta en el promptazo**: advertencia explícita de esta limitación y si se acepta p > 0,10 como "sugestivo".

**3. Los 5 ángulos replican la lista "Sin explorar" sin decirlo.**  
Líneas 120-123 enumeran 6 ideas sin explorar; las 5 primeras se asignan casi 1:1 a los 5 agentes (línea 9-10). **Verificado**: gpt↔acuerdo vista barata/cara, deepseek↔estabilidad ante perturbación, mimo↔bordes/islas, nvidia↔forma/tamaño, gemini↔ataque/aumento. **Inferido**: el promptazo presenta los ángulos como diseño fresco, pero son exactamente las ideas pendientes. Eso está bien, **pero debe decirse** para que los agentes sepan que no hay validación previa.

**Omisiones que engañan:**
- No se da el **IoU del RF**: 0,69 dentro / 0,59 entre muestras (línea 34). Clave para juzgar si "forma y tamaño de carburos predichos" (nvidia) tiene base.
- No se dice que el **techo con máscara es 6,0 pp** (línea 35) frente a 13,96 actual. Define el margen real.
- "Máximo 5 ejecuciones" (línea 78): ¿por agente o total? Si es por agente, 25 corridas totales; si total, 5 para 5 ángulos = 1 cada uno. **Desconocido**; debe clarificarse.
- La base `claude_code_r2.py` y `PLANTILLA.py` no están en el contexto adjunto; los agentes las leerán en el paso 1, pero el promptazo debería resumir qué devuelve `decidir` hoy (risk = ambigüedad media 4p(1-p)) para que propongan **cambios concretos en `risk`**.

**Cambios concretos (texto a agregar/quitar):**
1. Línea 52-53: **Borrar** "ambigüedad del bosque" de "sin éxito". Añadir: "Ambigüedad del bosque (B2): P2 pasa en bse_high (8,16 vs 13,20, p=0,002, 3 semillas), **P5 falla** (p=0,25; semillas 0,16/0,25/0,27) → distingue la muestra fácil, no regiones".
2. Línea 56-57: Añadir tras "Pocas señales…": "P5 permuta dentro de 4 regiones/muestra; con n=12 la potencia es muy baja. p ≤ 0,10 es exigente; se aceptará p < 0,20 como indicio si se replica en ≥ 2 semillas".
3. Línea 9-10: Cambiar presentación de ángulos por: "Ángulos = ideas 'Sin explorar' (líneas 120-123) asignadas a cada IA: gpt=acuerdo barata/cara, deepseek=estabilidad perturbación, mimo=bordes/islas, nvidia=forma/tamaño, gemini=ataque/aumento. No hay validación previa".
4. Añadir al final de la Pregunta (línea 60-62): "Recordad: P5 con ambigüedad dio p=0,25. Vuestra señal debe **mejorar ese p** o demostrar por qué no es posible con 12 regiones. Entregad: cálculo, sentido físico, resultado que la refuta, y cuántas ejecuciones usasteis (máx 5)".

**Dato decisivo que falta**: ¿el límite de 5 ejecuciones es **por agente** o **global**? Sin eso, los agentes no pueden planear.
