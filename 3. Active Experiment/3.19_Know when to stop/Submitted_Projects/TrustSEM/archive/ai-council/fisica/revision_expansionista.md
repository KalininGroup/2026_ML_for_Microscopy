[0m
> consejero · mimo-v2.6-pro
[0m
**1) La más sólida: E.** Única que audita la independencia (774 imágenes = 12 campos, no réplicas), advierte que la exploración con máscaras contamina cualquier evaluación ciega posterior, se niega a trasladar el rho de Otsu al random forest y excluye 20 kV de las acciones del sistema. Criterios escritos antes y "no demostramos una política fiable" como declaración explícita. Segunda: A, por señalar que falta una referencia independiente ("oscuro = carburo").

**2) Mayor punto ciego: C.** Propone estimar β con 3–5 ROIs manuales por imagen: eso inyecta etiquetas humanas —lo que A dice que falta— y borra la frontera sin fugas. Sus criterios (AUC>0,7; error<8 pp; precisión>60 %) son inverificables con 12 regiones y 3 muestras, y reengorda el ML cuando la evidencia dice que basta el tono. (B arriesga circularidad al anclar el umbral y medirlo contra las mismas máscaras.)

**3) Lo que pasaron por alto todos:** la asimetría de costes y el presupuesto de las tres acciones —cuántas vistas extra caben, cuánto cuesta abstenerse— sin lo cual "saber cuándo parar" no es una política; y que las 774 imágenes ya contienen las vistas contrafactuales, permitiendo simular la política secuencial sin nuevo microscopio.
