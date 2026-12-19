[0m
> consejero · claude-sonnet-5-5
[0m
**EL EJECUTOR: juicio del promptazo (300-450 palabras)**

**Veredicto:** el promptazo sirve como ronda de descarte. No sirve como ronda que "produzca algo útil" con 12 regiones. Hay que decir esto de entrada, porque el límite P5 p<=0,10 es casi inalcanzable.

**1. El P5 no puede salir con 4 regiones por muestra (verificado por aritmética).**
- Permutar el riesgo dentro de 4 regiones da 24 órdenes por muestra, y 24³ ≈ 13.824 en total.
- El mejor caso posible aún depende de cuántas combinaciones empaten.
- Las semillas dieron p=0,16-0,27 con una señal que ya ordenaba algo.
- Con 5 ejecuciones y 5 ángulos, el azar solo ya produce falsos "pasa". El promptazo avisa de esto, pero no exige corregirlo.
- **Añadir:** "Reporta P5 de la ejecución declarada de antemano, no la mejor de las 5. Si usas varias, di cuántas veces P5 <= 0,10 y aplica Bonferroni (p <= 0,02)."

**2. Falta el criterio de éxito intermedio (inferido).**
- Cualquier señal nueva que falle P5 se reporta como "no funcionó". Eso es información casi nula.
- **Añadir:** que cada IA también reporte Spearman por grupo (los 6 valores, como en el promptazo) y el signo en cuántos grupos acierta. Así se ve si hay tendencia, aunque no haya p.

**3. Qué sobra o engaña.**
- El árbol y las dos veces que se repite "no lo repitas" son largos. Contienen la prueba externa "ya vista", que el promptazo dice que no debe entrar, y aun así aparece en el contexto. Quítala del adjunto.
- "Proponer DOS señales calculables sin máscara" choca con "máximo 5 ejecuciones" y con el ángulo asignado. **Aclara** que una señal = una ejecución, y que no se reajustan hiperparámetros entre ejecuciones.
- El promptazo no avisa del riesgo de fuga: normalizar por rango "dentro de la imagen" es legítimo, pero perturbar la imagen o elegir el aumento óptimo usando el error de la muestra de prueba no lo es. Añade esa frase.

**4. Ángulos.**
- **gpt** (acuerdo barata/cara): requiere pedir la vista cara en las 12 regiones. Eso cuesta 25x, así que se prueba en el banco, pero no sirve como política. Dilo.
- **deepseek** (perturbaciones) y **mimo** (bordes/islas): baratos y razonables. Son los que más probabilidades tienen de ejecutarse bien el lunes.
- **nvidia** (forma/tamaño): comparar contra el entrenamiento con 2 muestras es frágil. Es el ángulo más débil.
- **gemini** (ataque químico): con 2 ataques x 2 aumentos por muestra, cada grupo tiene 2 regiones por celda. No hay potencia estadística. Pídele que lo plantee como diagnóstico descriptivo.

**5. Dato decisivo ausente.** No se dice cuánto tarda una ejecución del banco en CPU. Si son varios minutos, 5 ejecuciones x 5 IAs es viable. Si son decenas de minutos, hay que bajarlas a 3.

**6. Cambio concreto de primer paso:** que cada IA haga como primer paso del lunes, antes de escribir código, calcular su señal sobre las filas ya generadas del banco interno. Solo si el Spearman por grupo sale positivo en 4 o más de 6, que gaste una ejecución completa.

**Sin camino claro:** distinguir regiones dentro de una muestra con 4 puntos. Que lo reconozcan como resultado válido.
