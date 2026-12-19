[0m
> consejero · claude-sonnet-5-5
[0m
**Ejecutor: qué se puede hacer de verdad con 1 persona, CPU y ~24 h**

**Aviso previo:** el prompt dice "3 personas" y el contexto dice "una persona y asistentes de IA". No sé cuál es la correcta. Planifico para una persona.

**a) Orden y criterios (escribirlos en un archivo antes de correr nada)**

1. **Idea 1, "dos tonos" sobre el error del random forest (RF).** Es lo único con camino claro y barato.
   - Lunes por la mañana: calcular eta de Otsu por imagen y correlacionarlo con el error del RF por imagen, con las 12 regiones y validación dejando una muestra fuera. Son unas 20 líneas, ejecutadas con `caja.sh ... banco`.
   - Criterio escrito: se sostiene si rho ≤ -0,4 y el signo se repite en 3 de 3 muestras.
   - Riesgo: con 12 regiones y 3 muestras, la señal puede ser solo la identidad de la muestra. Esto ya le pasó a otras reglas.
   - No la valides con la prueba apartada. Ya se usó y no sirve para elegir.
2. **Idea 3, quitar surcos y usar lisura.** Tiene camino, pero es más trabajo (filtro morfológico más rasgo de textura). Dale un tope de 3 h.
   - Criterio: mejora el error leave-one-sample-out por debajo de 11,82 pp **sin empeorar ninguna muestra**. Esto último es lo que falló con los rasgos sin rango (16,0 a 19,8).
3. **Idea 2, BSE a 20 kV.** No requiere código nuevo, solo redactar la recomendación con las cifras que ya existen. Todo ese análisis usó Otsu, no el RF.

**b) Ideas 4 y 5**

- **Idea 4: descartar.** No tiene forma concreta de estimar el desfase, y el único resultado a favor es la pendiente ~1 dentro de la imagen, medida con máscaras. Sin máscara en producción, no hay camino. Se cuenta como hipótesis futura.
- **Idea 5: sí, pero etiquetada "experimental, no validada"**, con una condición. El programa debe emitir una de las tres decisiones con una regla fija, declarada antes de ver resultados. El informe debe decir explícitamente que no supera al azar. Un programa que siempre acepta no cumple el reto. Una decisión honesta y débil es mejor que ninguna, siempre que no se venda como robusta.

**c) Diferenciador**

Yo elegiría **la recomendación de vista, basada en física y marcada como hipótesis**. Sería: "BSE a 20 kV reduce el error de conteo con Otsu de 12,4 a 5,0 pp, y gana en pareado en el 68 % de 92 pares, salvo en AsCast (50 %)". Esa excepción es lo más interesante porque se explica con los surcos. Une los dos modos de fallo (surcos frente a matriz rugosa) con una acción concreta.

Límites que hay que decir: usa Otsu y no el RF, solo hay 12 campos, y el banco no ofrece 20 kV, así que no hay verificación dentro del banco.

**d) Cómo contar lo que no funcionó**

Una tabla corta con tres columnas: regla, criterio escrito antes, resultado. Incluye la señal que pasó en interno y falló en 24 imágenes nuevas (p=0,22). Los fallos son evidencia de robustez, porque muestran que no ajustaste con el espécimen retenido.

**Dato que falta:** cuántas horas reales de cómputo y de trabajo humano quedan. Si son menos de 8, haz solo la idea 1, la idea 5 y la redacción.
