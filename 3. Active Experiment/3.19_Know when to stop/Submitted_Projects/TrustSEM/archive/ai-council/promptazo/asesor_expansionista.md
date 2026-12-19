[0m
> consejero · mimo-v2.6-pro
[0m
El promptazo infravalora lo que ya está ganado y orienta la ronda hacia el único resultado que casi seguro saldrá en blanco. Cambios concretos al final.

**1. A3 (12,01 pp) es el mejor número del árbol y está enterrado.** Verificado: supera a la base (13,96) y a la vista cara (13,20) sin coste 25x. Su defecto verificado es que no sigue las regiones dentro de la muestra (19,4 / 10,4 / 6,2), pero el promptazo solo prohíbe repetirlo "tal cual"; ningún ángulo de la ronda lo ataca. Arreglar A3 (p. ej. filtrando islas por forma/tamaño, o por ataque químico) es la vía con más valor potencial y la ronda la deja huérfana.

**2. P2 ya es un resultado vendible y el promptazo lo trata como fracaso.** Verificado: p=0,002 y se mantiene en las tres semillas (8,29/8,12/8,13 vs ~13,2 al azar); P5 falla (p=0,25), sí, pero el desglose es valioso: ~4 pp de la mejora vienen de identificar la muestra fácil y ~1 pp (no distinguible del azar) de elegir regiones. Inferido: una política jerárquica (primero muestra, luego región) es un producto distinto y está sin explorar. El externo descriptivo (aceptar 6/12 → 5,67 pp frente a 9,45 constantes) apunta en la misma dirección; no valida nada, pero es material de narrativa.

**3. El promptazo ignora la entrega.** Video de ~2 min, resumen de 1-2 páginas, README, 17 dic; rúbrica: comprensión, significado físico, robustez. Los cinco ángulos (bordes, forma, perturbación, acuerdo barato-cara, ataque) son justo las historias físicas del video. La ronda solo pide p-valores: debería pedir también, por ángulo, una frase de significado físico y una tabla región-a-región que alimente el resumen. Ese material vale incluso si toda señal falla.

**4. P5 con p <= 0,10 y 12 regiones es un objetivo casi inalcanzable.** Verificado: n efectivo = 3 muestras; la permutación dentro de muestra solo baraja 4 regiones. Inferido: la ronda producirá cinco "no pasa" y se leerá como que nada sirvió. Solución: declarar P5 exploratorio y exigir **tamaño de efecto** por región/muestra (pp de diferencia entre aceptadas y permutado), no solo p.

**Cambios concretos:**
- Añadir tras la pregunta: "Además, para cada señal, entrega una tabla por región y una frase de significado físico para el resumen del reto."
- Añadir: "P5 es exploratorio: reporta el tamaño de efecto aunque p > 0,10."
- Añadir un sexto foco o una nota: "A3 (GMM, 12,01) es el mejor método conocido; si tu ángulo lo mejora o explica por qué falla dentro de la muestra, eso también vale."
- Quitar "Sirve solo si P5 tiene p <= 0,10" como criterio único de utilidad.

**Dato decisivo que falta:** si las 4 regiones de cada muestra tienen errores verdaderos heterogéneos. Sin eso no se sabe si P5 tiene potencia alguna; nadie lo ha medido.
