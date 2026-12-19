# Árbol gpt_a — rama A

## Alcance y presupuesto
Solo banco interno; no se consultan resultados externos. Base A2: 13,96 pp (antecedente,
no ejecución propia). Se conserva semilla 12345, bse_low, sin datos extra ni contracción.
Límite conservador: 5 ejecuciones (CONTEXTO), 60 minutos; cerrar tras dos nodos consecutivos
sin avance. No ajustar números o semillas. Cada nodo cambia una sola decisión del padre.
Antecedente mimo2: mezcla 50/50 Otsu, 13,27 pp, dispersión 0,50 y correlación −0,04
(cifras comunicadas por el usuario; su ARBOL solo contiene el prerregistro). No se repite.

## A-gpt-01 — prerregistro
- Padre: A2.
- Cambio único: `class_weight=None` en vez de `balanced`; fracción sigue siendo media(p>0,5).
- Física: el área requiere preservar la frecuencia observada de las fases. Balancear clases
  altera el coste de falsos positivos y negativos y podría desplazar la frontera del carburo.
- Hipótesis: conservar las frecuencias de entrenamiento reduce el sesgo de área transferido.
- Refutación/avance: no avanzar si MAE no baja al menos 1 pp (≤12,96) o si alguna muestra
  empeora >2 pp frente al padre. La hipótesis de sesgo se examinará con errores con signo.
- No se aprende nada de las etiquetas de prueba; se usan solo para el diagnóstico posterior.
- Resultado propio: MAE 15,42; cobertura 1; coste medio 419430; AsCast 21,79,
  Q980_0h_WC 11,31, Q980_9h_AC 13,17 pp. Dispersión 0,26; correlación +0,10.
- Diagnóstico verificado en `nodo_01/filas.csv`: AsCast subestimado en las 8 filas;
  Detail_Nital tiene errores con signo −43,76 y −39,81 pp. Q980_9h_AC_Detail_Nital
  cambia de 20,83 % a 47,09 % entre evaluaciones de la misma imagen (verdad 27,84 %).
  Q980_0h_WC cambia de subestimación en sus 4 primeras filas a sobreestimación en las otras 4.
- Inferido: domina la transferencia del nivel aprendido, no una simple corrección universal
  de falsos positivos. Desconocido: cuánto de ese sesgo introduce el corte duro de probabilidad.
- Decisión: no avanza (empeora 1,46 pp frente a A2). Un hijo diagnóstico para aislar el corte;
  si tampoco avanza se cierra esta vía. Ejecuciones propias: 1.

## A-gpt-02 — prerregistro
- Padre: A-gpt-01.
- Cambio único: fracción = media(p), en lugar de media(p>0,5). Bosque sin balancear intacto.
- Física: sumar ocupaciones probabilísticas estima área esperada, sin convertir cada píxel
  ambiguo en una decisión binaria. Puede evitar que muchos píxeles cercanos a 0,5 cambien
  conjuntamente de fase por una pequeña deriva de contraste entre especímenes.
- Motivación del diagnóstico: el mismo campo cambia fuertemente de fracción según el
  entrenamiento; se prueba si discretizar amplifica esa dependencia.
- Refutación/avance: MAE debe bajar ≥1 pp frente a 15,42 y ninguna muestra empeorar >2 pp
  frente a 21,79 / 11,31 / 13,17. Se informará también contra A2: superar al padre malo
  por sí solo no justifica adoptar el candidato. No se calibran probabilidades con prueba.
- Hallazgo: MAE ≤12 sin empeorar ninguna muestra frente a A2; entregar sin pulir.
- Resultado propio: MAE 15,53; cobertura 1; coste medio 419430; AsCast 21,10,
  Q980_0h_WC 11,89, Q980_9h_AC 13,60 pp. Dispersión 0,26; correlación −0,06.
- Diagnóstico verificado en `nodo_02/filas.csv`: AsCast sigue subestimado en las 8 filas;
  Detail_Nital tiene errores −41,56 y −39,28 pp. Q980_9h_AC_Detail_Vilella se sobreestima
  +9,04 y +26,63 pp (padre: +3,97 y +25,76); Q980_0h_WC_Overview_Nital llega a +24,84 pp.
  Promediar probabilidades mejora AsCast 0,69 pp pero empeora las otras muestras 0,58 y 0,43 pp.
- Inferido: la discretización no explica por sí sola la deriva; promediar probabilidades
  no calibradas entre muestras tampoco recupera una ocupación física fiable.
- Decisión: cerrar tras dos nodos consecutivos sin avance. Sin hallazgo. Ejecuciones propias: 2.

## Entrega y árbol final
```text
A2 — 13,96 pp (referencia, no reejecutada)
├── mimo2: mezcla Otsu 50/50 — 13,27 pp (antecedente del usuario, no repetido)
└── A-gpt-01: sin class_weight — 15,42 pp; no avanza
    └── A-gpt-02: media(p) — 15,53 pp; no avanza; vía cerrada
```
- Mejor nodo propio por MAE: A-gpt-01, pero NO se recomienda sustituir A2.
  `candidato_gpt_a.py` conserva ese nodo como artefacto negativo, no como método mejorado.
- Dos nodos nuevos y dos ejecuciones propias del banco, incluidos ambos fallidos. El antecedente
  mimo2 representa otro nodo ajeno: tres nodos en esta continuación contando ese antecedente.
- Comandos ejecutados: `trabajo-3.19/caja.sh arbol_gpt_a banco borradores/arbol_gpt_a/nodo_01.py`
  y `trabajo-3.19/caja.sh arbol_gpt_a banco borradores/arbol_gpt_a/nodo_02.py`.
- Verificado: ambos bancos terminaron; 24 filas por nodo (12 regiones evaluadas dos veces,
  no 24 regiones independientes); cobertura 100 %, solo bse_low, sin coste adicional.
  Paradas erróneas/todas: 0,71 y 0,79; como se acepta todo, el denominador de aceptadas coincide.
- Problema principal: fracciones que dependen mucho del entrenamiento y apenas siguen las regiones;
  el error con signo cambia entre evaluaciones de una misma región. AsCast sigue gravemente subestimado.
- Inferido: eliminar el balanceo no resuelve la transferencia de prevalencia/contraste; la media
  de probabilidades tampoco elimina esa dependencia. No se ha separado causalmente cada mecanismo.
- Desconocido: calibración fuera de estos especímenes, robustez a otras semillas y frente a nuevas
  imágenes. No se consultaron resultados externos ni se ensayaron nuevas puertas de riesgo.
- Rama no seguida que podría explorar otro: representar intensidades respecto a dos centros de fase
  estimados por imagen, conservando su masa relativa y la textura espacial; entrenar la identidad
  de fase solo con entrenamiento. Es distinto de mezclar Otsu o elegir un grupo GMM como salida.
  Prerregistrar antes de probar; no afirmar que resuelve el problema.
- Significado físico: **preservar las frecuencias de entrenamiento y sumar probabilidades no basta
  para medir el área de carburos cuando la representación cambia de significado entre especímenes.**
