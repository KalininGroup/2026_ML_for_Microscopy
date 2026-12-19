

Lo infravalorado está en vuestra propia tabla: B barata y el no supervisado (GMM por imagen) fallan en direcciones opuestas. AsCast/Overview/Nital (verdad 41): B da 31, GMM 52; AsCast/Detail/Vilella (46): 37 y 52; Q980_9h/Overview/Nital (21): 37 y 21. El promedio simple de ambos acierta donde el otro falla y solo se hunde de verdad en AsCast/Detail/Nital (inferido de la tabla). Si lo que probasteis sin éxito fue "mezclar con la media" —es decir, con la constante 14,26—, esta mezcla distinta no está probada. Es lo primero que haría: cuesta minutos, se valida solo en pliegues de desarrollo y jamás se eligen pesos con la tabla final.

Segundo: el techo no está en el bosque, está en el corte. El diagnóstico con máscaras da 4,1 puntos solo con intensidad suavizada y 2,5 con B entrenado en el mismo espécimen, frente a 11,82 reales (verificado vuestro; atribuir ese margen al umbral de 0,5 es inferido). Ese margen es el mensaje central: el problema es cuándo parar, no qué modelo. Un corte global distinto de 0,5, fijado únicamente con especímenes de entrenamiento, es ajuste legítimo y barato.

Tercero: el coste es el gancho más fácil de vender. 25 veces más caro el dwell alto por 0,7 puntos (11,82 → 11,13). Conclusión valiente y defendible: si "pedir otra vista" es dwell alto de lo mismo, la política óptima puede ser casi nunca escalar y gastar el presupuesto en abstención, justo lo que pide el reto ("reconocer los casos difíciles, no descartar casi todo").

Cuarto: aunque las 5 reglas de escalada empataron con el azar, el riesgo sirve para el eje de cobertura. Todo lo que supera 0,42 de riesgo son errores de 11-22 puntos: cubre 5 de los 6 peores. El desastre de 34 puntos (AsCast/Detail/Nital, riesgo 0,39) se escapa — díganlo tal cual.

Con las horas que quedan, en orden: (1) mezcla B+GMM en desarrollo; (2) curva de error frente al corte; (3) gráfica de cobertura por riesgo frente a abstención aleatoria a igual presupuesto; (4) vídeo y memoria con el triángulo 0,7 puntos / 25× coste / techo 4,1. Las 774 imágenes extra, que ya fallaron como entrenamiento: a lo sumo una figura de desplazamiento de dominio, o ninguna.

Falta un dato decisivo: qué entrega realmente "pedir otra vista" en el protocolo. Y honestidad obligada: AsCast/Detail/Nital (62 contra 27-28 de todos los métodos) sugiere que también la máscara —aproximada— merece una nota de sensibilidad, nunca una excusa.
