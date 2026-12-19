# Interpretación — Tarea 2 (SaulCr0c0)

Sobre `salida_t2/error_vs_coste.png` y `error_por_especimen.png` (banco **interno**; los números entre paréntesis son los de la figura/tabla):

1. **Ningún método gana a elegir regiones al azar a igual coste.** La curva gris (pagar la foto cara en *k* regiones al azar) va por debajo o iguala a todos los puntos a coste comparable; E parece quedar por debajo de la curva (12,79 pp), pero eso **no es comparable**: acepta solo el 17 % de las medidas y sobre las que acepta se equivoca 25,1 pp. *(verificado)*
2. **Pagar la foto cara no compensa.** Pasa de 13,96 a 13,20 pp (0,76 pp) multiplicando el coste por ~25, y en AsCast incluso empeora (15,9 → 17,2 pp). Con 3 especímenes, una diferencia de 0,76 pp puede ser ruido. *(verificado el número; inferido que no compensa)*
3. **El espécimen más difícil es AsCast** (45,4 % de carburo real): ningún método baja de 14,8 pp ahí, mientras que en Q980_0h_WC (32,5 %) B baja a 10,5 pp con la foto barata y 9,3 con la cara. *(verificado)*
4. **El error cambia mucho según el espécimen** (10,5–16,0 pp con el método principal) y eso es lo que domina el resultado global, más que la vista que se use. *(verificado en la tabla; inferido el motivo)*
5. **C y D son peores que el control «media de entrenamiento» (15,36 pp)**: 15,46 y 15,69 pp; no aportan nada y además C no acepta ninguna medición (cobertura 0 %). *(verificado)*
6. **Saber abstenerse no ayuda:** A acepta solo el 8 % de las medidas y sobre esas se equivoca 51,1 pp; su riesgo más bajo coincide con sus peores errores. Es la misma conclusión ya medida en el proyecto (las señales de riesgo no predicen el error). *(verificado en los datos; inferido que se extiende)*
7. **Para el resumen del reto:** lo defendible es B con la foto barata (13,96 pp, coste 1×, cobertura 100 %), declarando que la foto cara no aporta ganancia demostrada y que el error depende sobre todo del espécimen. *(inferido)*
