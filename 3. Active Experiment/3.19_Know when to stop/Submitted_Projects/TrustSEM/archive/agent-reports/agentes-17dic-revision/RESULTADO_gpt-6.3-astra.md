# TrustSEM · Autonomía: ¿cuántas decisiones puede cambiar otra vista?

**Dictamen.** Hay una contribución adicional: una cota conjunta de coste, cobertura y paradas erróneas. En los 136 pares, **N1 con la vista barata acierta 59 veces; ni eligiendo con las etiquetas la mejor vista de B se superan 37**. La política interna de B pidió la vista cara en 3 de los 4 casos rescatables, pero solo aceptó 1. Hay margen para mejorar la decisión final; no hay un selector fiable demostrado.

**Alcance.** [C] comprobación aritmética o documental; [E] análisis exploratorio posterior; [H] hipótesis sin ejecutar; [?] desconocido. Solo resultados guardados; sin entrenamiento, ajuste, evaluaciones nuevas ni repetición de la prueba apartada. Rutas relativas a `trabajo-3.19/` salvo `contexto/`, `repos/` y `figuras/`; `R/nombre` = `resultados/nombre/filas.csv`.

MAE = error absoluto medio de la fracción de área en puntos porcentuales (pp); acierto = error ≤5 pp respecto a máscara aproximada. B = bosque por píxel; N1 = dos modos de gris, **incluida** su reserva (media de entrenamiento). BSE y SE: electrones retrodispersados y secundarios; *dwell* = tiempo por píxel. El coste es comparativo, no tiempo real ni dosis.

Tres muestras, 12 campos. Interno: entrena con una muestra, 24 filas, cada campo dos veces. Apartado: entrena con dos, 12 campos ya vistos en desarrollo. Robustez: otras condiciones de esos mismos campos. N1 se diseñó viendo las máscaras (`PREREGISTRO-N1-CONFIRMACION.md:2–4`). Ninguna cifra acredita transferencia a muestras nuevas.

## 1. Cuánto compra la segunda BSE [C]

Fuentes: `R/claude_code_r2_R2-1`, `R/claude_code_r2_alta`, `R/robustez`, `R/robustez_n1`. Coinciden orden, región y referencia internos. En robustez coinciden los 277 identificadores y referencias; sin duplicados por muestra × instrumento × kV × aumento × ataque × tipo × dwell. Quedan 136 pares con igual referencia, 5 altas sueltas. Promedios por fila como en H-C.

|Serie|MAE baja|MAE alta|Mínimo por fila|Ganancia máxima|Alta mejora / empata / empeora|
|---|---:|---:|---:|---:|---:|
|Interno B|13,96|13,20|12,66|1,30|15 / 0 / 9|
|136 B|11,88|12,39|10,85|1,03|52 / 0 / 84|
|136 N1|9,50|10,11|8,17|1,33|49 / 19 / 68|

Para errores L (baja) y H (alta), el oráculo conoce la respuesta: su ganancia es la media de `max(L−H,0)`. Sustituir **siempre** resta también `max(H−L,0)` (media 1,54 B; 1,94 N1): saldo −0,51 y −0,61 pp. A cobertura completa, la baja domina en coste y MAE a la sustitución sistemática en estos pares, no en el interno.

La cota <2 pp cumple H-C en promedio. Dando igual peso a cada muestra es 1,02 B y 1,35 N1. Por muestra (AsCast / Q980_0h_WC / Q980_9h_AC; 46/46/44 pares): B 1,91/0,99/0,14; N1 0,92/0,67/**2,46**. No es un límite por muestra ni por región.
El techo vale para **escoger** entre dos predicciones fijas del mismo estimador, sin abstención. No acota fusión, estimaciones revisadas ni SE baja/alta, permitidas por `contexto/05_reto_oficial.md:91`. La fusión registrada SE+BSE de `PREREGISTRO-CAMINOS.md:6–14` dio 15,28 pp internos; no evalúa SE como acción selectiva.

### Presupuesto y parada temprana

`autonomia_hc_ha.py:18–24` **sí** cobra `1+25k/n` con k real. Interno: coste medio bajo 419 430,4 (314 572,8 o 524 288), alto 10 485 760. Para k=2/6/12/24: 3,083/7,25/13,50/26 unidades. En robustez 25 es un supuesto normalizado: los CSV solo indican bajo/alto.

Para **exactamente** k sustituciones se suman las k mayores diferencias L−H; el MAE esperado al azar es `media(L)−(k/n)·media(L−H)`. Interno k=2: 13,64 vs 13,90. Para **hasta** k se omiten ganancias negativas: la curva óptima se aplana; no obliga a empeorar al agotar presupuesto. Pedir a todos y poder conservar la baja es otra acción.

[E] Con el presupuesto H-C del 10 % (14/136, coste 3,57), las 14 mayores mejoras suman el **58 %** de la ganancia posible en B (MAE 11,29 vs azar 11,94) y **92 %** en N1 (8,28 vs 9,57). Margen medio pequeño, concentrado. Seleccionarlas exige conocer los errores; no es una regla de parada.

## 2. Cota conjunta a la tolerancia del reto [E, recuento exacto]

Cruce de `error_pp ≤ 5` en los mismos CSV. «B o N1» permite escoger cualquiera de las salidas guardadas en cada vista, sin combinarlas; no se cobra cómputo. Es una cota retrospectiva, no un método nuevo. [Figura en inglés](figuras/rescates.svg).

|Salidas disponibles|Ambas vistas aciertan|Solo baja|Solo alta (rescate)|Ninguna|Máxima cobertura sin error >5 pp|
|---|---:|---:|---:|---:|---:|
|Interno B|3|0|4|17|7/24|
|136 B|23|6|8|99|37/136|
|136 N1|55|4|10|67|69/136|
|136 B o N1|70|6|14|46|90/136|

Sean G los aciertos disponibles en baja, R los rescates, m las aceptadas y k el máximo de altas. **Paradas erróneas ≥ `max(0, m−G−min(k,R))`**. Solo se pueden añadir k aciertos y nunca más de R. Con etiquetas se alcanza: adquirir primero rescates, aceptar aciertos y completar m si hace falta. Dividir por m>0 o por n da las dos tasas agrupadas. No presupone cuotas por muestra.

Ejemplo: con 109/136 aceptadas (80,1 %), incluso sin límite de gasto quedan al menos **72/109** errores B, **40/109** N1 y **19/109** permitiendo ambos. N1 podría tener MAE 4,57 en las 109 mejores tras elegir vista y aun fallar en 36,7 %. Un MAE <5 no garantiza mediciones fiables.

La adquisición y la abstención no son intercambiables: con N1, abstenerse perfectamente en baja permitiría 59 aciertos sin errores; comprar justo 10 rescates elevaría ese máximo a 69 (coste 2,84). Para los otros 67 solo abstenerse evita la parada errónea. Las 14 mayores ganancias de MAE rescatan **7 de 10**: optimizar MAE y rescatar casos no es lo mismo.

**Oportunidad sin nueva exposición:** en baja aciertan ambos estimadores en 12 pares, solo B en 17, solo N1 en 47 y ninguno en 60. Elegir perfectamente entre ambos daría 76 aciertos y MAE 6,47; con las cuatro salidas, 90 y 5,25. Desde N1 barata (9,50), el margen de elegir estimador es 3,04 pp, frente a 1,33 por elegir dwell. Falta saber **cuál** elegir. No inferirlo del desacuerdo refutado.

El contraste es descriptivo y depende de la mezcla: en Q980_0h B ya acierta 23/46 en baja frente a 17/46 N1. En interno N1 barata acierta 13/24 (`R/raiz_n1_interno`), sin independencia. En el apartado B acierta las mismas 3/12 con ambas vistas: **cero rescates**, pese a mejorar el MAE 11,82→11,13. Así, aceptar 7 obliga a ≥4 errores (`contexto/02_experimentos.md:82–86`).

## 3. Dónde se pierden los rescates [C/E]

`candidatos/claude_code_decide.py:29–49`: compara la separación de grises con la mediana de entrenamiento por vista. Decide por región, a diferencia de la asignación por lotes del ejemplo oficial. `R/claude_code_decide_interno`: las 24 fracciones finales y costes concuerdan con la vista usada y el cargo acumulado.
- Acepta directamente 10 (9 erróneas). Pide alta 14 veces: acepta 3 (2 erróneas) y se abstiene 11, incluidas **4 altas correctas**. El 79 % del gasto adicional termina en abstención; esto no implica que fuera evitable antes de mirar.
- De los 4 rescates internos de B, acepta uno (fila 8: Q980_9h Overview Nital, 7,05→4,29), rechaza dos tras adquirir (9 y 22) y para demasiado pronto en otro (23). La misma región de la fila 8, con otro entrenamiento, también se acepta pero pasa de 26,83 a 24,14 (16). Filas con cabecera en los tres CSV internos de B.
- En las 13 aceptadas, cambiar de vista aporta en total 2,41 pp de reducción, **0,19 pp por aceptada** (14,52→14,34). La selección queda mal orientada: el error final en las 11 rechazadas es 11,41. No se deduce que debieran aceptarse todas.
- AsCast / 0h / 9h: acepta 7/8, 4/8, 2/8; MAE aceptado 17,78/8,38/14,22; errores 7/7, 3/4, 1/2. Coste medio 15,58×. La política supera el mínimo de cobertura (13/24), no el criterio de ventaja frente al azar (`PREREGISTRO-DECISION.md:18–30`).

## 4. Errores y matices que corregir antes de publicar

1. **Agregación.** `diagnostico_decide.py:58–78` agrupa aceptadas: 14,34 vs azar simulado 13,77, p=0,671; 11/13=84,6 % erróneas y 11/24=45,8 % del total. El protocolo oficial promedia primero por muestra (`repos/michack3-reliable-sem/src/reliable_sem/benchmark.py:30–82`): **13,46**, **75,0 %** y **45,8 %**. `resultados/claude_code_decide_interno/resumen.json:39–43` confirma el MAE; `harness.py:140–149` omite la tasa sobre aceptadas en el resumen global.
   Esperanza exacta para el mismo azar de `diagnostico_decide.py:67–70`: por bloque de cuatro, sumar `n_directas·media(L)+n_aceptadas_tras_alta·media(H)` y dividir tras agrupar por aceptadas. Da 13,76 agrupado y 12,96 por muestra. No trasladar la p al promedio por muestra. El azar Otsu 14,44 del JSON es otro control, sin igualar abstenciones.
2. **Coste y rótulos.** `autonomia_hc_ha.py:17,27,34` conserva la fórmula antigua en el comentario, cobertura nominal y «277 pares». Son 19/24=79,2 % y 14/24=58,3 % (MAE bajo oracular 9,91 y 6,65). `PREREGISTRO-AUTONOMIA.md:37,52` y `contexto/02_experimentos.md:134` mezclan costes: 25 es alta aislada, **26** es `always_high` oficial (baja y alta; `benchmark.py:119–137`). Cronología a aclarar: preregistro 12:50, resultados 12:30 (`PREREGISTRO-AUTONOMIA.md:26,36`).
3. **Riesgo.** `claude_code_decide.py:48–49` decide con la separación alta pero devuelve el riesgo **inicial**. Rotularlo así y registrar ambas etapas. `raiz_n1_fable.py:65–74` usa etiquetas de entrenamiento para polaridad y reserva y **acepta** la reserva; no implementa abstención. `PREREGISTRO-N1-CONFIRMACION.md:17` exagera el aviso.
4. **H-A.** En `R/robustez_n1` a 10–20 kV, retirar 15/187 reservas deja MAE 5,02, pero **55/172** aún fallan. Ganancia frente al azar estratificado 0,89 pp, distinta de 5,97−5,02; p<0,001 reportada, sin cumplir ≥1 pp. A 5 kV, 40/50 con dos modos fallan (MAE 20,10 vs 14,85 en reserva). `autonomia_hc_ha.py:44–64` permuta imágenes dentro de muestra y voltaje, no campos independientes. H-B no ejecutada.
5. **I2.** `PREREGISTRO-AUTONOMIA.md:17` afirma que la referencia queda fuera «en el mismo sentido». En `R/i2_intervalo`, Q980_9h tiene **39 por encima y 34 por debajo**, 0 dentro. Cobertura total 58/222=26,1 %: ±3 píxeles no basta; no demuestra causa única ni excluye contribución del borde.
6. I1 falla el criterio conjunto (p interna 0,935); `autonomia_i1_i2.py:39–40` desempata la bandera con desacuerdo: 4,37 no es efecto de la bandera sola. D1: `R/confirmacion_d1`, 192 filas de 24 imágenes; MAE 19,82, aceptado 13,57, +2,88 **frente al azar estratificado**, p=0,058, no confirmado (`PREREGISTRO-AUTONOMIA.md:16,21–24`).

## 5. Qué sería racional y qué sigue abierto

[C, deducción] Penalizar con 1 una aceptación incorrecta, con a una abstención (0≤a≤1) y con c la alta adicional en las mismas unidades. Para la observación X, sea `p(X)` la menor probabilidad de error >5 entre las salidas disponibles. Parar cuesta `S(X)=min(p(X),a)`: aceptar el estimador de menor riesgo si p≤a; si no, abstenerse.

Pedir Y solo si `S(X)−E[S(X,Y) dado X] > c`, conservando la opción de usar la baja. Si c≥a nunca hay ventaja estricta en pagar. Para pérdida absoluta sustituir probabilidades por errores absolutos esperados y expresar costes en pp. **Riesgo alto no implica valor alto**: si la otra vista tampoco resuelve y p>a, corresponde abstenerse.

[E] Incluso con información perfecta, B pagaría al menos `99a+8·min(a,c)` en los 136 pares, sin el coste inicial común. N1 aceptando toda baja paga 77. Si a≥77/99, ni B con etiquetas puede mejorar esa pérdida para ningún c≥0. Es una condición algebraica, no una tarifa recomendada.

[?] No conocemos esos costes de decisión ni riesgos condicionales calibrados. Quedan abiertos predecir el rescate, elegir estimador con una sola vista y valorar SE. No hay base para desplegar una política autónoma. Si se exige una cifra, presentar la baja como referencia económica y marcar las reservas para revisión humana, sin prometer seguridad.

## 6. Mensaje y entrega

**Defendible:** en el apartado, B barata obtiene 11,82 frente a media de entrenamiento 14,26 y Otsu barato 15,67 (`contexto/ESTADO.md:2`), pero falla en 9/12. La mejora de MAE al adquirir no garantiza rescates. **Evitar:** «la alta nunca ayuda», «p=0,67 demuestra equivalencia», «N1 sabe cuándo falla», «277 casos independientes» o «autonomía resuelta».
- **PDF, dos páginas en inglés:** primera, gráfico MAE–coste–cobertura con cinco controles, distribución del azar disponible y tabla por muestra; segunda, ejemplo de rescate y error confiado, cota de rescates y límites. Separar apartado, interno y robustez; mostrar las dos tasas y la intersección sobre unión de máscaras (IoU) solo donde esté medida.
- **README:** distinguir B principal, N1 exploratorio y política experimental; enlazar CSV, protocolo y secuencias con costes. **Cuaderno:** reproducir por aritmética los cruces, comprobar claves y mostrar promedios por muestra y agrupados; marcar oráculos como inaccesibles al decidir.
- **Vídeo (120 s):** 20 s problema físico, 30 s comparación barata, 40 s filas 8 y 16 con idéntica imagen y distinto entrenamiento, 30 s cota y decisión pendiente. Mostrar siempre 3 muestras / 12 campos.

## 7. Hipótesis nueva, sin ejecutar [H]

¿En muestras nuevas a 10 kV hay **más aciertos exclusivos de B barata que rescates de N1 alta**, partiendo de N1 barata? Es una prueba de disponibilidad de soluciones, no del desacuerdo como riesgo. En los 136 pares mezclados la diferencia es 17−10; se desconoce si sobrevive sin mezclar condiciones.
Prerregistrar B y N1 congelados y seis muestras independientes con cuatro campos cada una, mismos recortes y referencias ciegas. Por muestra contar `D = #(N1 baja falla y B baja acierta) − #(N1 baja falla y N1 alta acierta)`. Éxito fuerte: D>0 en las seis; refutación de ventaja media observada: suma D≤0; resto inconcluso. Coste: 24 pares BSE (≈624 unidades bajas con el supuesto 25×), 24 anotaciones, sin ajuste. Aun si pasa, orienta dónde invertir; no identifica quién debe parar.
