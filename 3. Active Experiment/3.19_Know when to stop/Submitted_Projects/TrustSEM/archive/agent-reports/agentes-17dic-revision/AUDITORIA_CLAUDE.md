# Auditoría cruzada de los tres informes (Claude Code, 17 dic 2026 ~14:20 Bolivia)
Los tres informes originales están intactos en esta carpeta (`RESULTADO_gpt-6.3-astra.md`, `RESULTADO_fable.md`, `RESULTADO_deepseek.md`). Esta evaluación es mía y va aparte. Todo es exploratorio salvo la prueba apartada (12 regiones, ejecutada una vez, n=3 muestras, no independiente). Las 277 imágenes son 12 campos en otras condiciones: no son observaciones independientes. No se ejecutó la prueba externa ni se entrenó nada.
## 1. Qué revisó cada agente
| Agente | Perfil | Entregó | Propuesta nueva |
|---|---|---|---|
| GPT 6.3 astra (alto) | teoría de decisión | 93 líneas en ~8 min: cota conjunta coste-cobertura-paradas erróneas, errores de agregación y coste, marco de decisión | Prueba con 6 muestras independientes: **no ejecutable** (no existen) |
| Fable (alto) | física | 118 líneas: kV frente a dwell, deriva de la fracción con el kV, desplazamiento de la vista cara, 10 errores | H-SC (mensurando): **ejecutada como E1, refutada** |
| DeepSeek v4 pro (alto) | estadística adversarial | 44 líneas: multiplicidad, circularidad, reproducibilidad de D1 | Ninguna nueva (reencuadre) |
## 2. Verificado por mí (reproducido desde los CSV; `trabajo-3.19/campana_final.py` y análisis descriptivos)
- Política de 3 decisiones: con el promedio oficial por muestra MAE **13,46** y **75,0 %** de aceptadas erróneas (agrupado: 14,34 y 84,6 %). Aceptadas 14,34 vs abstenidas 11,41: la puerta no discrimina y está ligeramente anticorrelacionada. [GPT, DeepSeek]
- I2: Q980_9h tiene 39 verdades por encima, 34 por debajo y 0 dentro: mi lectura anterior ("sesgo de nivel") era **errónea**; I2 sigue refutada (26 %). [GPT, Fable]
- I1(b): estratificada por muestra×kV p=0,002, pero el desacuerdo mide la distancia al nivel de entrenamiento y las filas con reserva entran como aceptadas; I1 sigue refutada por (a). [Fable, DeepSeek]
- N1 interno: 4,85 incluye 2 filas de reserva (misma imagen); sin ellas 4,20; son 12 mediciones. [Fable]
- Cota conjunta: 136 pares; N1 barata acierta (≤5 pp) 59, B barata 29; elegir perfectamente entre N1 y B en baja 76. [GPT]
- La fracción de N1 baja 4,38 pp de 10 a 20 kV en el 85 % de 78 pares del mismo campo. [Fable]
- `always_high` oficial cobra baja + alta (26 vs 25; 20–33× por región). [GPT, Fable]
- D1 se reproduce exacto con mi script (p=0,058, +2,88 pp): DeepSeek no pudo porque su copia no incluía el script.
- Aceptado como corrección de redacción (sin cambiar veredictos): la bandera "sin dos modos" es circular como señal (las filas con bandera llevan el error de la constante); "5 kV falla en silencio" debe compararse sobre las mismas imágenes. [Fable] (no reverificado)
## 3. Última campaña (preregistrada, CPU, exploratoria; detalle en `trabajo-3.19/PREREGISTRO-AUTONOMIA.md`)
- **E1 (mensurando, de Fable): REFUTADA.** Los carburos secundarios solo están en las máscaras Detail de Q980; explican parte del sesgo en 2 de 4 campos de Q980_0h, no el mayor (Overview Nital +14,7), y sobrecorrigen Q980_9h. Hecho nuevo: la convención de anotación difiere entre Detail y Overview.
- **E2 (N1 fuera del recorte central, mía): PARCIAL.** 114 teselas de 512 px de los 12 campos, nunca vistas: N1 macro 7,79 (AsCast 12,37 / 0h 7,64 / 9h 3,35) frente a 17,84 del control; falla el ≤8 por muestra en AsCast. Mismas muestras y campos: no es generalización a muestras nuevas.
## 4. Clasificación propuesta de hallazgos (la define ChatGPT al revisar)
| Hallazgo | Mi clasificación |
|---|---|
| B 11,82 < constante 14,26 (prueba apartada, una vez) | Confirmado dentro de su protocolo (n=3, no independiente) |
| N1 sin entrenar mide mejor que B con buen contraste (4,85 interno; 9,80 en 277; 7,79 en teselas nuevas) | Prometedor (diseñado viendo las 12 imágenes; falla a 5 kV; AsCast 12,4 en teselas) |
| Red preentrenada ajustada 8,12 (3 semillas mías) | Prometedor, solo banco interno |
| Techo de pedir otra vista (BSE bajo vs alto) 1,0–1,3 pp | Confirmado como cota descriptiva sobre estos estimadores y pares; no generaliza a SE ni a fusión |
| Cota conjunta de GPT (paradas erróneas mínimas aun con oráculo) | Confirmado (aritmética); descriptivo |
| El mensurando depende del kV (−4,4 pp de 10 a 20 kV) | Prometedor (descriptivo, agrupado por muestra) |
| D1 (entropía por objeto) p=0,058 | Inconcluso (no confirmado; tras multiplicidad no sobrevive) |
| Bandera "sin dos modos" | Inconcluso como señal (circular); válida como "fracción no medible" |
| I1 desacuerdo B–N1; I2 intervalo ±3 px; N6c; E1 mensurando | Refutado |
| Política de 3 decisiones (`claude_code_decide.py`) | Experimental: no supera al azar (p=0,67) |
| Cualquier "autonomía lograda", "N1 validado", "la bandera avisa" | Inválido (no defendible) |
## 5. Qué afirmar y qué evitar en la entrega
Afirmar: B 11,82 vs 14,26 (único confirmatorio); la vista cara no compra exactitud con estos estimadores (techo ≈1,0–1,3 pp); el cuello de botella es el nivel que hereda el estimador aprendido; una regla física de dos tonos sin entrenar sigue la fracción a 10–20 kV (exploratorio); >50 señales de duda no pasaron una prueba preregistrada; "no BSE a 5 kV" como regla operativa. Evitar: autonomía lograda, "uncertainty-aware", "adaptive acquisition", N1 validado o independiente, bandera como detector de errores, 25× sin matiz, causas físicas como demostradas.
## 6. Estado
Investigación experimental congelada tras E1 y E2. La prueba externa final continúa sin autorización. Falta: revisión de ChatGPT y selección final.
