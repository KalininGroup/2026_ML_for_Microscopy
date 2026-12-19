# Tarea 1 — Datos e imágenes (no necesitas saber de modelos)
**Por qué importa:** el reto pide mostrar ejemplos y límites. Además probamos juntar las fotos SE y BSE y no ayudó; no sabemos si están bien **alineadas**, y vale la pena comprobarlo.

## Pasos
1. Prepara el entorno y descomprime los datos (ver `../README.md`, secciones 3).
2. Ejecuta (cambia la ruta a donde quedó `processed`):
   ```bash
   python hoja_contacto.py --datos RUTA/processed --salida salida_t1
   ```
   Genera `salida_t1/` con **12 imágenes** (una por región: las 4 vistas, la máscara y la máscara sobre la foto) y `resumen_regiones.csv`.
3. **Mira las 12 imágenes con calma** y responde por escrito (en un documento de 1 página; vale con viñetas):
   - ¿Se ve el mismo encuadre en SE y BSE? En `resumen_regiones.csv`, la columna `desplazamiento_bse_se(dy,dx)` dice cuántos píxeles habría que correr una para que coincida; `(0,0)` es alineada, valores como 3 o 5 sugieren desalineación leve. `correl_bse_se` es qué tanto se parecen (más alto = más parecidas). **No saques conclusiones fuertes de un solo número;** anota lo que ves a ojo.
   - ¿Qué vista distingue mejor los carburos a simple vista? ¿Cambia entre espécimen o entre ataque químico (Nital vs Vilella)?
   - ¿Hay regiones raras (muy oscuras, con ruido, con partes donde la máscara parece no coincidir con lo que ves)? Anota el nombre y qué viste.
   - Mira la columna `fraccion_real_pct`: ¿qué espécimen tiene más carburo? (Es clave: nuestros errores vienen sobre todo de esa diferencia.)

## Qué entregas
- La carpeta `salida_t1/` (o 3–4 imágenes que te parezcan las más ilustrativas) + tu documento de observaciones.
- Una frase de **quién lo hizo y con qué herramientas**.

## Si te atascas
Manda al grupo el error completo. Si no sabes qué significa algo de la lista de arriba, pregunta en el grupo; no lo adivines.
