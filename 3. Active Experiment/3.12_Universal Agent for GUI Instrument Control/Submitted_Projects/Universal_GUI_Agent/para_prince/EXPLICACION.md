# Reto 3.12: qué hace nuestro agente (martes 15 dic)

**En una frase:** un programa que maneja el microscopio como lo haría una persona, mirando la pantalla y usando ratón y teclado.

1. **Mira**: hace una captura y lee los textos y botones que aparecen (OCR: pasar imagen a texto).
2. **Actúa**: abre el menú que toca, hace clic o escribe el valor.
3. **Comprueba**: hace otra captura y, si no ha funcionado, lo repite.

No usa ningún atajo interno del programa, que es la regla del reto. Busca por el significado de los textos, no por posiciones fijas, así que aguanta cambios de diseño entre fabricantes.

## Estado

Pasadas completas del test (martes 15), con dos diseños de pantalla al azar por microscopio. Nota de 0 a 1 y tareas que salen bien:

| Nivel | Microscopio | semilla 2026 | semilla 7 | semilla 31 |
|---|---|---|---|---|
| 1 | SEM | 0,999 (14/14) | 0,998 (14/14) | 0,999 (14/14) |
| 1 | TEM 200 kV | 0,998 (16/16) | 0,998 (16/16) | 0,993 (16/16) |
| 1 | TEM 300 kV | 0,998 (16/16) | 0,998 (16/16) | 0,998 (16/16) |
| 2 | SEM | 0,998 (14/14) | 0,993 (14/14) | 0,996 (14/14) |
| 2 | TEM 200 kV | 1,000 (16/16) | 1,000 (16/16) | 0,999 (16/16) |
| 2 | TEM 300 kV | 0,999 (16/16) | 0,999 (16/16) | 0,999 (16/16) |

- **Nivel 1**: los paneles de mandos están fijos. **Nivel 2**: son ventanas sueltas que se tapan unas a otras.
- **Semilla**: el número que decide qué diseños de pantalla tocan. Cambiarla es hacer otro examen del mismo tipo.
- **La semilla 31 era nueva** para el agente y todo le salió a la primera: es el examen más justo. En las otras dos sí miramos los fallos y los arreglamos.
- Son solo tres semillas: no es la nota final. Con el ordenador sin memoria libre va más lento y falla más.

## En qué puede ayudar Prince

- Decir si los pasos del agente se parecen a lo que haría en un SEM de verdad, sobre todo al enfocar.
- Probar con otras semillas y apuntar qué falla.
- El resumen de 1-2 páginas.

## Pregunta para los organizadores (borrador, sin enviar)

> Hi! A question about `find_feature` on the SEM: at 5,000x the tin balls are clearly visible on screen, but the checker does not seem to count them until we zoom in to about 10,000x. Is that intended? Centring a ball and zooming in works for us; we just want to confirm it is the behaviour you expect.
