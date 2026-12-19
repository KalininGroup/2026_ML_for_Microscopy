# Consejo multi-IA
5 asesores (Contrario, Primeros principios, Expansionista, De fuera, Ejecutor), cada uno con un modelo distinto -> revisión anónima cruzada -> presidente.
Desde el 16 dic el Ejecutor es Gemini (`google/gemini-4-hydrogen`) con suplente Claude Sonnet si no responde.
Uso: poner la pregunta en `<sesion>/brief.md` (autocontenida, sin datos privados) y lanzar en terminales separadas:
`consejo/consejo.sh <sesion> asesor <contrario|principios|expansionista|fuera|ejecutor>`, `... revision`, `... presidente`.
Modelos en las primeras líneas de `consejo.sh`. Resultado: `<sesion>/VEREDICTO.md`.
Basado en la skill `council` de ECC (voces sin historial de la conversación, disidencia siempre visible, comprobación de premisa)
y en el formato de 5 asesores con revisión anónima cruzada.
