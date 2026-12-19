# AGENTS.md — instrucciones para asistentes de IA en este repositorio
Proyecto TrustSEM, reto 3.19 "Know when to stop" (Microscopy Hackathon 3). Responde en español y explica los términos técnicos: el equipo es nuevo en ML y microscopía.

## Antes de actuar
1. Lee `ESTADO.md`, `ARQUITECTURA.md` y `benchmark/CONTEXT.md`.
2. Revisa `archive/docs/experimentos.md`: **no repitas lo ya refutado** (puertas de decisión, datos extra, SE+BSE como rasgos, corrección de prevalencia EM).
3. Pregunta a la persona en qué carpeta de `archive/contributions/` trabaja.

## Dónde escribir
- Solo en la carpeta de la persona, dentro de `archive/contributions/`.
- No cambies `AGENTS.md`, `ARQUITECTURA.md`, `ESTADO.md`, `benchmark/`, `archive/team/`, `data/` ni carpetas de otras personas, salvo que la persona coordinadora lo pida.

## Reglas del experimento
- Ejecuta el banco **siempre con `--interno`**. La evaluación externa (sin esa opción) **ya se ejecutó**: no la repitas ni ajustes nada con sus resultados.
- Nunca ajustes nada usando las máscaras del espécimen retenido.
- Antes de ejecutar un experimento, escribe la hipótesis y qué resultado la refutaría. Máximo 5 ejecuciones por candidato.
- No presentes como logro diferencias de 1–2 pp: con 3 especímenes pueden ser ruido.
- Distingue en tus informes lo verificado, lo inferido y lo desconocido.

## Seguridad y límites
- El repositorio es **público**: nunca subas claves, contraseñas, chats, correos ni datos personales.
- No instales cosas en el sistema, no uses `sudo`, no ejecutes `curl | bash`, no gastes dinero en APIs sin permiso.
- No hagas `push --force` ni reescribas la historia. Antes de `git push`, confirma con la persona.

## Comandos
Preparación y ejecución: `benchmark/README.md`. Cómo subir avances: `CONTRIBUIR.md`.

## Al terminar
Deja en la carpeta de la persona un `NOTAS.md`: qué se hizo, qué se encontró, dudas y qué herramientas de IA se usaron. Cita el dataset (Bachmann, Stiefel, Müller, Mücklich; CC BY 4.0).
