# TrustSEM — Know when to stop (Microscopy Hackathon 3, reto 3.19)
¿Puede un flujo de microscopía saber cuándo su medición es fiable y cuándo conviene pedir otra imagen?

Medimos la **fracción de área de carburo eutéctico** en imágenes SEM de hierro fundido con alto cromo, con un coste por cada imagen pedida.
Reto oficial y código de partida: [DL4EM/michack3-reliable-sem](https://github.com/DL4EM/michack3-reliable-sem).

*English summary: team workspace for challenge 3.19. A pixel random forest estimates carbide fraction; so far no acquisition gate beats random upgrades, and the main limitation is transfer across specimens. Held-out result (run once): 11.8 pp vs 14.3 pp for the training-mean constant; not fully independent, n = 3 specimens.*

## Empieza aquí
| Quiero... | Voy a |
|---|---|
| Saber cómo vamos hoy | [ESTADO.md](ESTADO.md) |
| Ver la arquitectura | [ARQUITECTURA.md](ARQUITECTURA.md) |
| Dar instrucciones a mi asistente de IA | [AGENTS.md](AGENTS.md) |
| Entender el problema y el sistema (sin saber ML) | [archive/docs/como-funciona.md](../docs/como-funciona.md) |
| Leer las reglas del reto | [archive/docs/reto.md](../docs/reto.md) |
| Ver qué se probó y con qué resultado | [archive/docs/experimentos.md](../docs/experimentos.md) |
| Saber mi tarea | [archive/team/README.md](README.md) |
| Subir lo que avancé | [CONTRIBUIR.md](CONTRIBUIR.md) |
| Ver el consejo de IAs | [archive/ai-council/](../ai-council/) |
| Ejecutar el código | [benchmark/README.md](../../benchmark/README.md) |

## Carpetas
```
docs/              explicación, reglas del reto, experimentos
archive/team/            tareas paso a paso, con scripts
archive/contributions/           una carpeta por persona: aquí va lo que cada quien avanza
data/             48 imágenes y 12 máscaras ya preparadas (CC BY 4.0)
benchmark/      banco de pruebas, candidatos, resultados
archive/agent-reports/  propuestas de otras IAs (registro de lo probado)
repos/             aquí se clona el starter oficial (no se sube)
```

## Datos y créditos
Dataset HCCI SEM, Zenodo [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), Björn-Ivo Bachmann, Marie Stiefel, Martin Müller y Frank Thomas Mücklich, CC BY 4.0.
Usamos un subconjunto de 48 imágenes con un recorte central de 1024 px. El starter es de DL4EM.

## Herramientas de IA
El código y los análisis se hicieron con ayuda de asistentes de IA (Claude Code y consultas a Claude Fable; candidatos propuestos con modelos de OpenAI, Xiaomi MiMo, DeepSeek y NVIDIA; opiniones de ChatGPT). Se declarará en el resumen final.
