[0m
> consejero_web · deepseek-v4-pro
[0m
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/
[0m% [0mWebFetch https://github.com/KalininGroup/mic_hackathon_2
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/awards/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/projects/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/posters/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/submissions/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/summary/
[0m% [0mWebFetch https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/submission.md
[0m% [0mWebFetch https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/awards.md
[0m✗ [0mWebFetch https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/_data/projects.csv failed
[91m[1mError: [0mStatusCode: non 2xx status code (404 GET https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/_data/projects.csv)
[0m% [0mWebFetch https://github.com/KalininGroup/mic_hackathon_2/tree/main/_data
[0m% [0mWebFetch https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/_data/projects.tsv
[0m✗ [0mWebFetch https://kaliningroup.github.io/mic-hackathon/awards/ failed
[91m[1mError: [0mStatusCode: non 2xx status code (404 GET https://kaliningroup.github.io/mic-hackathon/awards/)
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/awards/
**Primeros principios:** el problema real no es "¿medimos carburos?" sino "¿qué evidencia mínima convence a un jurado que valora dominio físico, robustez y honestidad, sin rúbrica pública?". El dato central no es el MAE: es que *ninguna* de las 45 señales de parada supera al azar. Eso es un hallazgo, no un fracaso — pero solo si se enmarca como hipótesis refutada con evidencia.

**1. Orden del PDF.** Reconstruido por valor probatorio: (1) frase-resultado y dos cifras clave —barata 11,82 vs cara 11,13 vs entrenamiento 14,26 pp— con el mensaje "11 pp no se compra a 25x de coste"; (2) pareadas 12 regiones + predicho-vs-real, porque demuestran que el modelo *sigue a la muestra de entrenamiento* (26–42 % vs 19–62 % reales): es tu hallazgo más importante; (3) error-coste-cobertura vs los 5 controles (requisito explícito); (4) "¿sabe parar? No" (14,3 vs 13,8 pp, p=0,67); (5) física BSE/SE/InLens (10,7/28,4/32,1) y error-por-voltaje (18,9/12,4/5,0 pp); (6) tabla por muestra + IoU. **Recortar:** MicroNet (19,66) a una línea; portada de micrografías a ¼ de página; método al pie.

**2. Resultado negativo.** Los ganadores reales vendieron mecanismo e interpretación, no métricas perfectas. Enmarcar como "reduce el error frente a la media (11,82 vs 14,26) pero no justifica la vista cara ni sabe parar; lo declaramos experimental". El reto pide "explicar qué demuestra y qué no": dedícale un párrafo literal.

**3. Falta:** IoU (0,69/0,59) que ya tenéis y no está; tabla por muestra de la política; enlace público que funcione antes de las 20:00; video autocontenido (en la edición anterior era lo único evaluado).

**4. Riesgos de credibilidad (verificado del contexto):** n=3 muestras no es independiente → no decir "generaliza", decir "prueba apartada dentro de las mismas 3 muestras". p=0,67 con n pequeño no es "igual al azar", es "sin potencia estadística"; no sobreinterpretar. "11,13 pp" no es "mejor" sin decir que empeora 6 de 12 regiones.

**5. Lo que olvida el estudiante:** README reproducible + enlace verificado, y decir el nombre del sitio (UMSS, único de Sudamérica) para optar al premio **MSA "best student team"** y a los de **Anthropic** (usáis IA declarada).

**6. Investigación (visto en las páginas que abrí):** Sitio oficial ed.3 — formato video ~2 min + resumen 1–2 págs + código con README; juicio 18 dic–ene 2027; rúbrica no publicada; deadline oficial 23:59 EST. Premios ed.3: MSA "$500 + inscripción, best student team"; Anthropic "créditos Claude: winner/runner-up/best agent-driven instrument"; Quantum Design $7k; Zurich "cross-correlative measurements & control". Ed.2 (2025): 250+ participantes, 70+ proyectos; formato video 2 min + GitHub + doc 2 págs. **Ganadores ed.2:** 1º H-051 "Interpretable Digital Twins for Autonomous STEM Aberration Correction" ($7k); 2º H-065 "Autonomous Identification of Metal Microstructural Features via Latent Space Mapping-Based Microscope Control" ($3k + Polaron) — *tu análogo directo*: metal + control de adquisición; 3º H-068 TwinSpec (GIWAXS); 4º H-064 RONIN. **Patrón:** títulos "autonomous/interpretable/digital twin/control"; 2 págs; un mecanismo claro, no métricas infladas; H-022 entregó literalmente "DeepScan_Pro_2_pages.pdf".

**Honestidad:** NO abrí los docs/videos de H-065 ni H-068 (sus descripciones quedaron truncadas en mi lectura); solo vi títulos, premios y enlaces. No encontré rúbrica publicada ni ganadores de la edición 2024 (su página `/mic-hackathon/awards/` devolvió 404).

**No copiar:** la jerga "digital twin/autonomous" si no la tienes; y no inflar métricas no verificadas.

URLs abiertas: `kaliningroup.github.io/mic_hackathon_3/` y `/awards/`; `github.com/KalininGroup/mic_hackathon_2` (repo); `kaliningroup.github.io/mic_hackathon_2/{awards,submissions,summary,projects,posters}/`; `raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/{submission.md,awards.md,_data/projects.tsv}`.
