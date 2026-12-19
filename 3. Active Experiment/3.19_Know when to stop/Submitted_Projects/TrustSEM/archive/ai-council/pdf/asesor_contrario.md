[0m
> consejero_web · claude-sonnet-5-5
[0m
Empiezo por las fuentes que indica la consulta: el sitio oficial de esta edición y el repositorio de la edición anterior.
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/
[0m% [0mWebFetch https://github.com/KalininGroup/mic_hackathon_2
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/awards/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/submissions/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/awards/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/projects/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/submissions/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/summary/
[0m→ [0mSkill "pdf"
[0m% [0mWebFetch https://github.com/msehabibur/mic-hackathon-25/blob/main/DeepScan_Pro_2_pages.pdf
[0m% [0mWebFetch https://github.com/msehabibur/mic-hackathon-25/tree/main
[0m✗ [0mWebFetch https://raw.githubusercontent.com/msehabibur/mic-hackathon-25/main/DeepScan_Pro_2_pages.pdf failed
[91m[1mError: [0mResponse too large (exceeds 5MB limit)
[0m% [0mWebFetch https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/project_docs.csv
[0m% [0mWebFetch https://docs.google.com/document/d/1TWxLzRUCvqmXhM8edVJ1Mz4boBzygOwKR0qSr_yRvjM/export?format=txt
[0m% [0mWebFetch https://docs.google.com/document/d/1MYFuEkLLAePVujy-lrl0OXEuzmurAOIS_aSf1YrQljM/export?format=txt
[0m% [0mWebFetch https://docs.google.com/document/d/1_Lcg9gxXpHDypy2Wj_ExtY8Y1Up0sVLg/export?format=txt
[0m% [0mWebFetch https://uofi.box.com/s/4v2jqxffobtf061kabl76qb13bik80pe
[0m% [0mWebFetch https://raw.githubusercontent.com/KalininGroup/mic_hackathon_2/main/repos.txt
[0m% [0mWebFetch https://docs.google.com/document/d/1bHefdCF3I6p6G0BU7LfxV4ykWR20JqAiX8G8kZBXi5Y/export?format=txt
[0m% [0mWebFetch https://drive.google.com/uc?export=download&id=1ODP2wW0J87imdIfkiVdEo7whU_SXSxt8
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/organizer-qa/
[0m% [0mWebFetch https://kaliningroup.github.io/mic-hackathon/
# Veredicto del Contrario

Antes de lo malo, el contexto verificado: la rúbrica y el calendario de esta edición salen del propio sitio.

## Error grave probable
**El PDF puede leerse como "intentamos 45 señales, nada funcionó, y el modelo sigue a la muestra de entrenamiento".** Si el resumen no dice lo contrario, el jurado ve un modelo que no discrimina y un programa que no supera al azar.

El reto pide reconocer casos difíciles. Si no informas la cobertura aceptada y las paradas erróneas, no se sabe si la política "abstiene todo" o "acepta todo". Esa cifra es el dato decisivo que me falta.

## Riesgos de credibilidad (inferidos de tus cifras)
- **11,82 vs 11,13 pp** (barata vs cara): con n=3 muestras, 0,7 pp es ruido. "Mejora 6, empeora 6" ya lo dice. No escribas "la vista cara ayuda".
- **MicroNet 19,66 vs 13,96** con un cambio doble: no demuestra nada sobre MicroNet. Déjalo en una línea como "no concluyente" o quítalo.
- **Física:** BSE 10,7 / SE 28,4 / InLens 32,1 y 18,9/12,4/5,0 kV están confundidos (modo, voltaje, muestra). Dilo en la misma frase, no al final. "Nuestro bosque NO lo aprovecha" es un dato fuerte, pero no digas que el voltaje "causa" nada.
- **"Más de 45 señales":** sin la lista, parece pesca de resultados. Es honesto presentarlo como "exploratorio, no confirmado en 24 imágenes nuevas". Aclara que esas 24 imágenes no se usaron para elegir nada.
- **p=0,67 y 14,3 vs 13,8:** dilo tal cual. No lo adornes con "comparable al azar".
- **IoU 0,69 vs 0,59** es lo que más se parece a una señal positiva. Si falta, el PDF incumple lo que pide el reto.
- **Declaración de IA:** déjala visible. La edición 2 mostró que no penaliza (ver abajo).

## Lo que vi en la web (abierto por mí)
- **Rúbrica no publicada:** "comprensión del dominio, significado físico y robustez". "Entender el problema del dominio es mucho más crítico" que ser experto en ML. Fuente: https://kaliningroup.github.io/mic_hackathon_3/organizer-qa/
- **Entrega:** video de ~2 min, resumen de 1–2 páginas y enlace público a un "commit, ZIP o notebook" con README. Sin acceso público puede quedar inelegible. Fuente: https://kaliningroup.github.io/mic_hackathon_3/submissions/. **Fija el hash del commit en el PDF.**
- **Premios de esta edición:** hay "Best student team" (MSA Student Council, $500) y un premio "Outstanding application of AI to microscopy" (Theia). Los ganadores figuran como "TBA" y se anuncian en enero de 2027. Fuente: https://kaliningroup.github.io/mic_hackathon_3/awards/. **Todavía no existen ganadores de esta edición.**
- **Edición 2025, ganadores (visto):** https://kaliningroup.github.io/mic_hackathon_2/awards/
  - Global: H-051 (gemelo digital para aberraciones STEM).
  - 2.º global: H-065.
  - Covalent: H-068 (2.º) y H-064 (3.º).
  - Mención de interactividad: H-022.
- **Edición 2024, ganadores (visto):** https://kaliningroup.github.io/mic-hackathon/. Solo vi la tabla de ganadores y menciones, no abrí sus documentos.

### Documentos que abrí
Cada ganador lo abrí vía exportación de Google Docs.
- **H-051 (global):** resumen más metodología numerada y dos figuras con pies largos y multipanel. En la nota "Proof-of-Concept" admite que solo usó acoplamientos de bajo orden "por falta de registros". El texto que leí no da cifras de mejora, solo afirma "reducción de pasos". Fuente: https://docs.google.com/document/d/1TWxLzRUCvqmXhM8edVJ1Mz4boBzygOwKR0qSr_yRvjM/export?format=txt
- **H-068 TwinSpec (2.º):** dice "explicit assumptions", "no realiza simulación física" y que el código se hizo con ChatGPT 5.1/5.2. Declara también que parte del diseño era previo al hackathon. Fuente: https://docs.google.com/document/d/1MYFuEkLLAePVujy-lrl0OXEuzmurAOIS_aSf1YrQljM/export?format=txt
- **H-064 RONIN (3.º):** documento muy corto. Reporta por aberración que C12 llega a ~93 %, C10 a ~72 % y C30 queda "limitada". Es decir, lleva resultados desiguales dentro de un tercer puesto. Solo evalúa con datos sintéticos retenidos. Fuente: https://docs.google.com/document/d/1bHefdCF3I6p6G0BU7LfxV4ykWR20JqAiX8G8kZBXi5Y/export?format=txt
- **H-055 (el más cercano a "cuándo parar"):** no aparece en la página de premios, y no sé por qué. Tiene incoherencias: "~130 líneas (~50 %)" frente a "~70 % de píxeles", y RMSE de 1e-8 sobre datos sintéticos lisos. Dice que supera al azar pero marca "(not shown)". Su calibración Spearman de 0,38–0,47 sí se reporta como "razonable pero imperfecta". Fuente: https://docs.google.com/document/d/1_Lcg9gxXpHDypy2Wj_ExtY8Y1Up0sVLg/export?format=txt
- **H-022 DeepScan Pro:** vi su README en https://github.com/msehabibur/mic-hackathon-25/tree/main. El PDF de 2 páginas existe, pero no pude leerlo. Es demasiado grande para el visor.
- **H-065 (2.º global):** el enlace de Box devolvió solo "Box" y no pude leerlo.

## Lo que NO encontré
- Ningún ganador o finalista cuyo resultado central sea negativo. No puedo afirmar que el jurado premie un resultado negativo.
- Puntuaciones del jurado, ni la lista completa de finalistas de ediciones pasadas, solo ganadores y menciones.
- Ganadores de la edición 3.

## Patrones aplicables
1. **Frase de tesis en una línea y figura de flujo.** Los ganadores la tienen.
2. **Párrafo explícito de supuestos y límites.** Los ganadores lo tienen y no les costó el podio.
3. **Declarar IA y trabajo previo**, como TwinSpec.
4. **Pies de figura que interpretan**, no solo describen.
5. **Resultados desiguales por caso**, como RONIN. Tu tabla por muestra cumple esto.

## No copiar
- Cifras sin figura ("not shown").
- Números inconsistentes entre secciones.
- Residuos de formato, como el LaTeX roto de RONIN.
- Rellenar con jerga de gemelo digital si no lo hiciste.

## Orden recomendado
1. Tesis, con cifras: 11,82 vs 14,26 pp, y "no sabe cuándo parar".
2. Figura error-coste-cobertura contra los 5 controles.
3. Tabla por muestra, IoU, cobertura y paradas erróneas.
4. Por qué falla: las predicciones siguen a la muestra, con rangos 26–42 % vs 19–62 %.
5. Física, marcada como exploratoria.
6. Límites, qué demuestra y qué no, y declaración de IA con hash de commit.

Recorta MicroNet y la lista de señales.
