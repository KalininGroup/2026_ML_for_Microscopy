[0m
> consejero_web · mimo-v2.6-pro
[0m
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/
[0m% [0mWebFetch https://github.com/KalininGroup/mic_hackathon_2
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/awards/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_3/awards/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/projects/
[0m% [0mWebFetch https://kaliningroup.github.io/mic-hackathon/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/submissions/
[0m% [0mWebFetch https://kaliningroup.github.io/mic-hackathon/projects/
[0m% [0mWebFetch https://kaliningroup.github.io/mic_hackathon_2/summary/
[0m% [0mWebFetch https://github.com/msehabibur/mic-hackathon-25
**Lo infravalorado.** Vuestro activo no es la política de parada (14,3 vs 13,8 pp, p=0,67: azar, verificado) sino la física de adquisición: BSE 10,7 pp vs SE 28,4 vs InLens 32,1 y error decreciente con el voltaje (18,9/12,4/5,0 pp a 5/10/20 kV, exploratorio). Lectura: un setup barato rinde más que la vista cara (11,13 pp; mejora 6 regiones y empeora 6). Contad "sabemos QUÉ adquirir, aún no CUÁNDO parar": es más grande que el reto y toca el "significado físico" de la rúbrica. El IoU 0,69 intra- vs 0,59 inter-muestra confirma el talón (n=3): ponerlo antes de conclusiones.

**Investigación (URLs abiertas hoy, todo "visto en la página"):**
- **2024** (https://kaliningroup.github.io/mic-hackathon/): 1.º GANder, 2.º AutoScriptCopilot, 3.º Structure Discovery; Premio Student Council a "Reward-based Segmentation" (segmentación con pocos datos). Entrega: tabla con Drive (write-up+video) y código (GitHub/Colab); sin PDF de 2 páginas.
- **2025** (https://kaliningroup.github.io/mic_hackathon_2/submissions/; 70+ proyectos y 250+ participantes según https://kaliningroup.github.io/mic_hackathon_2/summary/): cada entrega = código + video + doc (Google Doc). Ganadores (https://kaliningroup.github.io/mic_hackathon_2/awards/): H-051 "Interpretable Digital Twins..." (global, $7.000); H-065 (2.º global + Polaron: control de microscopio con espacio latente); H-068 TwinSpec (Covalent); H-064 RONIN (3.º); H-043 NanORange (Theia, cuantificación); H-022 "DeepScan Pro" (mejor interactividad: active learning que solo escanea lo interesante — primo hermano de "cuándo parar"); H-035 (mejor AFM); H-042 EM-Caddie (runner-up Polaron); H-014 VLRIMM (Student Council MSA + Canadá).
- **DeepScan Pro** (https://github.com/msehabibur/mic-hackathon-25): PDF de 2 páginas, demo Streamlit en vivo, README con diagrama de flujo. Patrón copiable exacto.
- **2026** (https://kaliningroup.github.io/mic_hackathon_3/awards/): premios anunciados, ganadores TBA (juicio 18 dic–ene 2027). Os interesan: **"The best student team" (MSA, $500 + registro PMC 2027)**, Theia ($1.000 "outstanding application of AI to microscopy"), Anthropic (créditos, incl. "best agent-driven instrument"), npj Comput. Mater. ($200).

**Patrones ganadores:** video de 2 min con arco problema→método→cifra única→límite declarado (H-041 admite en su abstract "further optimization is needed..."); doc corto con figura de workflow; demo reproducible (Colab/Streamlit). **No copiáis:** promesas sin validación externa ("99.5% accuracy" entrenado solo con sintética, H-049), vídeos rotos ("will send via email", H-054), docs sin cifras.

**A 1-5 (breve):** 1) Orden: física→método→tabla→error-coste-cobertura→negativo→límites; MicroNet a una frase (doble cambio = no interpretable). 2) El negativo honrado os favorece: el reto pide "qué demuestra y qué no" y "reconocer casos difíciles"; "45+ señales, ninguna confirmada en 24 imágenes" es un hallazgo de potencia estadística, no un fracaso. 3) Faltan: tabla por muestra, política vs los 5 controles con IA por región, incertidumbre calibrada y entorno reproducible. 4) Riesgos de credibilidad: "no independiente" debe viajar pegado a 11,82 pp; p=0,67 con n=12 es bajo poder; no llaméis "experimental" al programa sin decir qué falla. 5) Que añada Claude: declaración de uso de IA visible, README ejecutable en <10 min, enlace público dentro del PDF.

**Oportunidad adyacente (inferido):** el timeline oficial incluye "Post-Event 2027: paper writing and open-source integration" (https://kaliningroup.github.io/mic_hackathon_3/): vuestro negativo + física + límite de n=3 es un short paper, no solo un PDF.

**Dato decisivo que falta:** no encontré rúbricas ni listas de "finalistas" publicadas de ediciones anteriores (solo ganadores); no abrí los Google Docs individuales, así que el detalle fino de cómo narran no lo he verificado.
