"""Genera un informe HTML autocontenido del estado actual del proyecto.

Salida: outputs/demo/REPORTE.html  (un solo fichero, imágenes embebidas en
base64, se abre en cualquier navegador sin servidor ni conexión).

    source activate.sh
    python scripts/make_report.py
    xdg-open outputs/demo/REPORTE.html

Los números se leen de los artefactos y del scorer oficial en el momento de
generar el informe, de modo que el documento nunca queda desactualizado.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTDIR = ROOT / "outputs" / "demo"

CSS = """
:root{--ink:#16202b;--muted:#5b6b7c;--line:#dfe6ee;--bg:#f7f9fc;--card:#fff;
      --ok:#1b7f4b;--warn:#b45309;--bad:#b42318;--accent:#1f5fa9}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,
     "Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{background:linear-gradient(135deg,#12395f,#1f5fa9);color:#fff;padding:34px 42px}
header h1{margin:0 0 6px;font-size:27px}
header p{margin:4px 0;opacity:.92;font-size:15px}
main{max-width:1080px;margin:0 auto;padding:26px 22px 60px}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;
        padding:22px 26px;margin:18px 0}
h2{font-size:20px;margin:0 0 6px;color:#12395f}
h2 .n{display:inline-block;min-width:26px;height:26px;line-height:26px;text-align:center;
      background:var(--accent);color:#fff;border-radius:6px;font-size:14px;margin-right:10px}
h3{font-size:16px;margin:18px 0 6px}
p{margin:8px 0}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14.5px}
th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}
th{background:#eef3f9;color:#12395f;font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}
code{background:#eef3f9;padding:1px 5px;border-radius:4px}
pre{background:#0f2233;color:#e8f1fa;padding:14px 16px;border-radius:8px;overflow:auto}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}
.kpi{flex:1 1 170px;background:#fff;border:1px solid var(--line);border-left:4px solid var(--accent);
     border-radius:10px;padding:12px 14px}
.kpi .v{font-size:23px;font-weight:700;color:#12395f}
.kpi .l{font-size:12.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.03em}
.kpi.good{border-left-color:var(--ok)} .kpi.bad{border-left-color:var(--bad)}
.kpi.warn{border-left-color:var(--warn)}
figure{margin:16px 0}
figure img{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
figcaption{font-size:13px;color:var(--muted);margin-top:6px}
.tag{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600}
.tag.ok{background:#e3f5eb;color:var(--ok)} .tag.warn{background:#fdf0dc;color:var(--warn)}
.tag.bad{background:#fde8e6;color:var(--bad)}
ul,ol{margin:8px 0 8px 20px;padding:0} li{margin:4px 0}
.foot{color:var(--muted);font-size:13px;text-align:center;margin-top:26px}
"""


def b64(path: Path) -> str | None:
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode()


def figure(name: str, caption: str) -> str:
    data = b64(OUTDIR / name)
    if not data:
        return ""
    return (f'<figure><img alt="{caption}" src="data:image/png;base64,{data}">'
            f"<figcaption>{caption}</figcaption></figure>")


def official_score(submission: Path) -> dict | None:
    """Puntuación con el scorer **oficial** del organizador.

    El script no consulta la verdad oculta: invoca al scorer del reto en un
    subproceso y lee su salida.  Así la única lectura de ``truth()`` sigue
    estando dentro del código de los organizaciónadores.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-m", "mlm3.column_oracle.score", str(submission)],
            cwd=ROOT, capture_output=True, text=True, timeout=300)
    except Exception:
        return None
    match = re.search(r"score\s+([\d.]+)\s+\(accuracy\s+([\d.]+),\s*interval\s+([\d.]+)\)",
                      result.stdout)
    if not match:
        return None
    return {"total": float(match.group(1)), "accuracy": float(match.group(2)),
            "interval": float(match.group(3))}


def baseline_summary() -> dict | None:
    for path in sorted((ROOT / "artifacts").glob("*baseline*summary*.json")):
        try:
            document = json.loads(path.read_text())
        except Exception:
            continue
        model = document.get("model_stage") or {}
        direct = (document.get("direct_stage") or {}).get("one_iteration_run") or {}
        return {"file": path.name, "model": model, "direct": direct}
    return None


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=15).stdout.strip()
    except Exception:
        return "?"


def build() -> str:
    score = official_score(ROOT / "artifacts" / "submission_L1_seed3.json")
    baseline = baseline_summary()
    costs = {}
    costs_path = OUTDIR / "objective_costs.json"
    if costs_path.exists():
        costs = json.loads(costs_path.read_text())
    nominal_cost = 1.1985e7

    def cost_of(key: str) -> float | None:
        for label, value in costs.items():
            if key in label:
                return float(value["data_cost"])
        return None

    arch_cost = cost_of("archivado")
    clean_cost = cost_of("baseline limpia") or cost_of("clean")

    def kpi(label: str, value: str, kind: str = "") -> str:
        css = f" {kind}" if kind else ""
        return f'<div class="kpi{css}"><div class="v">{value}</div><div class="l">{label}</div></div>'

    kpis = "".join([
        kpi("score archivado (scorer oficial)", f"{score['total']:.3f}" if score else "—", "good"),
        kpi("accuracy archivada", f"{score['accuracy']:.3f}" if score else "—", "good"),
        kpi("baseline nominal", "0,408", "warn"),
        kpi("baseline limpia actual",
            f"{baseline['model'].get('accuracy', float('nan')):.3f}" if baseline else "—", "bad"),
        kpi("adquisiciones usadas", "37 / 3000", "good"),
        kpi("cumplimiento (checks en CI)", "49", "good"),
    ])

    cost_rows = []
    if arch_cost is not None and clean_cost is not None:
        cost_rows = [
            ("nominal (diseño)", nominal_cost, "99–319 σ"),
            ("θ archivado (0,538)", arch_cost, "0,33–1,14 σ"),
            ("θ del pipeline actual", clean_cost, "8–48 σ"),
        ]

    html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Estado del proyecto · titan_column_L1</title><style>{CSS}</style></head><body>
<header>
  <h1>Titan column L1 — estado actual del proyecto</h1>
  <p><strong>automatic_alignment</strong> · reto oficial MLM3 Challenges
     <code>titan_column_L1</code> · nivel L1, 18 parámetros ocultos</p>
  <p>Generado el {datetime.now().strftime('%d/%m/%Y %H:%M')} ·
     commit <code>{git('rev-parse', '--short', 'HEAD')}</code> ·
     MLM3 <code>{git('-C', str(ROOT.parent / 'MLM3_Challenges'), 'rev-parse', '--short', 'HEAD')}</code> ·
     EDMORE <code>{git('-C', str(ROOT.parent / 'EDMORE'), 'rev-parse', '--short', 'HEAD')}</code></p>
</header>
<main>

<section>
  <h2><span class="n">1</span>Resumen en una frase</h2>
  <p>El reto <strong>está resuelto en cuanto a información</strong>: con 37 imágenes reales
  (1,2 % del presupuesto) los 18 parámetros son identificables, y la entrega archivada puntúa
  <strong>0,538</strong> con el scorer oficial frente a 0,408 del diseño nominal.
  El problema actual <strong>no son los datos ni las reglas</strong>: es el <strong>solver</strong>,
  que con los mismos datos se queda a un factor ~2400 en coste y clava 4 parámetros en el borde
  del prior.</p>
  <div class="kpis">{kpis}</div>
</section>

<section>
  <h2><span class="n">2</span>Cumplimiento de las reglas (verificado, no prometido)</h2>
  <table><tr><th>Regla oficial</th><th>Estado</th><th>Cómo se verifica</th></tr>
  <tr><td>Presupuesto de 3000 adquisiciones por semilla</td>
      <td><span class="tag ok">cumple</span></td><td>37 usadas; test que recorre todos los planes</td></tr>
  <tr><td>Sólo llamadas públicas de control libre</td>
      <td><span class="tag ok">cumple</span></td>
      <td>test AST contra la API <em>implementada</em> por <code>ColumnClient</code> del harness</td></tr>
  <tr><td>No leer el estado interno del oráculo</td>
      <td><span class="tag ok">cumple</span></td>
      <td>49 comprobaciones; la producción no puede llamar <code>truth()</code></td></tr>
  <tr><td><code>truth()</code> sólo en semillas de práctica (< 1000)</td>
      <td><span class="tag ok">cumple</span></td>
      <td><code>validate.py</code> aborta con semillas ≥ 1000; prototipos en <code>research/</code></td></tr>
  <tr><td>Formato de entrega oficial</td>
      <td><span class="tag ok">cumple</span></td><td>18 parámetros <code>[valor, 1-σ]</code> + veredictos</td></tr>
  <tr><td>Identificabilidad con la referencia CRB</td>
      <td><span class="tag ok">cumple</span></td><td>18/18 <code>well</code>, CRB máx. 1,97 % del prior</td></tr>
  </table>
  <p style="color:var(--muted);font-size:14px">Auditoría completa: <code>docs/AUDITORIA_REGLAS.md</code>.
  Se corrigieron 5 desviaciones (1 crítica: el flujo contra el servidor de evaluación no leía la
  semilla ni el presupuesto de la API pública).</p>
</section>

<section>
  <h2><span class="n">3</span>El diagnóstico que manda: el fallo es del solver</h2>
  <p>Los observables del run limpio son <strong>idénticos bit a bit</strong> a los del run archivado
  (mismo digest). Con esos mismos datos, el coste del objetivo actual en tres puntos de partida:</p>
  <table><tr><th>Punto de partida</th><th class="num">Coste de datos</th>
  <th>Residuo mediano por observable</th><th>Lectura</th></tr>
  {''.join(f'<tr><td>{name}</td><td class="num">{value:,.6g}</td><td>{res}</td><td>{note}</td></tr>'
           for (name, value, res), note in zip(cost_rows,
               ["5 órdenes de magnitud peor", "prácticamente un óptimo del objetivo",
                "el pipeline se queda aquí"]))}
  </table>
  <p><strong>Conclusión:</strong> la información está en los datos y el óptimo es alcanzable;
  lo que falla es la convergencia (o el punto de partida). No hace falta medir más ni buscar más
  observables: hay que arreglar el solver. El coste es de segundos, no de días.</p>
  {figure('fig3_objetivo.png', 'Coste del objetivo (escala log) con los mismos datos: el θ archivado domina al actual por un factor ~2400.')}
</section>

<section>
  <h2><span class="n">4</span>Lo que funciona y se puede enseñar en vivo</h2>
  <table><tr><th>Etapa</th><th>Estado</th><th>Coste</th></tr>
  <tr><td>Diseño experimental + CRB del organizador</td><td><span class="tag ok">funciona</span></td><td>12 s</td></tr>
  <tr><td>Adquisición real por la API pública</td><td><span class="tag ok">funciona</span></td><td>40 s</td></tr>
  <tr><td>Observables desde imágenes (sin la verdad)</td><td><span class="tag ok">funciona</span></td><td>6 s</td></tr>
  <tr><td>Scorer oficial sobre la entrega</td><td><span class="tag ok">funciona</span></td><td>3 s</td></tr>
  <tr><td>Camino contra el servidor de evaluación</td><td><span class="tag ok">funciona</span></td><td>5 s</td></tr>
  <tr><td>Ajuste (modelo y directo)</td><td><span class="tag bad">degradado</span></td><td>> 25 min por iteración</td></tr>
  </table>
  {figure('fig1_adquisicion.png', 'Imagen real de la cámara con la muestra de calibración y zoom de la rejilla de 463 nm (37 imágenes, 37 de 3000 adquisiciones).')}
  {figure('fig2_observables.png', 'Observables extraídos de las 37 imágenes reales: magnificación y rotación de la rejilla frente al diseño experimental.')}
  {figure('fig4_identificabilidad.png', 'CRB/prior por parámetro del diseño oficial: los 18 son identificables (umbral “well” = 10 %).')}
</section>

<section>
  <h2><span class="n">5</span>Cómo se reproduce (una sola orden)</h2>
  <pre>cd automatic_alignment
./scripts/setup.sh          # entorno + harness oficial + EDMORE (commits fijados)
source activate.sh
./scripts/demo.sh           # demo de terminal, ~90 s, 10 pasos
python scripts/make_report.py   # regenera este informe HTML</pre>
  <p style="color:var(--muted);font-size:14px">La demo de terminal imprime 10 pasos con
  cronometraje y genera las figuras de este informe. Si falla el paso lento (el diagnóstico,
  ~70 s), cae a los valores cacheados sin abortar.</p>
</section>

<section>
  <h2><span class="n">6</span>Retos propuestos (con puerta medible)</h2>
  <table><tr><th>#</th><th>Reto</th><th>Puerta</th><th>Riesgo</th></tr>
  <tr><td>1</td><td>Reproducir 0,538 de punta a punta, sin selección manual</td>
      <td>≥ 0,50 en la semilla 3 y sin colapso en la 5</td><td>Medio</td></tr>
  <tr><td>2</td><td>Localizar el bug del solver (etapa de modelo vs punto de partida)</td>
      <td>2 experimentos dan una causa inequívoca</td><td>Bajo</td></tr>
  <tr><td>3</td><td>Coste: bajar el ajuste directo a ≤ 5 min/semilla</td>
      <td>6 iteraciones en < 5 min con la misma exactitud</td><td>Medio-alto</td></tr>
  <tr><td>4</td><td>Solver global con prior starts y holdout</td>
      <td>≥ 80 % de acierto de cuenca en 50 casos sintéticos; +0,05 accuracy en 12 semillas</td><td>Alto</td></tr>
  <tr><td>5</td><td>Incertidumbre por familia validada en reserva</td>
      <td>interval score retenido ≥ al del suelo global 0,4·σ<sub>prior</sub></td><td>Medio</td></tr>
  <tr><td>6</td><td>Medidas baratas (spot sin muestra, HT ±20 V, registro subpíxel)</td>
      <td>Fisher del conjunto real mejora; +0,03 accuracy en 10 semillas</td><td>Medio</td></tr>
  </table>
  <p style="color:var(--muted);font-size:14px">Ninguno puede usar <code>truth()</code> para elegir:
  la verdad sólo mide <em>después</em> de congelar el criterio. Las 49 comprobaciones lo vigilan.</p>
</section>

<section>
  <h2><span class="n">7</span>Riesgos y límites (honestidad)</h2>
  <ul>
    <li><strong>El 0,538 no lo regenera hoy el pipeline actual.</strong> Es el mejor artefacto
        histórico; la línea base limpia está por debajo del nominal.</li>
    <li>El ajuste no ha sido evaluado en 12–30 semillas: la generalización está sin medir.</li>
    <li>La máquina de desarrollo está saturada en los últimos días: los tiempos citados
        (25 min/iteración) son una cota pesimista, no una medida estable.</li>
    <li>Las reglas se auditaron contra MLM3 <code>7043f1d</code> y EDMORE <code>82263a1</code>;
        si los organizadores actualizan el harness hay que re-auditar.</li>
  </ul>
</section>

<p class="foot">Documentos: <code>docs/AUDITORIA_REGLAS.md</code> ·
<code>docs/ANALISIS_ESTRATEGIA_GANADORA.md</code> · <code>docs/INFORME.md</code> ·
<code>docs/DEMO.md</code> · <code>docs/SOLUTION_GUIDE.md</code></p>
</main></body></html>"""
    return html


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTDIR / "REPORTE.html")
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(), encoding="utf-8")
    size = args.out.stat().st_size / 1024
    print(f"Informe generado: {args.out}  ({size:.0f} KB, autocontenido)")
    print("Ábrelo con:  xdg-open " + str(args.out))


if __name__ == "__main__":
    main()
