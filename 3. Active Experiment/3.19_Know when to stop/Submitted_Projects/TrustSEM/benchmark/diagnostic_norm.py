# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Do the predictions move with the image? Usage: python diagnostic_norm.py <carpeta> [<carpeta> ...] (internal rows)."""
import csv
import statistics as st
import sys
from pathlib import Path

RES = Path(__file__).parent / "results"

for nombre in sys.argv[1:]:
    filas = list(csv.DictReader(open(RES / nombre / "filas.csv")))
    disp, corr, por_muestra = [], [], {}
    print(f"== {nombre}")
    for i in range(0, len(filas), 4):
        g = filas[i:i + 4]
        p = [100 * float(f["fraction"]) for f in g]
        v = [100 * float(f["verdad"]) for f in g]
        disp.append(st.pstdev(p) / st.pstdev(v))
        corr.append(st.correlation(p, v) if st.pstdev(p) else 0.0)
        por_muestra.setdefault(g[0]["specimen"], []).extend(float(f["error_pp"]) for f in g)
        print(f"  prueba {g[0]['specimen']:11s} predice {min(p):3.0f}-{max(p):2.0f} | verdad {min(v):2.0f}-{max(v):2.0f} | correl {corr[-1]:+.2f}")
    print(f"  MAE {st.mean(float(f['error_pp']) for f in filas):.2f} | dispersión {st.mean(disp):.2f} | correlación media {st.mean(corr):+.2f} | "
          + " · ".join(f"{k} {st.mean(x):.2f}" for k, x in sorted(por_muestra.items())))
