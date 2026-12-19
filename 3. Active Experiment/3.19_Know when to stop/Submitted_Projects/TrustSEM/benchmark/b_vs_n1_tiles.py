# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""B (frozen) versus N1 on the 114 tiles of E2. Written protocol: PROTOCOL-AUTONOMY.md (section «B»). One single run only."""
import csv, os, sys
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
os.environ["EXTRA"] = "0"
import claude_code_r2 as b
import extra_data, harness
from final_campaign import leer, MAGENTA
b.VISTA = "bse_low"
ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
L = lambda p: list(csv.DictReader(open(p)))
tes = L(AQUI / "results/campana_final/e2_teselas.csv")
salida = AQUI / "results/campana_final"; filas = []
for ret in sorted({r["specimen"] for r in tes}):
    m = b.Metodo(); m.fit(harness.VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] != ret]))
    ex = extra_data.DatosExtra({ret}); cache = {}
    for r in [t for t in tes if t["specimen"] == ret]:
        if r["id"] not in cache: cache[r["id"]] = leer(ex, r["id"])
        img, rgb = cache[r["id"]]; y, x = int(r["y"]), int(r["x"]); tile = img[y:y + 512, x:x + 512]
        mk = np.all(rgb[y:y + 512, x:x + 512] == MAGENTA, -1); v = float(mk.mean())
        f = b._rasgos(b.normalize(tile)).reshape(-1, 14)
        idx = np.random.default_rng(b.SEMILLA + 1).choice(len(f), size=min(b.SUBMUESTRA_PREDICCION, len(f)), replace=False)
        pred = float(np.mean(m.bosque.predict_proba(f[idx])[:, m.pos] > 0.5))
        filas.append(dict(specimen=ret, id=r["id"], kind=r["kind"], etching=r["etching"], y=y, x=x, truth=round(v, 5), pred_b=round(pred, 5), pred_n1=r["pred"], fallback_n1=r["fallback"],
                          err_b=round(100 * abs(pred - v), 3), err_n1=r["err_n1"], err_const=r["err_const"]))
    print(ret, "listo", flush=True)
with (salida / "e2_b_vs_n1.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
print("B frente a N1 en %d teselas" % len(filas))
mac = []
for sp in sorted({r["specimen"] for r in filas}):
    s = [r for r in filas if r["specimen"] == sp]; eb = np.array([float(r["err_b"]) for r in s]); en = np.array([float(r["err_n1"]) for r in s]); ec = np.array([float(r["err_const"]) for r in s])
    print("  %-11s n=%3d  B %.2f | N1 %.2f | media de entrenamiento %.2f | N1 mejor que B en %d teselas | N1−B %+.2f" % (sp, len(s), eb.mean(), en.mean(), ec.mean(), (en < eb).sum(), en.mean() - eb.mean()))
    mac.append((eb.mean(), en.mean(), ec.mean()))
print("  macro: B %.2f | N1 %.2f | media de entrenamiento %.2f" % tuple(np.mean(mac, axis=0)))
campos = {}
for r in filas: campos.setdefault((r["specimen"], r["kind"], r["etching"]), []).append(r)
cb = [np.mean([float(x["err_b"]) for x in v]) for v in campos.values()]; cn = [np.mean([float(x["err_n1"]) for x in v]) for v in campos.values()]
print("  por campo (%d campos): B %.2f | N1 %.2f | N1 mejor en %d campos" % (len(campos), np.mean(cb), np.mean(cn), sum(n < b_ for n, b_ in zip(cn, cb))))
