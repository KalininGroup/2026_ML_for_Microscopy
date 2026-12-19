# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""I1 (B vs N1 disagreement) and I2 (boundary-based interval). See PROTOCOL-AUTONOMY.md. Already existing outputs only (I1) and N1 on the 277 BSE images (I2)."""
import csv, os, sys
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
R = AQUI / "results"
rng = np.random.default_rng(20261217)
L = lambda p: list(csv.DictReader(open(p)))

def prueba(grupos, riesgo, error, n_perm=5000):
    """Accepts the 50 % with the lowest risk within each specimen. Returns (MAE all, MAE accepted, permuted mean, p)."""
    def mae_acept(rg):
        v = []
        for g in np.unique(grupos):
            i = np.where(grupos == g)[0]; k = len(i) // 2 + (len(i) % 2)
            v.extend(error[i][np.argsort(rg[i], kind="stable")[:k]])
        return float(np.mean(v))
    obs = mae_acept(riesgo); nulls = []
    for _ in range(n_perm):
        rp = riesgo.copy()
        for g in np.unique(grupos):
            i = np.where(grupos == g)[0]; rp[i] = rng.permutation(riesgo[i])
        nulls.append(mae_acept(rp))
    nulls = np.array(nulls)
    return float(error.mean()), obs, float(nulls.mean()), float((nulls <= obs).mean())

def i1():
    # (a) internal, 24 rows
    b = L(R / "claude_code_r2_R2-1/filas.csv"); n = L(R / "raiz_n1_interno/filas.csv"); assert len(b) == len(n) == 24
    for x, y in zip(b, n): assert x["roi"] == y["roi"] and abs(float(x["verdad"]) - float(y["verdad"])) < 1e-6
    g = np.array([x["specimen"] for x in n]); rk = np.array([abs(float(x["fraction"]) - float(y["fraction"])) for x, y in zip(b, n)])
    er = np.array([float(y["error_pp"]) for y in n])
    print("I1 (a) interno 24 filas:  MAE todas %.2f | aceptadas %.2f | azar %.2f | p=%.4f" % prueba(g, rk, er))
    # (b) 277
    bb = {r["id"]: r for r in L(R / "robustez/filas.csv")}; nn = L(R / "robustez_n1/filas.csv")
    nn = [r for r in nn if r["id"] in bb]
    g = np.array([r["specimen"] for r in nn]); rk = np.array([abs(float(bb[r["id"]]["pred"]) - float(r["pred"])) for r in nn]); er = np.array([float(r["error_pp"]) for r in nn])
    print("I1 (b) 277 imágenes (n=%d): MAE todas %.2f | aceptadas %.2f | azar %.2f | p=%.4f" % ((len(nn),) + prueba(g, rk, er)))
    fb = np.array([int(r["fallback"]) for r in nn], float)
    print("   [descriptivo] bandera 'sin dos modos' como riesgo: MAE todas %.2f | aceptadas %.2f | azar %.2f | p=%.4f" % prueba(g, fb + 1e-6 * rk, er))

def i2():
    from scipy.ndimage import binary_erosion, binary_dilation, generate_binary_structure, iterate_structure
    sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
    os.environ["EXTRA"] = "0"
    import raiz_n1_fable as n1, extra_data, harness
    yy, xx = np.ogrid[-3:4, -3:4]; st = (yy * yy + xx * xx) <= 9   # disk r=3
    ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
    salida = R / "i2_intervalo"; salida.mkdir(parents=True, exist_ok=True)
    filas = []
    for ret in sorted({r["specimen"] for r in ds.regions}):
        m = n1.Metodo(); m.fit(harness.VistaEntrenamiento(ds, [r for r in ds.regions if r["specimen"] != ret]))
        ex = extra_data.DatosExtra({ret})
        for f in ex.filas(detector="BSE"):
            try: img, mk = ex.cargar(f["id"], lado=1024)
            except FileNotFoundError: continue
            seg, info = n1.segmentar(img, m.oscuro)
            if seg is None: continue
            lo = float(binary_erosion(seg, st).mean()); hi = float(binary_dilation(seg, st).mean()); v = float(mk.mean())
            filas.append(dict(specimen=ret, id=f["id"], kv=f["voltage"] // 1000, lo=lo, mid=float(seg.mean()), hi=hi, truth=v, inside=int(lo <= v <= hi), width_pp=100 * (hi - lo)))
    with (salida / "filas.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    ins = np.array([r["inside"] for r in filas]); wd = np.array([r["width_pp"] for r in filas])
    print("I2 (n=%d, sin fallback): cobertura %.1f %% | anchura media %.1f pp" % (len(filas), 100 * ins.mean(), wd.mean()))
    for sp in sorted({r["specimen"] for r in filas}):
        s = [r for r in filas if r["specimen"] == sp]; print("   ", sp, len(s), "cobertura %.1f %%" % (100 * np.mean([r["inside"] for r in s])), "anchura %.1f" % np.mean([r["width_pp"] for r in s]))
    for kv in (5, 10, 20):
        s = [r for r in filas if r["kv"] == kv]; print("    %d kV" % kv, len(s), "cobertura %.1f %%" % (100 * np.mean([r["inside"] for r in s])), "anchura %.1f" % np.mean([r["width_pp"] for r in s]))

if __name__ == "__main__":
    i1()
    if "--i2" in sys.argv: i2()
