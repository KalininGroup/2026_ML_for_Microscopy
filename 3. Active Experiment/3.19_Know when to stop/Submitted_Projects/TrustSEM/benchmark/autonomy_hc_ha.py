# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""H-C (ceiling of the benefit of another view) and H-A (no-two-modes flag outside 5 kV). See PROTOCOL-AUTONOMY.md. Already existing outputs only."""
import csv, collections
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent / "results"
L = lambda p: list(csv.DictReader(open(p)))
rng = np.random.default_rng(20261217)

def hc_interno():
    b = L(R / "claude_code_r2_R2-1/filas.csv"); a = L(R / "claude_code_r2_alta/filas.csv"); assert len(a) == len(b) == 24
    for x, y in zip(b, a): assert x["roi"] == y["roi"] and abs(float(x["verdad"]) - float(y["verdad"])) < 1e-6
    eb = np.array([float(x["error_pp"]) for x in b]); ea = np.array([float(x["error_pp"]) for x in a]); orc = np.minimum(eb, ea)
    print("H-C (a) interno 24 filas, B barata vs cara: barata %.2f | cara %.2f | oráculo %.2f | techo %.2f pp | cara gana en %d/24 | cara empeora >1 pp en %d/24" % (eb.mean(), ea.mean(), orc.mean(), eb.mean() - orc.mean(), (ea < eb).sum(), (ea > eb + 1).sum()))
    curva(eb, ea, "interno B")

def curva(ec, ee, nombre, costo_caro=25.0):
    """Request the expensive view for the k rows with the largest real gain (oracle) vs chance; mean cost = 1 + k/n*(costo_caro-1)."""
    n = len(ec); gan = ec - ee; orden = np.argsort(-gan)
    print("   curva error-coste (%s): k  coste  error-oráculo  error-azar  error-siempre-barata  error-siempre-cara" % nombre)
    for f in (0.0, 0.1, 0.25, 0.5, 1.0):
        k = int(round(f * n)); e_or = ec.copy(); e_or[orden[:k]] = ee[orden[:k]]
        azar = np.mean([np.where(np.isin(np.arange(n), rng.choice(n, k, replace=False)), ee, ec).mean() for _ in range(500)]) if k else ec.mean()
        # cost of "requesting another view" = cheap (1) + expensive (costo_caro) for the k rows: 1 + (k/n)*costo_caro (corrected 17 Dec: previously 1 + f*(costo_caro-1))
        print("      %3d%% (k=%d, k/n=%.1f%%)  %5.1f  %6.2f  %6.2f  %6.2f  %6.2f" % (100 * f, k, 100 * k / n, 1 + (k / n) * costo_caro, e_or.mean(), azar, ec.mean(), ee.mean()))
    # coverage: oracle abstention
    for cov in (1.0, 0.8, 0.6):
        k = int(round(cov * n)); print("      cobertura oracular %.0f%%: error barata aceptadas %.2f" % (100 * cov, np.sort(ec)[:k].mean()))

def hc_pares(nombre, ruta):
    d = L(ruta); g = collections.defaultdict(dict)
    for r in d: g[(r["specimen"], r["voltage"], r["mag"], r["etching"], r["kind"], r["sem"])][r["dwell"]] = r
    pares = [(v["low"], v["high"]) for v in g.values() if "low" in v and "high" in v]
    ec = np.array([float(a["error_pp"]) for a, b in pares]); ee = np.array([float(b["error_pp"]) for a, b in pares]); orc = np.minimum(ec, ee)
    print("H-C (b) 277 pares dwell bajo/alto, %s (n=%d pares): bajo %.2f | alto %.2f | oráculo %.2f | techo %.2f pp | alto gana en %.0f%% | alto empeora >1 pp en %.0f%%" % (nombre, len(pares), ec.mean(), ee.mean(), orc.mean(), ec.mean() - orc.mean(), 100 * (ee < ec).mean(), 100 * (ee > ec + 1).mean()))
    curva(ec, ee, nombre)
    return pares

def ha():
    d = [r for r in L(R / "robustez_n1/filas.csv")]
    print("H-A bandera 'sin dos modos' (N1 caso 277; fallback = media de entrenamiento):")
    for kv in ("5", "10", "20"):
        s = [r for r in d if r["voltage"] == kv]; fb = [float(r["error_pp"]) for r in s if r["fallback"] == "1"]; ok = [float(r["error_pp"]) for r in s if r["fallback"] == "0"]
        print("   %2s kV: n=%d reserva %.0f%% | error reserva %.2f | error con dos modos %.2f" % (kv, len(s), 100 * len(fb) / len(s), np.mean(fb) if fb else float("nan"), np.mean(ok)))
    s = [r for r in d if r["voltage"] in ("10", "20")]
    grp = np.array([r["specimen"] + "|" + r["voltage"] for r in s]); er = np.array([float(r["error_pp"]) for r in s]); fl = np.array([int(r["fallback"]) for r in s])
    def acept(f): return er[f == 0].mean()
    obs = acept(fl); nulos = []
    for _ in range(5000):
        fp = fl.copy()
        for g in np.unique(grp): i = np.where(grp == g)[0]; fp[i] = rng.permutation(fl[i])
        nulos.append(acept(fp))
    nulos = np.array(nulos)
    print("   10+20 kV (n=%d, reserva %.1f%%): MAE todas %.2f | aceptadas (con dos modos) %.2f | azar %.2f | ganancia %.2f | p=%.4f" % (len(s), 100 * fl.mean(), er.mean(), obs, nulos.mean(), nulos.mean() - obs, (nulos <= obs).mean()))
    for kv in ("10", "20"):
        i = np.array([r["voltage"] == kv for r in s]); sub_g = grp[i]; sub_e = er[i]; sub_f = fl[i]
        nl = []
        for _ in range(3000):
            fp = sub_f.copy()
            for g in np.unique(sub_g): j = np.where(sub_g == g)[0]; fp[j] = rng.permutation(sub_f[j])
            nl.append(sub_e[fp == 0].mean())
        print("      %s kV: aceptadas %.2f | azar %.2f | ganancia %.2f | p=%.4f" % (kv, sub_e[sub_f == 0].mean(), np.mean(nl), np.mean(nl) - sub_e[sub_f == 0].mean(), (np.array(nl) <= sub_e[sub_f == 0].mean()).mean()))
    for sp in sorted({r["specimen"] for r in s}):
        i = np.array([r["specimen"] == sp for r in s]); e = er[i]; f = fl[i]
        print("      %s: n=%d reserva %.0f%% | error con dos modos %.2f vs reserva %.2f" % (sp, i.sum(), 100 * f.mean(), e[f == 0].mean(), e[f == 1].mean() if f.sum() else float("nan")))

if __name__ == "__main__":
    hc_interno(); hc_pares("B", R / "robustez/filas.csv"); hc_pares("N1", R / "robustez_n1/filas.csv"); ha()
