"""Fase 1 del reto 1.18 (solo VALIDACION sintetica): A) filtros por repeticion, B) escala, C) defectos quitados o movidos.
Buscador y evaluador oficiales sin modificar. Hiperparametro limit: n. de escenas (0 = todas)."""
import argparse, csv, json, os, subprocess, sys, tarfile, time, traceback, urllib.request
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
a = argparse.ArgumentParser(); a.add_argument("--limit", type=int, default=0); a.add_argument("--tag", default="fase1"); a.add_argument("--parts", default="ACB"); a, _ = a.parse_known_args()
BUCKET, PREFIX = os.environ["RESULTS_BUCKET"], "datasets/reto118"; STARTER = "cd3a2869c19a840492ccdd50ed6e9e414465baf3"
W = Path("/tmp/r118"); W.mkdir(exist_ok=True); D = W / "ladder"; OUT = W / "out"; OUT.mkdir(exist_ok=True)
import boot; boot.ready(W)
import boto3; s3 = boto3.client("s3", "us-east-1")
import numpy as np
from multiprocessing import get_context
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import filters as F
from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics as lm, match_coordinates as mc, pooled

SKIP_C = ("bm3d", "grupo_pca", "grupo_dino_pixel")  # variantes casi repetidas; en C cuestan mucho tiempo
def seed(*k): return np.random.default_rng([abs(hash_(str(z))) for z in k])
def hash_(s): import zlib; return zlib.crc32(s.encode())
def row(part, r, m, z, dt, **k): return dict(part=part, scene=r["group_id"][-5:], method=m, s=round(dt, 3), **{q: z[q] for q in ("tp", "fp", "fn", "f1", "mean_error_px", "matched_distance_sum_px")}, **k)

def A(r):
    im, xy = read_sample(D, r); out, P = [], {}
    for m, f in F.METHODS.items():
        t = time.time(); P[m] = predict(f(im)); z = lm(P[m]["xy"], xy); out.append(row("A", r, m, z, time.time() - t, level=r["noise_level"][-2:], image_id=r["image_id"], conf=P[m]["image_confidence"]))
    g = dict((int(j), e) for (_, j), e in zip(*mc(P["gauss1"]["xy"], xy)))
    for q in out:
        h = dict((int(j), e) for (_, j), e in zip(*mc(P[q["method"]]["xy"], xy))); c = sorted(set(g) & set(h))
        q["common_n"], q["common_err_sum"], q["common_gauss_sum"] = len(c), sum(h[j] for j in c), sum(g[j] for j in c)
    return out

def clean(r): im, xy = read_sample(D, r); im = np.clip(im, 0, None); return im / np.percentile(im, 99.8), xy
def shot(x, peak, rng): return rng.poisson(np.clip(x, 0, None) * peak + .3).astype(float)

def B(r):  # misma escena a otro tamano de pixel, con ruido Poisson anadido despues; tolerancia oficial 2 px
    im, xy = clean(r); out = []
    for s in (1, 1.5, 2, 3):
        up = im if s == 1 else nd.zoom(im, s, order=3, grid_mode=True, mode="nearest"); q = (xy + .5) * s - .5
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < up.shape[1]) & (q[:, 1] < up.shape[0]); q = q[ok]
        for peak in (5, 15, 60):
            x = shot(up, peak, seed(r["group_id"], s, peak)); est = F.spot_sigma(x)
            def scaled(f, k):
                if abs(k - 1) < .12: return f(x)
                d = nd.zoom(nd.gaussian_filter(x, max(k * .4, 0)), 1 / k, order=1, grid_mode=True, mode="nearest") if k > 1 else x
                y = f(d); return nd.zoom(y, np.array(x.shape) / y.shape, order=3, grid_mode=True, mode="nearest")
            k = np.clip(est / SPOT0, 1, 5)
            for m, f in {"gauss1": F.METHODS["gauss1"], "gauss_escala_conocida": lambda x: nd.gaussian_filter(F.norm(x), s), "gauss_escala_medida": lambda x: nd.gaussian_filter(F.norm(x), k),
                         "pca": F.pca, "pca_escala_conocida": lambda x: scaled(F.pca, s), "pca_escala_medida": lambda x: scaled(F.pca, k), "bm3d": F.bm3d}.items():
                t = time.time(); z = lm(predict(f(x))["xy"], q); out.append(row("B", r, m, z, time.time() - t, scale=s, peak=peak, spot=est))
    return out

def C(r):  # quitar o mover UNA columna interior y ver si el metodo la "repara"
    im, xy = clean(r); rng = seed(r["group_id"], "def"); d = cKDTree(xy).query(xy, 5)[0]; nn = d[:, 1]
    good = np.where((d[:, 4] < 1.6 * nn) & (xy > 14).all(1) & (xy < 113).all(1) & (nn > 6))[0]; out = []
    if not len(good): return out
    yy, xx = np.indices(im.shape)
    for i in rng.choice(good, min(2, len(good)), replace=False):
        (cx, cy), rad = xy[i], nn[i] * .55; dist = np.hypot(xx - cx, yy - cy); w = np.clip((rad - dist) / 1.5 + .5, 0, 1)
        bg = np.percentile(im[(dist > rad - 1) & (dist < rad + 1)], 25); spot = (im - bg) * w; vac = im - np.maximum(spot, 0)
        th = rng.uniform(0, 2 * np.pi); v = np.array([np.cos(th), np.sin(th)]) * .25 * nn[i]; new = xy[i] + v
        mov = vac + np.maximum(nd.shift(np.maximum(spot, 0), v[::-1], order=3), 0)
        for peak in (5, 15, 60):
            xv, xm, x0 = [shot(q, peak, seed(r["group_id"], i, peak, n)) for n, q in enumerate((vac, mov, im))]
            for m, f in ((k, v) for k, v in F.METHODS.items() if k not in SKIP_C):
                pv, pm, p0 = [predict(f(q))["xy"] for q in (xv, xm, x0)]
                near = lambda p, c, t=2.: (lambda e: (e.min() <= t, p[e.argmin()]))(np.hypot(*(p - c).T)) if len(p) else (False, None)
                ok, b = near(pm, new, max(2., .4 * nn[i]))
                out.append(dict(part="C", scene=r["group_id"][-5:], method=m, peak=peak, col=int(i), invented=int(near(pv, xy[i])[0]), seen_before=int(near(p0, xy[i])[0]), moved_found=int(ok),
                                pull=float(-(b - new) @ v / (v @ v)) if ok else "", moved_err=float(np.hypot(*(b - new))) if ok else ""))
    return out

def safe(a):
    f, r = a
    try: return globals()[f](r)
    except Exception: traceback.print_exc(); return [dict(part="ERR", scene=r["group_id"][-5:], method=f, err=traceback.format_exc()[-300:])]

def save(name, rows):
    if not rows: return
    k = list(dict.fromkeys(q for r in rows for q in r)); p = OUT / f"{name}.csv"
    with open(p, "w", newline="") as fh: w = csv.DictWriter(fh, k); w.writeheader(); w.writerows(rows)
    s3.upload_file(str(p), BUCKET, f"{PREFIX}/results/{a.tag}/{p.name}")

if __name__ == "__main__":
    R = read_manifest(D, "validation"); G = sorted({r["group_id"] for r in R}); S = {}
    if a.limit: G = G[:: max(1, len(G) // a.limit)][: a.limit]
    R = [r for r in R if r["group_id"] in G]; R0 = [r for r in R if r["noise_level"] == "noise-00"]
    SPOT0 = float(np.median([F.spot_sigma(read_sample(D, r)[0]) for r in R0])); S["ancho_nominal_px"] = SPOT0; print("ancho nominal", SPOT0, flush=True)
    # control: baseline oficial en las 9 escenas de ladder-30 (primeras 30) y PCA en las 160 imagenes de la prueba local
    with get_context("fork").Pool(os.cpu_count()) as pool:
        for part, rows in (("A", R), ("C", R0), ("B", R0)):
            if part not in a.parts: continue
            t = time.time(); L = [q for z in pool.imap_unordered(safe, [(part, r) for r in rows], 1) for q in z]; err = [q for q in L if q["part"] == "ERR"]; L = [q for q in L if q["part"] != "ERR"]
            save(part, L); S[part] = dict(filas=len(L), errores=len(err), ejemplo=err[:2], s=round(time.time() - t)); print(part, S[part], flush=True)
            if part == "A":
                T = {}; rng = np.random.default_rng(0); scenes = sorted({q["scene"] for q in L}); by = {}
                for q in L: by.setdefault(q["method"], {}).setdefault(q["scene"], np.zeros(4)); by[q["method"]][q["scene"]] += [q["tp"], q["fp"], q["fn"], q["matched_distance_sum_px"]]
                f1 = lambda v: 2 * v[0] / (2 * v[0] + v[1] + v[2]); boot = [rng.choice(len(scenes), len(scenes)) for _ in range(2000)]; X = {m: np.array([b[s] for s in scenes]) for m, b in by.items()}
                for m in F.METHODS:
                    q = [z for z in L if z["method"] == m]; p = pooled(q); n = sum(z["common_n"] for z in q)
                    df = [f1(X[m][i].sum(0)) - f1(X["gauss1"][i].sum(0)) for i in boot]; de = [(lambda u, g: u[3] / u[0] - g[3] / g[0])(X[m][i].sum(0), X["gauss1"][i].sum(0)) for i in boot]
                    T[m] = dict(p, dF1_ic95=np.percentile(df, [2.5, 97.5]).round(4).tolist(), dErr_ic95=np.percentile(de, [2.5, 97.5]).round(4).tolist(), err_comun=sum(z["common_err_sum"] for z in q) / n, err_comun_gauss=sum(z["common_gauss_sum"] for z in q) / n,
                                fallos=sum(z["f1"] < .8 for z in q), s_por_imagen=float(np.mean([z["s"] for z in q])), por_nivel={l: [round(pooled(y)["f1"], 4), round(pooled(y)["mean_error_px"], 3), pooled(y)["fp"], pooled(y)["fn"]] for l in sorted({z["level"] for z in q}) for y in [[z for z in q if z["level"] == l]]})
                S["A_resumen"] = T; c30 = [z for z in L if z["scene"] < "00030"]
                S["control_ladder30"] = {m: [pooled(y)[k] for k in ("n_images", "f1", "mean_error_px")] for m in ("cruda", "gauss1") for y in [[z for z in c30 if z["method"] == m]] if y}
                s160 = {g[-5:] for g in sorted({r["group_id"] for r in R})[::3]}; y = [z for z in L if z["method"] == "pca" and z["scene"] in s160 and z["level"] in ("00", "03", "06", "09", "11")]; S["control_pca160"] = [pooled(y)[k] for k in ("n_images", "f1", "mean_error_px")]
            if part == "C":
                S["C_resumen"] = {m: {p: dict(n=len(y), vacante_rellenada=np.mean([z["invented"] for z in y]).round(3), vista_antes=np.mean([z["seen_before"] for z in y]).round(3), movida_hallada=np.mean([z["moved_found"] for z in y]).round(3),
                    tiron_a_la_red=np.mean([z["pull"] for z in y if z["pull"] != ""] or [np.nan]).round(3), err_movida=np.mean([z["moved_err"] for z in y if z["moved_err"] != ""] or [np.nan]).round(3)) for p in (5, 15, 60) for y in [[z for z in L if z["method"] == m and z["peak"] == p]]} for m in F.METHODS if m not in SKIP_C}
            if part == "B":
                S["B_resumen"] = {m: {f"x{s} pico{p}": [round(pooled(y)["f1"], 4), round(pooled(y)["mean_error_px"] or 0, 3), pooled(y)["fp"], pooled(y)["fn"]] for s in (1, 1.5, 2, 3) for p in (5, 15, 60) for y in [[z for z in L if z["method"] == m and z["scale"] == s and z["peak"] == p]]} for m in dict.fromkeys(z["method"] for z in L)}
                S["B_ancho_medido"] = {f"x{s} pico{p}": np.percentile([z["spot"] for z in L if z["scale"] == s and z["peak"] == p], [10, 50, 90]).round(2).tolist() for s in (1, 1.5, 2, 3) for p in (5, 15, 60)}
            s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/results/{a.tag}/resumen.json", Body=json.dumps(S, indent=1, default=str))
    print(json.dumps({k: v for k, v in S.items() if "control" in k}, indent=1))
