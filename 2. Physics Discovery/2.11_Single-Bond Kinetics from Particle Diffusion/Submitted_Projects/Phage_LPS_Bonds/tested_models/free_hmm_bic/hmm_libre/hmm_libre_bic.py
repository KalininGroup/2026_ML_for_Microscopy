"""HMM gaussiano libre con selección del número de estados por BIC (reto 2.11).

Cada paso (dx, dy) entre frames consecutivos se modela como gaussiano 2D isotrópico de media 0
con varianza por eje s2[j] = 2·D_j·dt (+ ruido). Los estados se ordenan de rápido a lento
(estado 1 = más rápido ≈ 1 enlace). No usa etiquetas ni las tasas del README.

Uso:
  python hmm_libre_bic.py <public> <salida> [--sets examples_bonds] [--movies 8PXAOX,BWPU3Z]
                          [--K 1-8] [--trans bd|full|both] [--save-labels]

  --trans bd    : solo saltos a estados vecinos (nacimiento-muerte, como k±1)
  --trans full  : cualquier transición permitida
  --alpha 0.9 --nmax 6 : para nombrar estados con la ley D(k) = D1·k^-alpha (sin usar la verdad)
Salida:
  <salida>/bic_<set>.csv        logL, BIC, AIC y D por estado para cada video y K
  <salida>/mejor_K.csv          K elegido por BIC en cada video
  <salida>/eval_verdad.csv      si el video trae 'bonds': exactitud, ±1, ARI y NMI
  <salida>/estados_<video>_K<k>_<trans>.parquet  etiquetas por posición (con --save-labels)
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdhmm  # noqa: E402


def sequences(d):
    """Corta cada trayectoria en tramos sin huecos de frame y devuelve r² por paso."""
    d = d.sort_values(["track_id", "frame"])
    seg = (d.groupby("track_id").frame.diff() != 1).cumsum()
    d = d.assign(seg=seg)
    d["dx"] = d.groupby("seg").x_um.diff(); d["dy"] = d.groupby("seg").y_um.diff()
    s = d.dropna(subset=["dx"])
    s = s[s.groupby("seg").seg.transform("size") >= 3]
    lens = s.groupby("seg", sort=False).size().to_numpy()
    return s, (s.dx ** 2 + s.dy ** 2).to_numpy(float), lens


def n_params(K, trans):
    # varianzas + transiciones libres + probabilidades iniciales
    t = 2 * (K - 1) if trans == "bd" else K * (K - 1)
    return K + t + (K - 1)


def label_positions(d, s, states):
    """Pasa las etiquetas de los pasos a todas las posiciones (la primera de cada tramo toma la del paso siguiente)."""
    lab = pd.DataFrame({"track_id": s.track_id.to_numpy(), "frame": s.frame.to_numpy(), "estado": states})
    m = d[["track_id", "frame"] + (["bonds"] if "bonds" in d else [])].merge(lab, on=["track_id", "frame"], how="left")
    m = m.sort_values(["track_id", "frame"])
    m["estado"] = m.groupby("track_id").estado.transform(lambda v: v.bfill().ffill()).fillna(1).astype(int)
    return m


def evaluate(m, K, D=None, alpha=0.9, nmax=6):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    y, p = m.bonds.to_numpy(), m.estado.to_numpy()
    # (a) lectura ordinal directa: estado j = j enlaces
    e = np.abs(p - y)
    # (b) mapeo óptimo estado -> moda de bonds (cota superior: usa la verdad para nombrar los estados)
    mp = pd.Series(y).groupby(p).agg(lambda v: v.value_counts().idxmax())
    pm = mp.reindex(p).to_numpy()
    em = np.abs(pm - y)
    extra = {}
    if D is not None:
        # (c) nombrar cada estado por la ley D(k) = D1*k^-alpha, con D1 = D del estado más rápido (no usa la verdad)
        kk = np.clip(np.rint((D[0] / np.asarray(D)) ** (1 / alpha)), 1, nmax).astype(int)
        el = np.abs(kk[p - 1] - y)
        extra = dict(nombres_ley=json.dumps(kk.tolist()), exacto_ley=round(float((el == 0).mean()), 3), pm1_ley=round(float((el <= 1).mean()), 3))
    return dict(**extra, exacto_ordinal=round(float((e == 0).mean()), 3), pm1_ordinal=round(float((e <= 1).mean()), 3),
                exacto_mapeo=round(float((em == 0).mean()), 3), pm1_mapeo=round(float((em <= 1).mean()), 3),
                mapeo=json.dumps({int(k): int(v) for k, v in mp.items()}),
                ARI=round(adjusted_rand_score(y, p), 3), NMI=round(normalized_mutual_info_score(y, p), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("public"); ap.add_argument("salida")
    ap.add_argument("--sets", default="examples_bonds")
    ap.add_argument("--movies", default="")
    ap.add_argument("--K", default="1-8")
    ap.add_argument("--trans", default="bd", choices=["bd", "full", "both"])
    ap.add_argument("--save-labels", action="store_true")
    ap.add_argument("--n-iter", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.9, help="exponente de D(k) para nombrar estados")
    ap.add_argument("--nmax", type=int, default=6, help="N máximo al nombrar estados (6 o 18)")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    lo, hi = (int(x) for x in a.K.split("-")) if "-" in a.K else (int(a.K), int(a.K))
    Ks = list(range(lo, hi + 1))
    transs = ["bd", "full"] if a.trans == "both" else [a.trans]
    only = set(a.movies.split(",")) if a.movies else None
    rows, best, evals = [], [], []
    for st in a.sets.split(","):
        meta = pd.read_csv(f"{a.public}/{st}/movies.csv")
        for _, mm in meta.iterrows():
            if only and mm.movie_id not in only: continue
            d = pd.read_parquet(f"{a.public}/{st}/tracks/{mm.movie_id}.parquet")
            dt = float(mm.dt_s)
            s, r2, lens = sequences(d)
            batches = bdhmm.make_batches(r2, lens)
            n = len(r2)
            for tr in transs:
                fits = {}
                for K in Ks:
                    t0 = time.time()
                    fr = bdhmm.fit(r2, lens, K, n_iter=a.n_iter, birth_death=(tr == "bd"), batches=batches)
                    k = n_params(K, tr)
                    bic = -2 * fr["ll"] + k * np.log(n); aic = -2 * fr["ll"] + 2 * k
                    D = fr["s2"] / (2 * dt)
                    occ = fr["post"].mean(0)
                    rows.append(dict(set=st, movie_id=mm.movie_id, condition_id=mm.get("condition_id", ""), dt_s=dt, trans=tr, K=K,
                                     n_pasos=n, logL=round(fr["ll"], 1), BIC=round(bic, 1), AIC=round(aic, 1),
                                     D_estados=json.dumps([round(x, 4) for x in D]), ocupacion=json.dumps([round(x, 3) for x in occ]),
                                     confianza_media=round(float(fr["post"].max(1).mean()), 3), iter=fr["iters"], seg=round(time.time() - t0, 1)))
                    fits[K] = fr
                    print(f"{mm.movie_id} {tr} K={K} BIC={bic:.0f} D={np.round(D, 3).tolist()} ({time.time() - t0:.1f}s)", flush=True)
                sub = [r for r in rows if r["movie_id"] == mm.movie_id and r["trans"] == tr]
                kb = min(sub, key=lambda r: r["BIC"])["K"]
                ka = min(sub, key=lambda r: r["AIC"])["K"]
                best.append(dict(set=st, movie_id=mm.movie_id, condition_id=mm.get("condition_id", ""), trans=tr, K_BIC=kb, K_AIC=ka))
                need = sorted({kb, 6} & set(Ks)) if "bonds" in d else [kb]
                for K in need:
                    states = bdhmm.viterbi_all(r2, fits[K]) + 1
                    if a.save_labels or "bonds" in d:
                        m = label_positions(d, s, states)
                        if a.save_labels:
                            m.to_parquet(f"{a.salida}/estados_{mm.movie_id}_K{K}_{tr}.parquet")
                        if "bonds" in d:
                            evals.append(dict(movie_id=mm.movie_id, trans=tr, K=K, elegido_por_BIC=(K == kb), **evaluate(m, K, D=fits[K]["s2"] / (2 * dt), alpha=a.alpha, nmax=a.nmax)))
    pd.DataFrame(rows).to_csv(f"{a.salida}/bic_{a.sets.replace(',', '-')}.csv", index=False)
    pd.DataFrame(best).to_csv(f"{a.salida}/mejor_K.csv", index=False)
    if evals:
        E = pd.DataFrame(evals); E.to_csv(f"{a.salida}/eval_verdad.csv", index=False); print(E.to_string(index=False))
    print(pd.DataFrame(best).to_string(index=False))


if __name__ == "__main__":
    main()
