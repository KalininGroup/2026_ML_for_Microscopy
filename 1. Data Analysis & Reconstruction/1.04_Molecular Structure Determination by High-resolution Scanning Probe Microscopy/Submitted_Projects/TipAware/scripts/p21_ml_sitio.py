"""Machine learning on simulations for the site of molecule 4, validated against its own limits.

Plan and acceptance criteria were committed before running; parameters and criteria: configs/ml.yaml.

Usage:
  python -u scripts/p21_ml_sitio.py datos     # real poses, rotated windows, synthetic cases and features
  python -u scripts/p21_ml_sitio.py evaluar   # models, leave-one-domain-out validation, baselines, levels, P1, P3
  python -u scripts/p21_ml_sitio.py m4        # out-of-distribution check and application to the measured stack (if allowed)
  (other stages: conocidas, qtaim, descriptores, dentro; see the end of the file)

Frame: everything is done in the frame of the EXPERIMENT. Each simulation is rotated with the real pose of its face
and amplitude (the one from p4_aplicacion_sitio.py, recomputed and checked against its table), and the crop is centred
on the site. Synthetic cases and the measured stack thus share orientation, pixel and scan axis (the noise is
correlated along x, as the real one).
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from afmstruct.score import apply_pose  # noqa: E402

C = yaml.safe_load(open(ROOT / "configs/ml.yaml"))
CFG = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
OUT = ROOT / C["salida"]
TAB = ROOT / C["tablas"]
GROUPS = C["grupos"]
K = C["casos"]
FACES, AMPS = CFG["registro"]["caras"], CFG["ppafm"]["amplitudes_A"]
R = K["radio_px"]
M = K["busqueda_px"]
PAD = M + K["desplazamiento_px"] + 4                  # como p3: margen para desplazar y derivar sin salirse
NN = 2 * R + 1                                         # lado del recorte que se compara
DOMS = list(C["dominios"])


def dom_groups(d):
    return C["dominios"][d].get("grupos", GROUPS)


# ----------------------------------------------------------------------------------------------- geometría y marco
def load_p4():
    """Importa p4 sin sus opciones de línea de órdenes (pose del método, sin --punta ni --bloque)."""
    import importlib
    saved = sys.argv
    sys.argv = [saved[0]]
    try:
        return importlib.import_module("p4_aplicacion_sitio")
    finally:
        sys.argv = saved


def window(df, reg, shape, y0, y1, x0, x1, pad_px=40):
    """Ventana [y0:y1, x0:x1] del marco experimental (puede salirse de él) de una pila simulada girada con `reg`.

    Reproduce la geometría de afmstruct.score.apply_pose (espejo, giro, relleno, recorte con shift_px), sin
    interpolar en z: devuelve la pila en la malla z simulada. Píxel experimental (y, x) ↔ rot[y + r − py, x + c − px].
    """
    ny, nx = shape
    base = df[:, :, ::-1] if reg.mirror else df
    rot = ndi.rotate(base, reg.angle_deg, axes=(2, 1), reshape=True, order=1, mode="nearest")
    py, px = max(0, ny - rot.shape[1]) // 2 + pad_px, max(0, nx - rot.shape[2]) // 2 + pad_px
    r, c = reg.shift_px
    oy, ox = y0 + r - py, x0 + c - px
    m = max(0, -oy, -ox, oy + (y1 - y0) - rot.shape[1], ox + (x1 - x0) - rot.shape[2]) + 1
    rp = np.pad(rot, ((0, 0), (m, m), (m, m)), mode="edge")
    return rp[:, oy + m:oy + m + (y1 - y0), ox + m:ox + m + (x1 - x0)].astype(np.float32)


def site_exp(p4, face, amp, reg):
    """Centro del sitio en el marco experimental, con la misma imagen marcadora que p4.local_scores."""
    shape = p4.EXP.df_Hz.shape[1:]
    d = np.load(p4.OUT / "H" / face / p4.dfname(amp))
    z = d["z"]
    cx, cy = p4.site_px(face)
    marker = np.zeros((len(z),) + d["df"].shape[1:], np.float32)
    marker[:, cy - 2:cy + 3, cx - 2:cx + 3] = 1.0
    full = SimpleNamespace(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=reg.z0_index)
    mk = apply_pose(marker, z, p4.EXP.z_A, full, shape, fill="constant")[0]
    sy, sx = np.unravel_index(np.argmax(ndi.gaussian_filter(mk, 2)), mk.shape)
    return int(sy), int(sx)


def at_heights(stack, z, z0, rel):
    q = (z0 + rel - z[0]) / (z[1] - z[0])
    lo = np.clip(np.floor(q).astype(int), 0, len(z) - 2)
    w = (q - lo)[:, None, None]
    return (1 - w) * stack[lo] + w * stack[lo + 1]


def standardize_rows(a):
    a = a - a.mean(-1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------------------------- estado compartido
G = {}   # se llena antes de crear el Pool (fork): los procesos hijos lo heredan sin copiarlo


def _pose_job(args):
    p4 = G["p4"]
    return p4.pose(args)


def _rot_job(key):
    dom, g, f, a = key
    reg, (sy, sx) = G["poses"][(f, a)], G["sites"][(f, a)]
    d = np.load(ROOT / C["dominios"][dom]["dir"] / g / f / C["dominios"][dom]["archivo"].format(a=a))
    w = window(d["df"], reg, G["shape"], sy - R - PAD, sy + R + PAD + 1, sx - R - PAD, sx + R + PAD + 1)
    return key, w, d["z"]


def make_case(seed, dom, g):
    rng = np.random.default_rng(seed)
    f, a = FACES[rng.integers(len(FACES))], AMPS[rng.integers(len(AMPS))]
    st, zst = G["bank"][(dom, g, f, a)], G["zb"][(dom, g, f, a)]
    z0 = rng.uniform(*K["z0_verdad_A"])
    obs = at_heights(st, zst, z0, G["rel"])
    ns = len(G["rel"])
    common = rng.integers(-K["desplazamiento_px"], K["desplazamiento_px"] + 1, 2)
    drift = np.cumsum(rng.normal(0, K["deriva_px_por_corte"], (ns, 2)), axis=0)
    drift -= drift[0]
    shift = np.clip(np.round(common + drift).astype(int), -(PAD - M), PAD - M)
    n = NN + 2 * M
    out = np.empty((ns, n, n), np.float32)
    for k in range(ns):
        y0, x0 = PAD - M + shift[k, 0], PAD - M + shift[k, 1]
        out[k] = obs[k, y0:y0 + n, x0:x0 + n]
    noise = ndi.gaussian_filter1d(rng.normal(0, 1, out.shape), K["ruido_correlacion_px"], axis=2)
    out += (noise * K["ruido_Hz"] / noise.std()).astype(np.float32)
    return out, f, a, z0


def features(obs):
    """Variables de un recorte (11, NN+2M, NN+2M): perfiles de ajuste por corte, apariencia alineada, −LoG."""
    ns, P = obs.shape[0], NN * NN
    shifts = [(dy, dx) for dy in range(2 * M + 1) for dx in range(2 * M + 1)]
    O = np.empty((ns, len(shifts), P), np.float32)
    for i, (dy, dx) in enumerate(shifts):
        O[:, i] = obs[:, dy:dy + NN, dx:dx + NN].reshape(ns, P)
    O = standardize_rows(O)
    best_dom = np.zeros((len(G["tpl"]), len(GROUPS)), np.float32)
    prof = np.zeros((len(GROUPS), ns), np.float32)
    shift_best, s_best = (M, M), -np.inf
    for di, (dom, (T, meta)) in enumerate(G["tpl"].items()):
        S = np.stack([T[k] @ O[k].T for k in range(ns)], axis=1)             # (plantillas, cortes, desplazamientos)
        mean = S.mean(1)
        for gi in range(len(GROUPS)):
            idx = np.flatnonzero(meta == gi)
            if len(idx) == 0:
                best_dom[di, gi] = np.nan
                continue
            sub = mean[idx]
            t, i = np.unravel_index(np.argmax(sub), sub.shape)
            best_dom[di, gi] = sub[t, i]
            if dom == C["dominio_plantillas"]:
                prof[gi] = S[idx[t], :, i]
                if sub[t, i] > s_best:
                    s_best, shift_best = sub[t, i], shifts[i]
    dy, dx = shift_best
    crop = obs[:, dy:dy + NN, dx:dx + NN]
    z = standardize_rows(crop.reshape(ns, -1)).reshape(crop.shape) * NN       # z-score por corte (sd ≈ 1)
    b = C["variables"]["reduccion_apariencia"]
    m = (NN // b) * b
    app = z[:, :m, :m].reshape(ns, m // b, b, m // b, b).mean((2, 4))
    lg = np.stack([-ndi.gaussian_laplace(s.astype(np.float64), G["log_sigma_px"]) for s in z])
    c, h = NN // 2, C["variables"]["centro_px"]
    yy, xx = np.mgrid[:NN, :NN]
    disk = (yy - c) ** 2 + (xx - c) ** 2 <= G["rmax_px"] ** 2
    interp = np.stack([lg[:, c - h:c + h + 1, c - h:c + h + 1].mean((1, 2)),
                       lg[:, disk].max(1),
                       z[:, c - h:c + h + 1, c - h:c + h + 1].mean((1, 2))])
    return prof, best_dom, app.astype(np.float32), interp.astype(np.float32), shift_best


def _case_job(job):
    seed, dom, gi, split = job
    obs, f, a, z0 = make_case(seed, dom, GROUPS[gi])
    prof, bd, app, interp, sh = features(obs)
    return dict(seed=seed, dominio=dom, grupo=GROUPS[gi], gi=gi, conjunto=split, cara=f, amplitud_A=a, z0_A=z0,
                dy=sh[0], dx=sh[1]), prof, bd, app, interp


def _meas_job(key):
    prof, bd, app, interp, sh = features(G["meas"][key])
    return dict(cara=key[0], amplitud_A=key[1], dy=sh[0], dx=sh[1]), prof, bd, app, interp


def datos():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.parent.mkdir(parents=True, exist_ok=True)
    p4 = load_p4()
    G["p4"] = p4
    EXP = p4.EXP
    G["shape"] = EXP.df_Hz.shape[1:]
    G["rel"] = (EXP.z_A - EXP.z_A[0]).astype(np.float64)
    G["log_sigma_px"] = C["variables"]["log_sigma_A"] / EXP.dx_A
    G["rmax_px"] = C["variables"]["radio_max_A"] / EXP.dx_A
    print(f"M4: {EXP.df_Hz.shape}, dx {EXP.dx_A:.4f} Å, cortes rel {np.round(G['rel'], 2)}", flush=True)
    # 1. Poses reales (las de p4), comprobadas contra su tabla (en caché: el registro tarda minutos)
    import pickle
    cache = OUT / "poses_M4.pkl"
    if cache.exists():
        G["poses"] = pickle.load(open(cache, "rb"))
    else:
        jobs = [(f, a, slice(None)) for f in FACES for a in AMPS]
        with Pool(min(C["n_procesos"], len(jobs))) as p:
            res = p.map(_pose_job, jobs)
        G["poses"] = {(f, a): SimpleNamespace(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=tuple(reg.shift_px),
                                              z0_index=reg.z0_index, score=reg.score)
                      for (f, a, _), (_, _, reg) in zip(jobs, res)}
        pickle.dump(G["poses"], open(cache, "wb"))
    t4 = pd.read_csv(ROOT / CFG["aplicacion"]["tabla"])
    t4 = t4[t4.pose_con_cortes == "todos"].drop_duplicates(["cara", "amplitud_A"]).set_index(["cara", "amplitud_A"])
    G["sites"] = {}
    for (f, a), reg in G["poses"].items():
        sy, sx = site_exp(p4, f, a, reg)
        G["sites"][(f, a)] = (sy, sx)
        row = t4.loc[(f, a)]
        ok = (abs(float(row.angulo) - float(reg.angle_deg)) < 1e-6 and bool(row.espejo) == bool(reg.mirror)
              and int(row.sitio_fila) == sy and int(row.sitio_col) == sx)
        print(f"pose {f} {a}: giro {reg.angle_deg}, espejo {reg.mirror}, z0 {reg.z0_index}, desplazamiento {reg.shift_px},"
              f" sitio ({sy}, {sx}); coincide con p4: {ok}", flush=True)
        if not ok:
            raise SystemExit("la pose recalculada no coincide con la tabla de p4: se detiene")
    # 2. Comprobación de la ventana contra apply_pose (marco idéntico)
    f, a = FACES[0], AMPS[1]
    d = np.load(p4.OUT / "H" / f / p4.dfname(a))
    reg = G["poses"][(f, a)]
    ident = SimpleNamespace(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0)
    full = apply_pose(d["df"], d["z"], d["z"], ident, G["shape"])
    sy, sx = G["sites"][(f, a)]
    w = window(d["df"], reg, G["shape"], sy - R, sy + R + 1, sx - R, sx + R + 1)
    err = float(np.abs(w - full[:, sy - R:sy + R + 1, sx - R:sx + R + 1]).max())
    print(f"ventana frente a apply_pose: diferencia máxima {err:.2e} Hz", flush=True)
    if err > 1e-3:
        raise SystemExit("la ventana no reproduce apply_pose: se detiene")
    # 3. Banco de ventanas giradas, por dominio, grupo, cara y amplitud
    keys = [(dm, g, f, a) for dm in DOMS for g in dom_groups(dm) for f in FACES for a in AMPS]
    with Pool(C["n_procesos"]) as p:
        out = p.map(_rot_job, keys, chunksize=4)
    G["bank"] = {k: w for k, w, _ in out}
    G["zb"] = {k: z for k, _, z in out}        # la malla z depende de la amplitud (ppafm): cada pila con la suya, como p3
    if not all(abs((z[1] - z[0]) - 0.1) < 1e-6 for z in G["zb"].values()):
        raise SystemExit("paso en z distinto de 0,1 Å")
    print(f"banco: {len(G['bank'])} pilas giradas ({time.time() - t0:.0f} s)", flush=True)
    # 4. Plantillas: dominio de plantillas (variables F1) y el resto (solo para la línea base multidominio)
    zg = np.arange(K["z0_plantillas_A"][0], K["z0_plantillas_A"][1] + 1e-9, 0.1)
    G["tpl"] = {}
    for dm in [d for d in DOMS if not C["dominios"][d].get("solo_prueba")]:
        T, meta = [], []
        for gi, g in enumerate(GROUPS):
            for f in FACES:
                for a in AMPS:
                    c, zc = G["bank"][(dm, g, f, a)][:, PAD:-PAD, PAD:-PAD], G["zb"][(dm, g, f, a)]
                    for z0 in zg:
                        T.append(standardize_rows(at_heights(c, zc, z0, G["rel"]).reshape(len(G["rel"]), -1)))
                        meta.append(gi)
        # (cortes, plantillas, píxeles), contiguo por corte para que cada producto sea una GEMM sin copias
        G["tpl"][dm] = (np.ascontiguousarray(np.stack(T).astype(np.float32).transpose(1, 0, 2)), np.array(meta))
    print("plantillas (cortes, plantillas, píxeles):", {d: v[0].shape for d, v in G["tpl"].items()}, flush=True)
    # 5. Recortes medidos de M4 (uno por pose)
    G["meas"] = {}
    for (f, a), (sy, sx) in G["sites"].items():
        G["meas"][(f, a)] = EXP.df_Hz[:, sy - R - M:sy + R + M + 1, sx - R - M:sx + R + M + 1].astype(np.float32)
        assert G["meas"][(f, a)].shape == (len(G["rel"]), NN + 2 * M, NN + 2 * M)
    # 6. Casos sintéticos
    jobs = []
    for di, dm in enumerate(DOMS):
        splits = [("prueba", K["prueba"])] if C["dominios"][dm].get("solo_prueba") else \
            [("entrenamiento", K["entrenamiento"]), ("prueba", K["prueba"])]
        for si, (split, n) in enumerate(splits):
            sid = 0 if split == "entrenamiento" else 1
            for g in dom_groups(dm):
                gi = GROUPS.index(g)
                for i in range(n):
                    jobs.append((C["semilla"] * 10**6 + sid * 10**5 + di * 10**4 + gi * 100 + i, dm, gi, split))
    print(f"casos: {len(jobs)}", flush=True)
    with Pool(C["n_procesos"]) as p:
        rows = p.map(_case_job, jobs, chunksize=8)
        meas = p.map(_meas_job, list(G["meas"]))
    meta = pd.DataFrame([r[0] for r in rows])
    np.savez_compressed(OUT / "casos.npz", prof=np.stack([r[1] for r in rows]), bestdom=np.stack([r[2] for r in rows]),
                        app=np.stack([r[3] for r in rows]), interp=np.stack([r[4] for r in rows]),
                        dominios_plantillas=np.array(list(G["tpl"])))
    meta.to_csv(OUT / "casos_meta.csv", index=False)
    mm = pd.DataFrame([r[0] for r in meas])
    np.savez_compressed(OUT / "medida_M4.npz", prof=np.stack([r[1] for r in meas]), bestdom=np.stack([r[2] for r in meas]),
                        app=np.stack([r[3] for r in meas]), interp=np.stack([r[4] for r in meas]))
    mm.to_csv(OUT / "medida_M4_meta.csv", index=False)
    print(f"guardado en {OUT} ({time.time() - t0:.0f} s)\nFIN", flush=True)


# ------------------------------------------------------------------------------------------------------ evaluación
def level_map(level):
    """Matriz (10 grupos × clases del nivel) para sumar probabilidades; N4 = identidad."""
    spec = C["niveles"][level]
    if spec is None:
        return np.eye(len(GROUPS)), list(GROUPS)
    names = list(spec)
    Mx = np.zeros((len(GROUPS), len(names)))
    for j, n in enumerate(names):
        for g in spec[n]:
            Mx[GROUPS.index(g), j] = 1
    assert np.allclose(Mx.sum(1), 1), level
    return Mx, names


def softmax(L, T=1.0):
    Z = L / T
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def fit_T(L, y):
    from scipy.optimize import minimize_scalar
    nll = lambda t: -np.log(softmax(L, np.exp(t))[np.arange(len(y)), y] + 1e-300).mean()  # noqa: E731
    return float(np.exp(minimize_scalar(nll, bounds=(-10, 5), method="bounded").x))


def ece(Pm, y):
    conf, pred = Pm.max(1), Pm.argmax(1)
    b = np.minimum((conf * 10).astype(int), 9)
    return float(sum(abs((pred == y)[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any()))


def bal_acc(pred, y):
    cls = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in cls]))


class Feats:
    """Variables por caso. F1: perfil de ajuste por corte con las plantillas D0, centrado entre grupos (quita el
    desajuste común a todos los grupos). F2: apariencia alineada. F3: −LoG y Δf en el sitio (interpretables)."""

    def __init__(self, z, tpl_doms):
        self.prof = z["prof"].astype(np.float64)
        self.f1 = (self.prof - self.prof.mean(1, keepdims=True)).reshape(len(self.prof), -1)
        self.f2 = z["app"].reshape(len(self.prof), -1).astype(np.float64)
        self.f3 = np.concatenate([z["interp"].reshape(len(self.prof), -1),
                                  (self.prof.mean(2) - self.prof.mean((1, 2))[:, None])], axis=1)
        self.best = z["bestdom"].astype(np.float64)                         # (N, dominios de plantillas, grupos)
        self.tpl_doms = list(tpl_doms)

    def zncc(self, allowed):
        idx = [self.tpl_doms.index(d) for d in allowed]
        return np.nanmax(self.best[:, idx, :], axis=1)


def make_model(name, Cval=None):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    seed = C["semilla"]
    if name == "LR-F1":
        return ("f1", make_pipeline(StandardScaler(), LogisticRegression(C=Cval, max_iter=5000)))
    if name == "LR-F1F2":
        from sklearn.compose import ColumnTransformer
        n1 = 110
        ct = ColumnTransformer([("f1", StandardScaler(), slice(0, n1)),
                                ("f2", make_pipeline(StandardScaler(), PCA(C["variables"]["pca_componentes"], random_state=seed)),
                                 slice(n1, None))])
        return ("f1f2", make_pipeline(ct, StandardScaler(), LogisticRegression(C=Cval, max_iter=5000)))
    if name == "HGB-F1":
        h = C["modelos"]["hgb"]
        return ("f1", HistGradientBoostingClassifier(max_iter=h["max_iter"], learning_rate=h["learning_rate"],
                                                     max_leaf_nodes=h["max_leaf_nodes"], random_state=seed))
    raise ValueError(name)


def X_of(F, kind, idx):
    if kind == "f1":
        return F.f1[idx]
    if kind == "f1f2":
        return np.concatenate([F.f1[idx], F.f2[idx]], axis=1)
    if kind == "f3":
        return F.f3[idx]
    raise ValueError(kind)


CONFIGS = [("LR-F1", c) for c in C["modelos"]["C_logistica"]] + [("LR-F1F2", c) for c in C["modelos"]["C_logistica"]] + [("HGB-F1", None)]


def fit_predict(F, cfgm, tr, te, y):
    kind, mdl = make_model(*cfgm)
    mdl.fit(X_of(F, kind, tr), y[tr])
    P = mdl.predict_proba(X_of(F, kind, te))
    full = np.full((len(te), len(GROUPS)), 1e-12)
    full[:, mdl.classes_] = P
    return np.log(np.clip(full / full.sum(1, keepdims=True), 1e-12, 1)), mdl, kind


def select_and_calibrate(F, meta, y, train_doms, log=None):
    """Elige la configuración por log-loss fuera de dominio (validación interna dejando fuera cada dominio de
    entrenamiento distinto de D0) y ajusta la temperatura con esas mismas predicciones fuera de dominio."""
    inner = [d for d in train_doms if d != C["dominio_plantillas"]]
    tr_all = meta.index[(meta.dominio.isin(train_doms)) & (meta.conjunto == "entrenamiento")].to_numpy()
    res = {}
    for cfgm in CONFIGS:
        Ls, ys = [], []
        for h in inner:
            tr = tr_all[meta.loc[tr_all, "dominio"].to_numpy() != h]
            va = tr_all[meta.loc[tr_all, "dominio"].to_numpy() == h]
            L, _, _ = fit_predict(F, cfgm, tr, va, y)
            Ls.append(L); ys.append(y[va])
        L, yy = np.concatenate(Ls), np.concatenate(ys)
        res[cfgm] = (float(-L[np.arange(len(yy)), yy].mean()), L, yy)
    best = min(res, key=lambda k: res[k][0])
    T = fit_T(res[best][1], res[best][2])
    if log is not None:
        for k, (v, _, _) in sorted(res.items(), key=lambda kv: kv[1][0]):
            log.append({"dominios_entrenamiento": "+".join(train_doms), "modelo": k[0], "C": k[1], "logloss_fuera_de_dominio": v,
                        "elegido": k == best})
    return best, T, tr_all


def boot_bal(y, yl, hits, B, rng):
    """Réplicas bootstrap de la exactitud balanceada: matriz (B, métodos); `hits` = aciertos (métodos, casos).

    Dos etapas: se remuestrean grupos y, dentro de cada grupo, casos, contando cada grupo tantas veces como sale.
    En N1–N3 los grupos se remuestrean DENTRO de su clase, para que ninguna réplica pierda una clase (la versión
    anterior las perdía, p. ej. H en N1, y sesgaba el intervalo hacia arriba); una clase de un solo grupo solo aporta
    la variación entre casos. En N4 (una clase por grupo) se remuestrean los 10 grupos entre sí."""
    by = {g: np.flatnonzero(y == g) for g in np.unique(y)}
    strata = [np.unique(y[yl == c]) for c in np.unique(yl)]
    n4 = all(len(s) == 1 for s in strata)
    if n4:
        strata = [np.concatenate(strata)]
    hits = np.asarray(hits, float)
    out = np.empty((B, len(hits)))
    for b in range(B):
        acc = []
        for gs in strata:
            idx = np.concatenate([rng.choice(by[g], len(by[g])) for g in rng.choice(gs, len(gs))])
            acc.append(hits[:, idx].mean(1))
        out[b] = np.mean(acc, axis=0)
    return out


def level_metrics(Pg, y, level, rng, tag, extra=None):
    Mx, names = level_map(level)
    Pl = Pg @ Mx
    yl = Mx[y].argmax(1)
    pred = Pl.argmax(1)
    B = C["bootstrap"]["n"]
    out = {"nivel": level, "metodo": tag, "n": len(y), "exactitud": float((pred == yl).mean()), "exactitud_balanceada": bal_acc(pred, yl),
           "ece": ece(Pl, yl), "nll": float(-np.log(Pl[np.arange(len(yl)), yl] + 1e-300).mean()),
           "azar_balanceado": 1 / len(np.unique(yl))}
    lo, hi = np.percentile(boot_bal(y, yl, [pred == yl], B, rng)[:, 0], [2.5, 97.5])
    out["exactitud_balanceada_ic_inf"], out["exactitud_balanceada_ic_sup"] = float(lo), float(hi)
    if level == "N4":
        out["top3"] = float((np.argsort(-Pg, 1)[:, :3] == y[:, None]).any(1).mean())
    if extra:
        out.update(extra)
    return out, pred, yl


def pair_acc(Pg, y, a="OH", b="NH2"):
    ia, ib = GROUPS.index(a), GROUPS.index(b)
    m = np.isin(y, [ia, ib])
    if not m.any():
        return np.nan
    other = np.where(y[m] == ia, ib, ia)
    return float((Pg[m, y[m]] > Pg[m, other]).mean())


def evaluar():
    TAB.parent.mkdir(parents=True, exist_ok=True)
    z = np.load(OUT / "casos.npz")
    meta = pd.read_csv(OUT / "casos_meta.csv")
    F = Feats(z, z["dominios_plantillas"])
    y = meta.gi.to_numpy()
    rng = np.random.default_rng(C["semilla"])
    train_pool = [d for d in DOMS if not C["dominios"][d].get("solo_prueba")]
    rows, sel_log, diffs, pairs, conf_rows = [], [], [], [], []
    for T_dom in C["dominios_prueba"]:
        train_doms = [d for d in train_pool if d != T_dom]
        best, Tml, tr_all = select_and_calibrate(F, meta, y, train_doms, sel_log)
        te = meta.index[(meta.dominio == T_dom) & (meta.conjunto == "prueba")].to_numpy()
        L, mdl, kind = fit_predict(F, best, tr_all, te, y)
        P_ml = softmax(L, Tml)
        # líneas base: ZNCC con plantillas D0 (método actual) y con plantillas de todos los dominios de entrenamiento
        cal_b1 = tr_all[meta.loc[tr_all, "dominio"].to_numpy() != C["dominio_plantillas"]]
        T1 = fit_T(F.zncc([C["dominio_plantillas"]])[cal_b1], y[cal_b1])
        P_b1 = softmax(F.zncc([C["dominio_plantillas"]])[te], T1)
        S2c = np.stack([F.zncc([d for d in train_doms if d != own])[i] for i, own in zip(tr_all, meta.loc[tr_all, "dominio"])])
        T2 = fit_T(S2c, y[tr_all])
        P_b2 = softmax(F.zncc(train_doms)[te], T2)
        yt = y[te]
        for level in C["niveles"]:
            per = {}
            for tag, Pm in (("ML", P_ml), ("ZNCC_D0", P_b1), ("ZNCC_multidominio", P_b2)):
                r, pred, yl = level_metrics(Pm, yt, level, rng, tag, {"dominio_prueba": T_dom, "modelo": f"{best[0]} C={best[1]}" if tag == "ML" else "",
                                                                      "temperatura": Tml if tag == "ML" else (T1 if tag == "ZNCC_D0" else T2)})
                rows.append(r); per[tag] = (pred, yl)
            for base in ("ZNCC_D0", "ZNCC_multidominio"):
                f = lambda i: bal_acc(per["ML"][0][i], per["ML"][1][i]) - bal_acc(per[base][0][i], per[base][1][i])  # noqa: E731
                bb = boot_bal(yt, per["ML"][1], [per["ML"][0] == per["ML"][1], per[base][0] == per[base][1]], C["bootstrap"]["n"], rng)
                lo, hi = np.percentile(bb[:, 0] - bb[:, 1], [2.5, 97.5])            # pareada: mismos casos en los dos métodos
                diffs.append({"dominio_prueba": T_dom, "nivel": level, "frente_a": base, "diferencia": f(np.arange(len(yt))),
                              "ic_inf": float(lo), "ic_sup": float(hi)})
        for tag, Pm in (("ML", P_ml), ("ZNCC_D0", P_b1), ("ZNCC_multidominio", P_b2)):
            pairs.append({"dominio_prueba": T_dom, "metodo": tag, "OH_NH2": pair_acc(Pm, yt), "OH_SH": pair_acc(Pm, yt, "OH", "SH"),
                          "NH2_SH": pair_acc(Pm, yt, "NH2", "SH"), "H_OH": pair_acc(Pm, yt, "H", "OH"), "H_NH2": pair_acc(Pm, yt, "H", "NH2")})
        cm = pd.crosstab(pd.Series([GROUPS[i] for i in yt], name="verdad"), pd.Series([GROUPS[i] for i in P_ml.argmax(1)], name="predicho"))
        cm = cm.reindex(index=GROUPS, columns=GROUPS, fill_value=0)
        cm.insert(0, "dominio_prueba", T_dom); conf_rows.append(cm.reset_index())
        print(f"{T_dom}: elegido {best}, T = {Tml:.3g}", flush=True)
    # modelo final (para M4 y para D4): selección dejando fuera D1, D2 y D3 por turno; entrenado con todo D0–D3
    best, Tml, tr_all = select_and_calibrate(F, meta, y, train_pool, sel_log)
    kind, mdl = make_model(*best)
    mdl.fit(X_of(F, kind, tr_all), y[tr_all])
    import pickle
    with open(OUT / "modelo_final.pkl", "wb") as fh:
        pickle.dump({"config": best, "T": Tml, "kind": kind, "modelo": mdl}, fh)
    T1 = fit_T(F.zncc([C["dominio_plantillas"]])[tr_all[meta.loc[tr_all, 'dominio'].to_numpy() != C['dominio_plantillas']]],
               y[tr_all[meta.loc[tr_all, 'dominio'].to_numpy() != C['dominio_plantillas']]])
    for D in [d for d in DOMS if C["dominios"][d].get("solo_prueba")]:
        te = meta.index[(meta.dominio == D)].to_numpy()
        gsub = [GROUPS.index(g) for g in dom_groups(D)]
        P = mdl.predict_proba(X_of(F, kind, te))
        full = np.full((len(te), len(GROUPS)), 1e-12); full[:, mdl.classes_] = P
        P_ml = softmax(np.log(full), Tml)
        P_b1 = softmax(F.zncc([C["dominio_plantillas"]])[te], T1)
        yt = y[te]
        for tag, Pm in (("ML", P_ml), ("ZNCC_D0", P_b1)):
            Pr = Pm[:, gsub] / Pm[:, gsub].sum(1, keepdims=True)              # restringido a los grupos simulados en D
            yr = np.array([gsub.index(v) for v in yt])
            acc4 = float((Pr.argmax(1) == yr).mean())
            accH = float(((Pr.argmax(1) == 0) == (yr == 0)).mean()) if GROUPS[gsub[0]] == "H" else np.nan
            rows.append({"nivel": "N4_restringido", "metodo": tag, "dominio_prueba": D, "n": len(yt), "exactitud": acc4,
                         "exactitud_balanceada": bal_acc(Pr.argmax(1), yr), "ece": ece(Pr, yr), "azar_balanceado": 1 / len(gsub),
                         "exactitud_H_frente_al_resto": accH, "OH_NH2": pair_acc(Pm, yt)})
        print(f"{D}: hecho", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(str(TAB) + "_metricas.csv", index=False, float_format="%.4g")
    pd.DataFrame(diffs).to_csv(str(TAB) + "_diferencias.csv", index=False, float_format="%.4g")
    pd.DataFrame(pairs).to_csv(str(TAB) + "_parejas.csv", index=False, float_format="%.4g")
    pd.DataFrame(sel_log).to_csv(str(TAB) + "_seleccion.csv", index=False, float_format="%.4g")
    pd.concat(conf_rows).to_csv(str(TAB) + "_confusion.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[t.nivel != "N4_restringido"].pivot_table(index=["dominio_prueba", "nivel"], columns="metodo",
                                                     values=["exactitud_balanceada", "ece"]).round(3).to_string())
    print(pd.DataFrame(diffs).round(3).to_string(index=False))
    print(pd.DataFrame(pairs).round(3).to_string(index=False))
    print(t[t.nivel == "N4_restringido"].round(3).to_string(index=False))
    arbol(F, meta, y)
    print("FIN", flush=True)


def arbol(F, meta, y):
    """Umbrales explícitos: árbol de profundidad ≤ 3 sobre variables interpretables (−LoG y Δf en el sitio por corte,
    ajuste medio relativo por grupo), para N1 y N2, con la misma validación dejando fuera un dominio."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    names = ([f"-LoG_centro_z{k}" for k in range(11)] + [f"-LoG_max_z{k}" for k in range(11)] +
             [f"df_centro_z{k}" for k in range(11)] + [f"ajuste_rel_{g}" for g in GROUPS])
    train_pool = [d for d in DOMS if not C["dominios"][d].get("solo_prueba")]
    rows, txt = [], []
    for level in ("N1", "N2"):
        Mx, cls = level_map(level)
        yl = Mx[y].argmax(1)
        for T_dom in C["dominios_prueba"]:
            tr = meta.index[(meta.dominio.isin([d for d in train_pool if d != T_dom])) & (meta.conjunto == "entrenamiento")].to_numpy()
            te = meta.index[(meta.dominio == T_dom) & (meta.conjunto == "prueba")].to_numpy()
            t = DecisionTreeClassifier(max_depth=C["modelos"]["arbol_profundidad_max"], class_weight="balanced",
                                       random_state=C["semilla"]).fit(F.f3[tr], yl[tr])
            rows.append({"nivel": level, "dominio_prueba": T_dom, "exactitud_balanceada": bal_acc(t.predict(F.f3[te]), yl[te]),
                         "azar_balanceado": 1 / len(cls)})
        tr = meta.index[(meta.dominio.isin(train_pool)) & (meta.conjunto == "entrenamiento")].to_numpy()
        t = DecisionTreeClassifier(max_depth=C["modelos"]["arbol_profundidad_max"], class_weight="balanced",
                                   random_state=C["semilla"]).fit(F.f3[tr], yl[tr])
        txt.append(f"== {level} ({', '.join(cls)}) ==\n" + export_text(t, feature_names=names, class_names=cls, decimals=3))
    pd.DataFrame(rows).to_csv(str(TAB) + "_arbol.csv", index=False, float_format="%.4g")
    (Path(str(TAB) + "_arbol_reglas.txt")).write_text("\n".join(txt))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n".join(txt))


# --------------------------------------------------------------------------------- puerta con moléculas conocidas
def conocidas():
    """Puerta C: el mismo pipeline (variables F1 y la configuración elegida para M4) reentrenado con las variantes
    simuladas de TOAT y H2Pc (punta del método; ruido 0,25 Hz supuesto, no medido en estas pilas) y aplicado a sus
    pilas medidas con la pose de p12. Criterio: la verdad 1.ª en la mayoría de combinaciones cara × amplitud."""
    import importlib
    import pickle
    global GROUPS, R, NN, PAD
    saved = sys.argv
    sys.argv = [saved[0]]
    p15 = importlib.import_module("p15_sitio_conocidas")
    sys.argv = saved
    best_cfg = pickle.load(open(OUT / "modelo_final.pkl", "rb"))["config"]
    reg = pd.read_csv(ROOT / CFG["conocidas_registro"]["tabla"])
    top = reg.sort_values("zncc_local", ascending=False).groupby(["molecula", "cara", "amplitud_A"]).head(1)
    rows = []
    for mol, md in p15.S["moleculas"].items():
        names = list(md["variantes"])
        e = np.load(p15.SIMS / mol / "experimento_remuestreado.npz")
        exp, zexp = e["df"], e["z"]
        shape = exp.shape[1:]
        G["rel"] = (zexp - zexp[0]).astype(np.float64)
        poses, sites = {}, {}
        for r_ in top[top.molecula == mol].itertuples():
            pose = p15.Pose(SimpleNamespace(**r_._asdict()))
            ref = np.load(p15.OUT / mol / names[0] / r_.cara / f"df_A{r_.amplitud_A:.2f}.npz")
            cx, cy = p15.site_xy(mol, r_.cara)
            mk = np.zeros_like(ref["df"], dtype=np.float32)
            mk[:, int(round(cy)) - 2:int(round(cy)) + 3, int(round(cx)) - 2:int(round(cx)) + 3] = 1
            mk = ndi.gaussian_filter(apply_pose(mk, ref["z"], zexp, pose, shape, fill="constant")[0], 2)
            sy, sx = np.unravel_index(np.argmax(mk), mk.shape)
            poses[(r_.cara, r_.amplitud_A)], sites[(r_.cara, r_.amplitud_A)] = pose, (int(sy), int(sx))
        rr = min([min(int(round(p15.S["radio_A"] / p15.PX)), sy - M, sx - M, shape[0] - 1 - sy - M, shape[1] - 1 - sx - M)
                  for sy, sx in sites.values()])
        GROUPS, R = names, rr
        NN, PAD = 2 * R + 1, M + K["desplazamiento_px"] + 4
        G["log_sigma_px"] = C["variables"]["log_sigma_A"] / p15.PX
        G["rmax_px"] = C["variables"]["radio_max_A"] / p15.PX
        bank, zb = {}, {}
        for (f, a), pose in poses.items():
            sy, sx = sites[(f, a)]
            for n in names:
                d = np.load(p15.OUT / mol / n / f / f"df_A{a:.2f}.npz")
                bank[("D0", n, f, a)] = window(d["df"], pose, shape, sy - R - PAD, sy + R + PAD + 1, sx - R - PAD, sx + R + PAD + 1)
                zb[("D0", n, f, a)] = d["z"]
        G["bank"], G["zb"] = bank, zb
        zg = np.arange(K["z0_plantillas_A"][0], K["z0_plantillas_A"][1] + 1e-9, 0.1)
        T, meta = [], []
        for gi, n in enumerate(names):
            for (f, a) in poses:
                c, zc = bank[("D0", n, f, a)][:, PAD:-PAD, PAD:-PAD], zb[("D0", n, f, a)]
                for z0 in zg:
                    T.append(standardize_rows(at_heights(c, zc, z0, G["rel"]).reshape(len(G["rel"]), -1))); meta.append(gi)
        G["tpl"] = {"D0": (np.ascontiguousarray(np.stack(T).astype(np.float32).transpose(1, 0, 2)), np.array(meta))}
        global FACES, AMPS
        fa = list(poses)
        FACES, AMPS = sorted({f for f, _ in fa}), sorted({a for _, a in fa})
        jobs = [(C["semilla"] * 10**6 + 7 * 10**5 + gi * 100 + i, "D0", gi, "entrenamiento") for gi in range(len(names))
                for i in range(K["entrenamiento"])]
        G["meas"] = {k: exp[:, sy - R - M:sy + R + M + 1, sx - R - M:sx + R + M + 1].astype(np.float32) for k, (sy, sx) in sites.items()}
        with Pool(C["n_procesos"]) as p:
            cases = p.map(_case_job, jobs, chunksize=4)
            meas = p.map(_meas_job, list(G["meas"]))
        y = np.array([c[0]["gi"] for c in cases])
        X = np.stack([c[1] for c in cases]).astype(np.float64)
        Xm = np.stack([m[1] for m in meas]).astype(np.float64)
        f1 = lambda P: (P - P.mean(1, keepdims=True)).reshape(len(P), -1)  # noqa: E731
        name_m, Cval = best_cfg
        if name_m == "LR-F1F2":                       # la apariencia no es comparable entre moléculas: se usa LR-F1
            name_m = "LR-F1"
        kind, mdl = make_model(name_m, Cval)
        mdl.fit(f1(X), y)
        Pm = mdl.predict_proba(f1(Xm))
        bd = np.stack([m[2] for m in meas])[:, 0, :]
        for (mm, Pr, b) in zip(meas, Pm, bd):
            order = np.argsort(-Pr)
            rows.append({"molecula": mol, "cara": mm[0]["cara"], "amplitud_A": mm[0]["amplitud_A"], "modelo": f"{name_m} C={Cval}",
                         "radio_px": R, "verdad": names[0] if names[0].endswith("verdad") else [n for n in names if n.endswith("verdad")][0],
                         "primera_ML": names[order[0]], "p_verdad_ML": float(Pr[[i for i, n in enumerate(names) if n.endswith("verdad")][0]]),
                         "rango_verdad_ML": int(np.where(np.array(names)[order] == [n for n in names if n.endswith("verdad")][0])[0][0]) + 1,
                         "primera_ZNCC": names[int(np.argmax(b))],
                         **{f"p_{n}": float(v) for n, v in zip(names, Pr)}})
        print(mol, "radio", R, "casos", len(cases), flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(str(TAB) + "_conocidas.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    for mol, g in t.groupby("molecula"):
        k = int((g.rango_verdad_ML == 1).sum())
        print(f"{mol}: verdad 1.ª en {k}/{len(g)} combinaciones -> {'PASA' if k > len(g) / 2 else 'NO PASA'}")
    print("FIN", flush=True)


# ----------------------------------------------------------------------------------------------- aplicación a M4
def m4():
    import pickle
    from sklearn.covariance import LedoitWolf
    z = np.load(OUT / "casos.npz")
    meta = pd.read_csv(OUT / "casos_meta.csv")
    F = Feats(z, z["dominios_plantillas"])
    zm = np.load(OUT / "medida_M4.npz")
    mm = pd.read_csv(OUT / "medida_M4_meta.csv")
    Fm = Feats(zm, z["dominios_plantillas"])
    mod = pickle.load(open(OUT / "modelo_final.pkl", "rb"))
    kind, mdl, T = mod["kind"], mod["modelo"], mod["T"]
    train_pool = [d for d in DOMS if not C["dominios"][d].get("solo_prueba")]
    tr = meta.index[(meta.dominio.isin(train_pool)) & (meta.conjunto == "entrenamiento")].to_numpy()
    te = meta.index[(meta.dominio.isin(C["dominios_prueba"])) & (meta.conjunto == "prueba")].to_numpy()
    d4 = meta.index[meta.dominio == "D4"].to_numpy()

    def emb(FF, idx):
        X = X_of(FF, kind, idx)
        return mdl[:-1].transform(X) if hasattr(mdl, "steps") else X

    Etr = emb(F, tr)
    lw = LedoitWolf().fit(Etr)
    d_te, d_d4 = lw.mahalanobis(emb(F, te)) ** 0.5, lw.mahalanobis(emb(F, d4)) ** 0.5
    thr = float(np.percentile(d_te, C["criterios"]["ood_percentil"]))
    d_m = lw.mahalanobis(emb(Fm, np.arange(len(mm)))) ** 0.5
    n_in = int((d_m <= thr).sum())
    P = mdl.predict_proba(X_of(Fm, kind, np.arange(len(mm))))
    full = np.full((len(mm), len(GROUPS)), 1e-12); full[:, mdl.classes_] = P
    Pg = softmax(np.log(full), T)
    met = pd.read_csv(str(TAB) + "_metricas.csv")
    con = pd.read_csv(str(TAB) + "_conocidas.csv") if Path(str(TAB) + "_conocidas.csv").exists() else None
    c3 = None if con is None else all((g.rango_verdad_ML == 1).sum() > len(g) / 2 for _, g in con.groupby("molecula"))
    c4 = n_in >= C["criterios"]["ood_mayoria"]
    out, crit = [], []
    for level in C["niveles"]:
        Mx, names = level_map(level)
        ok1, ok2 = True, True
        for D in C["criterios"]["dominios_criterio"]:
            sub = met[(met.dominio_prueba == D) & (met.nivel == level)].set_index("metodo")
            ok1 &= bool(sub.loc["ML", "exactitud_balanceada"] > max(sub.loc["ZNCC_D0", "exactitud_balanceada"],
                                                                     sub.loc["ZNCC_multidominio", "exactitud_balanceada"]))
            ok2 &= bool(sub.loc["ML", "ece"] <= C["criterios"]["ece_max"])
        crit.append({"nivel": level, "C1_supera_ZNCC": ok1, "C2_ece": ok2, "C3_conocidas": c3, "C4_dentro_distribucion": c4,
                     "reportable": bool(ok1 and ok2 and c3 and c4)})
        Pl = Pg @ Mx
        for j, n in enumerate(names):
            out.append({"nivel": level, "clase": n, "p_media": float(Pl[:, j].mean()), "p_min": float(Pl[:, j].min()),
                        "p_max": float(Pl[:, j].max()), "reportable": crit[-1]["reportable"]})
    pd.DataFrame(crit).to_csv(str(TAB) + "_criterios_M4.csv", index=False)
    pd.DataFrame(out).to_csv(str(TAB) + "_M4.csv", index=False, float_format="%.4g")
    pd.DataFrame({"cara": mm.cara, "amplitud_A": mm.amplitud_A, "mahalanobis": d_m, "umbral_p99": thr,
                  **{f"p_{g}": Pg[:, i] for i, g in enumerate(GROUPS)}}).to_csv(str(TAB) + "_M4_recortes.csv", index=False, float_format="%.4g")
    print(f"modelo {mod['config']}, T {T:.3g}; umbral Mahalanobis p99 = {thr:.2f}; casos de prueba D1–D3 dentro: "
          f"{(d_te <= thr).mean():.2f}; D4 (otra física) dentro: {(d_d4 <= thr).mean():.2f}; M4: {np.round(d_m, 2)} -> {n_in}/6 dentro")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(crit).to_string(index=False))
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print("FIN", flush=True)


# ------------------------------------------------------------------------------- descriptores cuánticos (pieza B)
def read_xyz(path):
    L = Path(path).read_text().split("\n")
    n = int(L[0])
    a = [l.split() for l in L[2:2 + n]]
    return [x[0] for x in a], np.array([[float(v) for v in x[1:4]] for x in a])


def substituent(face):
    """Índices del sustituyente, del primer átomo y del carbono ancla, por grupo (geometrías v3, mismo orden atómico
    que xtbopt.xyz y que la DFT, comprobado). R = H: el H del sitio (el más cercano a la posición del C de CH3)."""
    base = ROOT / C["dominios"]["D0"]["dir"]
    sH, xH = read_xyz(base / "H" / f"geometria_{face}.xyz")
    hvH = np.array([a != "H" for a in sH])
    sC, xC = read_xyz(base / "CH3" / f"geometria_{face}.xyz")
    hv = np.array([a != "H" for a in sC])
    site = xC[hv][np.argmax(np.linalg.norm(xC[hv][:, None] - xH[hvH][None], axis=2).min(1))]
    out = {}
    for g in GROUPS:
        s, x = read_xyz(base / g / f"geometria_{face}.xyz")
        heavy = np.array([a != "H" for a in s])
        if g == "H":
            hid = np.flatnonzero(~heavy)
            sub = [int(hid[np.argmin(np.linalg.norm(x[hid] - site, axis=1))])]
            subh = []
        else:
            d = np.linalg.norm(x[:, None] - xH[hvH][None], axis=2).min(1)
            subh = [int(i) for i in np.flatnonzero(heavy) if d[i] > 0.6]
            subH = [int(i) for i in np.flatnonzero(~heavy) if np.linalg.norm(x[subh] - x[i], axis=1).min() < C["descriptores"]["distancia_XH_max_A"]]
            sub = subh + subH
        cand = subh if subh else sub
        skel = [i for i in np.flatnonzero(heavy) if i not in sub]
        dmin = np.linalg.norm(x[cand][:, None] - x[skel][None], axis=2)
        fi, ai = np.unravel_index(np.argmin(dmin), dmin.shape)
        out[g] = dict(s=s, x=x, sub=sub, subh=subh, first=int(cand[fi]), anchor=int(skel[ai]), skel=skel)
    return out


def descriptor_table():
    rows = []
    for face in FACES:
        info = substituent(face)
        for g, d in info.items():
            x, a, f = d["x"], d["anchor"], d["first"]
            near = [i for i in d["skel"] if np.linalg.norm(x[i] - x[a]) < 3.0]
            c0 = x[near].mean(0)
            nrm = np.linalg.svd(x[near] - c0)[2][-1]
            nrm = nrm if nrm[2] >= 0 else -nrm                      # la punta llega desde +z
            h = (x[d["sub"]] - c0) @ nrm
            inplane = (x[d["sub"]] - x[a]) - np.outer((x[d["sub"]] - x[a]) @ nrm, nrm)
            q = np.array([float(v) for v in (ROOT / C["dominios"]["D0"]["dir"] / g / "xtb" / "charges").read_text().split()])
            wbo = {}
            for line in (ROOT / C["dominios"]["D0"]["dir"] / g / "xtb" / "wbo").read_text().split("\n"):
                if line.strip():
                    i, j, b = line.split()
                    wbo[(int(i) - 1, int(j) - 1)] = wbo[(int(j) - 1, int(i) - 1)] = float(b)
            rows.append({"grupo": g, "cara": face, "h_max_A": float(h.max()), "n_pesados": len(d["subh"]), "n_atomos": len(d["sub"]),
                         "alcance_A": float(np.linalg.norm(inplane, axis=1).max()), "q_R_xtb_e": float(q[d["sub"]].sum()),
                         "wbo_CR_xtb": wbo.get((a, f), np.nan), "d_CR_A": float(np.linalg.norm(x[f] - x[a])),
                         "elemento_unido": d["s"][f], "indice_ancla": a, "indice_primero": f})
    return pd.DataFrame(rows)


def _mw_cps(wdir, mol_file):
    """QTAIM con Multiwfn (búsqueda de CP desde núcleos, puntos medios y triángulos; propiedades de todos los CP)."""
    import subprocess
    env = dict(os.environ, OMP_NUM_THREADS="2", MULTIWFN_TIMEOUT="900")
    r = subprocess.run(["bash", str(ROOT / "scripts/multiwfn_run.sh"), str(wdir / mol_file)], input="2\n2\n3\n4\n7\n0\n-10\nq\n",
                       capture_output=True, text=True, env=env)
    (wdir / "mw.log").write_text(r.stdout[-200000:])
    import re
    cps = []
    for b in re.split(r"-{5,}\s+CP\s+\d+,\s+Type ", (wdir / "CPprop.txt").read_text(errors="ignore"))[1:]:
        g = lambda k: float(re.search(re.escape(k) + r":\s*(\S+)", b).group(1))  # noqa: E731
        pos = np.array(re.search(r"Position \(Angstrom\):\s+(\S+)\s+(\S+)\s+(\S+)", b).groups(), float)
        cps.append((b[:6].strip(), pos, g("Density of all electrons"), g("Laplacian of electron density")))
    return cps


def _xtb_qtaim_job(args):
    import shutil
    import subprocess
    tag, xyz = args
    wdir = OUT / "qtaim" / tag
    wdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(xyz, wdir / "geom.xyz")
    if not (wdir / "molden.input").exists():
        subprocess.run([str(Path(sys.executable).parent / "xtb"), "geom.xyz", "--gfn", "2", "--molden"], cwd=wdir,
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    return tag, _mw_cps(wdir, "molden.input")


def qtaim():
    """QTAIM sobre la función de onda GFN2-xTB (molden) para los 10 grupos, y verificación contra ωB97X-D4 en los 4
    grupos con DFT: mismos BCP (misma geometría DFT), Spearman de ρ y de ∇²ρ. Criterio: ≥ qtaim_xtb_spearman_min."""
    from scipy.stats import spearmanr
    base = ROOT / C["dominios"]["D0"]["dir"]
    dft_groups = ["H", "NH2", "OH", "SH"]
    jobs = [(f"v3_{g}", base / g / "geometria_arriba.xyz") for g in GROUPS] + \
           [(f"dft_{g}", ROOT / "sims/paquete3/orca" / g / "opt.xyz") for g in dft_groups]
    with Pool(min(C["n_procesos"], 4)) as p:
        res = dict(p.map(_xtb_qtaim_job, jobs))
    # verificación: BCP (3,−1) de xTB y de DFT en la misma geometría, emparejados por posición (< 0,15 Å)
    ver = []
    for g in dft_groups:
        dft = [c for c in _read_cps(ROOT / "sims/paquete3/qtaim_paths" / g / "CPprop.txt") if c[0] == "(3,-1)"]
        xt = [c for c in res[f"dft_{g}"] if c[0] == "(3,-1)"]
        for c in dft:
            d = [np.linalg.norm(c[1] - e[1]) for e in xt]
            if d and min(d) < 0.15:
                e = xt[int(np.argmin(d))]
                ver.append({"grupo": g, "rho_dft": c[2], "lap_dft": c[3], "rho_xtb": e[2], "lap_xtb": e[3], "dist_A": min(d)})
    v = pd.DataFrame(ver)
    v.to_csv(str(TAB) + "_qtaim_xtb_frente_dft.csv", index=False, float_format="%.5g")
    s_rho, s_lap = spearmanr(v.rho_dft, v.rho_xtb)[0], spearmanr(v.lap_dft, v.lap_xtb)[0]
    nd = sum(1 for g in dft_groups for c in _read_cps(ROOT / "sims/paquete3/qtaim_paths" / g / "CPprop.txt") if c[0] == "(3,-1)")
    print(f"BCP emparejados {len(v)} de {nd}; Spearman ρ {s_rho:.3f}, ∇²ρ {s_lap:.3f} (criterio ≥ {C['criterios']['qtaim_xtb_spearman_min']})")
    # descriptores QTAIM del enlace C–R en los 10 grupos (geometría v3)
    info = substituent("arriba")
    rows = []
    for g in GROUPS:
        d = info[g]
        mid = 0.5 * (d["x"][d["anchor"]] + d["x"][d["first"]])
        b = [c for c in res[f"v3_{g}"] if c[0] == "(3,-1)"]
        dist = [np.linalg.norm(c[1] - mid) for c in b]
        c = b[int(np.argmin(dist))]
        rows.append({"grupo": g, "rho_bcp_CR_xtb": c[2], "lap_bcp_CR_xtb": c[3], "dist_bcp_punto_medio_A": float(min(dist))})
    q = pd.DataFrame(rows)
    q["rho_valida"] = bool(s_rho >= C["criterios"]["qtaim_xtb_spearman_min"])
    q["lap_valida"] = bool(s_lap >= C["criterios"]["qtaim_xtb_spearman_min"])
    q.to_csv(str(TAB) + "_qtaim_xtb.csv", index=False, float_format="%.5g")
    print(q.round(4).to_string(index=False))
    print("FIN", flush=True)


def _read_cps(path):
    import re
    out = []
    for b in re.split(r"-{5,}\s+CP\s+\d+,\s+Type ", Path(path).read_text(errors="ignore"))[1:]:
        g = lambda k: float(re.search(re.escape(k) + r":\s*(\S+)", b).group(1))  # noqa: E731
        pos = np.array(re.search(r"Position \(Angstrom\):\s+(\S+)\s+(\S+)\s+(\S+)", b).groups(), float)
        out.append((b[:6].strip(), pos, g("Density of all electrons"), g("Laplacian of electron density")))
    return out


def descriptores():
    """Cabeza B: ¿qué propiedad física del sustituyente se puede estimar desde la imagen para un grupo NUNCA visto?
    Ridge sobre la apariencia (PCA de F2, ajustada sin el grupo ni el dominio de prueba), dejando fuera un grupo y un
    dominio. Medible si Spearman(predicho, verdadero) sobre los 10 grupos ≥ 0,7 con p < 0,05 (permutación) en D1 y D3."""
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    desc = descriptor_table()
    qf = Path(str(TAB) + "_qtaim_xtb.csv")
    names = ["h_max_A", "n_pesados", "alcance_A", "q_R_xtb_e", "wbo_CR_xtb"]
    if qf.exists():
        q = pd.read_csv(qf)
        desc = desc.merge(q[["grupo", "rho_bcp_CR_xtb", "lap_bcp_CR_xtb"]], on="grupo", how="left")
        if bool(q.rho_valida.iloc[0]):
            names.append("rho_bcp_CR_xtb")
        if bool(q.lap_valida.iloc[0]):
            names.append("lap_bcp_CR_xtb")
    desc.to_csv(str(TAB) + "_descriptores.csv", index=False, float_format="%.5g")
    z = np.load(OUT / "casos.npz")
    meta = pd.read_csv(OUT / "casos_meta.csv")
    X = z["app"].reshape(len(meta), -1).astype(np.float64)
    dmap = desc.set_index(["grupo", "cara"])
    train_pool = [d for d in DOMS if not C["dominios"][d].get("solo_prueba")]
    rng = np.random.default_rng(C["semilla"])
    rows, preds = [], []
    for T_dom in C["dominios_prueba"]:
        for nm in names:
            yv = np.array([dmap.loc[(g, f), nm] for g, f in zip(meta.grupo, meta.cara)], float)
            pm, tm = [], []
            for g in GROUPS:
                tr = meta.index[(meta.dominio.isin([d for d in train_pool if d != T_dom])) & (meta.conjunto == "entrenamiento")
                                & (meta.grupo != g)].to_numpy()
                te = meta.index[(meta.dominio == T_dom) & (meta.conjunto == "prueba") & (meta.grupo == g)].to_numpy()
                mdl = make_pipeline(StandardScaler(), PCA(C["variables"]["pca_componentes"], random_state=C["semilla"]),
                                    RidgeCV(alphas=np.logspace(-2, 4, 13)))
                mdl.fit(X[tr], yv[tr])
                pm.append(float(mdl.predict(X[te]).mean())); tm.append(float(yv[te].mean()))
                preds.append({"dominio_prueba": T_dom, "descriptor": nm, "grupo": g, "predicho": pm[-1], "verdadero": tm[-1]})
            rho = spearmanr(pm, tm)[0]
            perm = np.array([spearmanr(pm, rng.permutation(tm))[0] for _ in range(20000)])
            rows.append({"dominio_prueba": T_dom, "descriptor": nm, "spearman": rho, "p_perm": float((perm >= rho).mean()),
                         "medible": bool(rho >= C["criterios"]["P2_medible_spearman"] and (perm >= rho).mean() < C["criterios"]["P2_p_max"])})
    # comprobación del pipeline: los 10 grupos vistos, punta o confórmero no visto; Pearson caso a caso de la altura
    chk = []
    for T_dom in C["dominios_prueba"]:
        yv = np.array([dmap.loc[(g, f), "h_max_A"] for g, f in zip(meta.grupo, meta.cara)], float)
        tr = meta.index[(meta.dominio.isin([d for d in train_pool if d != T_dom])) & (meta.conjunto == "entrenamiento")].to_numpy()
        te = meta.index[(meta.dominio == T_dom) & (meta.conjunto == "prueba")].to_numpy()
        mdl = make_pipeline(StandardScaler(), PCA(C["variables"]["pca_componentes"], random_state=C["semilla"]),
                            RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(X[tr], yv[tr])
        chk.append({"dominio_prueba": T_dom, "descriptor": "h_max_A", "n": len(te),
                    "pearson_por_caso_grupos_vistos": float(np.corrcoef(mdl.predict(X[te]), yv[te])[0, 1])})
    pd.DataFrame(chk).to_csv(str(TAB) + "_descriptores_comprobacion.csv", index=False, float_format="%.4g")
    print(pd.DataFrame(chk).round(3).to_string(index=False))
    t = pd.DataFrame(rows)
    pr = pd.DataFrame(preds)
    # P2: lo electrónico, descontada la geometría (Spearman parcial sobre rangos, covariables h_max y n_pesados)
    part = []
    for T_dom in C["dominios_prueba"]:
        sub = pr[pr.dominio_prueba == T_dom]
        geo = np.column_stack([sub[sub.descriptor == k].set_index("grupo").loc[GROUPS, "verdadero"].rank().to_numpy()
                               for k in ("h_max_A", "n_pesados")] + [np.ones(len(GROUPS))])
        for nm in [n for n in names if n in ("q_R_xtb_e", "wbo_CR_xtb", "rho_bcp_CR_xtb", "lap_bcp_CR_xtb")]:
            s2 = sub[sub.descriptor == nm].set_index("grupo").loc[GROUPS]
            ra, rb = s2.predicho.rank().to_numpy(), s2.verdadero.rank().to_numpy()
            res = lambda v: v - geo @ np.linalg.lstsq(geo, v, rcond=None)[0]  # noqa: E731
            ea, eb = res(ra), res(rb)
            r = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 0 and eb.std() > 0 else np.nan
            perm = np.array([np.corrcoef(ea, rng.permutation(eb))[0, 1] for _ in range(20000)])
            part.append({"dominio_prueba": T_dom, "descriptor": nm, "spearman_parcial_dada_geometria": r, "p_perm": float((perm >= r).mean())})
    t.to_csv(str(TAB) + "_descriptores_medibles.csv", index=False, float_format="%.4g")
    pr.to_csv(str(TAB) + "_descriptores_predicciones.csv", index=False, float_format="%.5g")
    pd.DataFrame(part).to_csv(str(TAB) + "_descriptores_parcial.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(desc.round(3).to_string(index=False))
    print(t.round(3).to_string(index=False))
    print(pd.DataFrame(part).round(3).to_string(index=False))
    print("FIN", flush=True)


def dentro():
    """Análisis añadido tras ver los resultados (NO registrado de antemano): exactitud con dominios VISTOS. Modelo final
    (entrenado con D0–D3) y ZNCC con plantillas de D0–D3, sobre los casos de prueba de cada dominio; frente a lo mismo
    con el dominio fuera (tabla de evaluar). Responde a: ¿el aprendizaje ayuda cuando la punta es conocida?"""
    import pickle
    z = np.load(OUT / "casos.npz")
    meta = pd.read_csv(OUT / "casos_meta.csv")
    F = Feats(z, z["dominios_plantillas"])
    y = meta.gi.to_numpy()
    mod = pickle.load(open(OUT / "modelo_final.pkl", "rb"))
    mdl, kind = mod["modelo"], mod["kind"]
    pool = [d for d in DOMS if not C["dominios"][d].get("solo_prueba")]
    rng = np.random.default_rng(C["semilla"])
    met = pd.read_csv(str(TAB) + "_metricas.csv")
    rows = []
    for D in pool:
        te = meta.index[(meta.dominio == D) & (meta.conjunto == "prueba")].to_numpy()
        P = mdl.predict_proba(X_of(F, kind, te))
        full = np.full((len(te), len(GROUPS)), 1e-12); full[:, mdl.classes_] = P
        for tag, Pm in (("ML", full), ("ZNCC_multidominio", softmax(F.zncc(pool)[te], 0.01))):
            for level in C["niveles"]:
                r, _, _ = level_metrics(Pm, y[te], level, rng, tag, {"dominio": D, "condicion": "visto"})
                rows.append({k: r[k] for k in ("dominio", "condicion", "metodo", "nivel", "exactitud_balanceada",
                                               "exactitud_balanceada_ic_inf", "exactitud_balanceada_ic_sup")})
        if D in C["dominios_prueba"]:
            for tag in ("ML", "ZNCC_D0", "ZNCC_multidominio"):
                for level in C["niveles"]:
                    r = met[(met.dominio_prueba == D) & (met.metodo == tag) & (met.nivel == level)].iloc[0]
                    rows.append({"dominio": D, "condicion": "no visto", "metodo": tag, "nivel": level,
                                 "exactitud_balanceada": r.exactitud_balanceada, "exactitud_balanceada_ic_inf": r.exactitud_balanceada_ic_inf,
                                 "exactitud_balanceada_ic_sup": r.exactitud_balanceada_ic_sup})
    t = pd.DataFrame(rows)
    t.to_csv(str(TAB) + "_visto_frente_no_visto.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(t[t.nivel == "N4"].round(3).to_string(index=False))
    print("FIN", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "datos"
    {"datos": datos, "evaluar": evaluar, "conocidas": conocidas, "m4": m4, "qtaim": qtaim,
     "descriptores": descriptores, "dentro": dentro}[stage]()
