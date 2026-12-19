"""Synthetic recovery test at the site (tests V0 and V1).

Usage: python -u scripts/p3_recuperacion_sintetica.py
Synthetic case = site crop of the simulation of a true group R, with random face, amplitude, height, shift and drift,
plus correlated noise. The method analyses it blind: for each candidate group it maximises the mean per-slice ZNCC
over face, amplitude, height and common shift, and turns the scores into probabilities with a temperature fitted on
the calibration set (different seed). The thresholds in `configs/validacion.yaml` are read and compared, never changed.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
VAL = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))
V, P, R = cfg["variantes"], cfg["ppafm"], cfg["recuperacion"]
GROUPS = VAL["biblioteca_R"]
FACES, AMPS = cfg["registro"]["caras"], P["amplitudes_A"]
OUT = ROOT / V["salida"]
PX = P["paso_xy_A"]
RAD = int(round(V["recorte_radio_A"] / PX))
PAD = R["busqueda_desplazamiento_px"] + R["desplazamiento_px"] + 4          # margen para desplazar sin salirse
REL = np.array(R["z_rel_A"])
Z0_GRID = np.arange(R["z0_busqueda_A"][0], R["z0_busqueda_A"][1] + 1e-9, 0.1)
METHOD = (P["klat_N_m"], P["charge"])


def site_px(face):
    """Centro del recorte: entre el carbono del anillo y el primer átomo del sustituyente (variante CH3)."""
    s_ref, ref = sim.read_xyz(OUT / "H" / f"geometria_{face}.xyz")
    s_var, var = sim.read_xyz(OUT / "CH3" / f"geometria_{face}.xyz")
    hr, hv = np.array([a != "H" for a in s_ref]), np.array([a != "H" for a in s_var])
    d = np.linalg.norm(var[hv][:, None] - ref[hr][None], axis=2)
    new = var[hv][np.argmax(d.min(1))]
    anchor = ref[hr][np.argmin(np.linalg.norm(ref[hr] - new, axis=1))]
    lo = np.load(OUT / "H" / face / f"df_A{AMPS[0]:.2f}.npz")["lo"]
    xy = anchor[:2] + 0.8 * (new[:2] - anchor[:2]) - lo
    return int(round(xy[0] / PX)), int(round(xy[1] / PX))


def load(group, face, amp, combo):
    base = OUT if len(combo) < 3 else ROOT / combo[2]          # tercer elemento: otra carpeta de simulaciones
    name = f"df_A{amp:.2f}.npz" if tuple(combo[:2]) == METHOD else f"df_k{combo[0]}_q{combo[1]}_A{amp:.2f}.npz"
    d = np.load(base / group / face / name)
    cx, cy = SITE[face]
    r = RAD + PAD
    return d["df"][:, cy - r:cy + r + 1, cx - r:cx + r + 1].astype(np.float32), d["z"]


def at_heights(stack, z, z0):
    q = (z0 + REL - z[0]) / (z[1] - z[0])
    lo = np.clip(np.floor(q).astype(int), 0, len(z) - 2); w = (q - lo)[:, None, None]
    return (1 - w) * stack[lo] + w * stack[lo + 1]


def standardize(a):
    a = a.reshape(a.shape[0], -1)
    a = a - a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def build_templates():
    """Plantillas del método: (grupo, cara, amplitud, z0) → 11 cortes estandarizados del recorte central."""
    T, meta = [], []
    for gi, g in enumerate(GROUPS):
        for f in FACES:
            for a in AMPS:
                st, z = load(g, f, a, METHOD)
                c = st[:, PAD:-PAD, PAD:-PAD]
                for z0 in Z0_GRID:
                    T.append(standardize(at_heights(c, z, z0))); meta.append(gi)
    return np.stack(T).astype(np.float32), np.array(meta)


def make_case(seed, g, combo):
    rng = np.random.default_rng(seed)
    f, a = FACES[rng.integers(len(FACES))], AMPS[rng.integers(len(AMPS))]
    st, z = load(g, f, a, combo)
    obs = at_heights(st, z, rng.uniform(*R["z0_verdad_A"]))
    common = rng.integers(-R["desplazamiento_px"], R["desplazamiento_px"] + 1, 2)
    drift = np.cumsum(rng.normal(0, R["deriva_px_por_corte"], (len(REL), 2)), axis=0)
    drift -= drift[0]
    shift = np.round(common + drift).astype(int)
    lim = PAD - R["busqueda_desplazamiento_px"]
    shift = np.clip(shift, -lim, lim)
    m = R["busqueda_desplazamiento_px"]                                    # se deja margen para la búsqueda del método
    n = 2 * (RAD + m) + 1
    out = np.empty((len(REL), n, n), np.float32)
    for k in range(len(REL)):
        y0, x0 = PAD - m + shift[k, 0], PAD - m + shift[k, 1]
        out[k] = obs[k, y0:y0 + n, x0:x0 + n]
    noise = ndi.gaussian_filter1d(rng.normal(0, 1, out.shape), R["ruido_correlacion_px"], axis=2)
    out += (noise * R["ruido_Hz"] / noise.std()).astype(np.float32)
    return out, f, a


def analyse(args):
    seed, gi, cond = args
    obs, f, a = make_case(seed, GROUPS[gi], R["condiciones"][cond])
    m, n = R["busqueda_desplazamiento_px"], 2 * RAD + 1
    best = np.full(len(GROUPS), -np.inf)
    for dy in range(0, 2 * m + 1):
        for dx in range(0, 2 * m + 1):
            o = standardize(obs[:, dy:dy + n, dx:dx + n])
            sc = np.einsum("ksp,sp->k", TEMPL, o) / len(REL)               # ZNCC media por corte de cada plantilla
            np.maximum.at(best, TMETA, sc)
    return {"condicion": cond, "semilla": seed, "verdad": GROUPS[gi], "cara": f, "amplitud_A": a,
            **{f"s_{g}": float(v) for g, v in zip(GROUPS, best)}}


def probs(S, T):
    z = (S - S.max(1, keepdims=True)) / T
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(S, y):
    nll = lambda t: -np.log(probs(S, np.exp(t))[np.arange(len(y)), y] + 1e-300).mean()  # noqa: E731
    return float(np.exp(minimize_scalar(nll, bounds=(-9, 2), method="bounded").x))


def group_of(mapping):
    return {g: k for k, gs in mapping.items() for g in gs}


def metrics(S, y, T, rng):
    Pm = probs(S, T); pred = Pm.argmax(1); n = len(y)
    top3 = (np.argsort(-Pm, 1)[:, :3] == y[:, None]).any(1)
    coarse, elem = group_of(VAL["grupos_gruesos"]), group_of(VAL["elemento_unido"])
    cg = np.array([coarse[GROUPS[i]] for i in y]); cp = np.array([coarse[GROUPS[i]] for i in pred])
    eg = np.array([elem[GROUPS[i]] for i in y]); ep = np.array([elem[GROUPS[i]] for i in pred])
    isH = np.array([GROUPS[i] == "H" for i in y]); pH = np.array([GROUPS[i] == "H" for i in pred])
    hits = {"top1": pred == y, "top3": top3, "grupos_gruesos": cg == cp, "atomo_unido": eg == ep, "H_vs_resto": isH == pH}
    base = lambda lab: float(pd.Series(lab).value_counts(normalize=True).max())  # noqa: E731  (predecir siempre la clase mayoritaria)
    baselines = {"top1": 1 / len(GROUPS), "top3": 3 / len(GROUPS), "grupos_gruesos": base(cg), "atomo_unido": base(eg), "H_vs_resto": base(isH)}
    onehot = np.eye(len(GROUPS))[y]
    conf = Pm.max(1); bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((pred == y)[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    out = {"n": n, "temperatura": T, "temperatura_en_la_cota": bool(T < 1.3e-4),
           "brier": float(((Pm - onehot) ** 2).sum(1).mean()), "ece": float(ece),
           "sensibilidad_H": float(pH[isH].mean()), "especificidad_H": float((~pH[~isH]).mean())}
    # Intervalos por bootstrap POR GRUPO: los casos de un mismo grupo comparten una sola geometría simulada y no son
    # independientes (revisión del 2026-12-16: casi todas las celdas grupo × cara × amplitud son todo o nada).
    B = VAL["intervalos_confianza"]["n"]
    per_group = {k: np.array([h[y == g].mean() for g in range(len(GROUPS))]) for k, h in hits.items()}
    gi = rng.integers(0, len(GROUPS), (B, len(GROUPS)))
    for k, h in hits.items():
        b = per_group[k][gi].mean(1)
        out[k] = float(h.mean()); out[k + "_ic_inf"], out[k + "_ic_sup"] = (float(v) for v in np.percentile(b, [2.5, 97.5]))
        out[k + "_mayoritaria"] = baselines[k]
    return out, pred


def main():
    global SITE, TEMPL, TMETA
    SITE = {f: site_px(f) for f in FACES}
    TEMPL, TMETA = build_templates()
    print("plantillas", TEMPL.shape, "sitio (px)", SITE, flush=True)
    n = R["casos_por_grupo"]
    jobs = []
    for ci, cond in enumerate(R["condiciones"]):
        for conj, base in (("calibracion", VAL["semillas"]["calibracion"]), ("evaluacion", VAL["semillas"]["evaluacion"])):
            for gi in range(len(GROUPS)):
                for k in range(n):
                    jobs.append((base * 100000 + ci * 10000 + gi * 100 + k, gi, cond))
    with Pool(cfg["n_procesos"], initializer=_init, initargs=(SITE, TEMPL, TMETA)) as p:
        rows = p.map(analyse, jobs, chunksize=4)
    t = pd.DataFrame(rows)
    t["conjunto"] = np.where(t.semilla // 100000 == VAL["semillas"]["calibracion"], "calibracion", "evaluacion")
    t.to_csv(ROOT / R["tabla_casos"], index=False, float_format="%.5g")
    rng = np.random.default_rng(cfg["semilla"])
    cols = [f"s_{g}" for g in GROUPS]
    res, confs = [], []
    T0 = None
    for cond in R["condiciones"]:
        cal, ev = t[(t.condicion == cond) & (t.conjunto == "calibracion")], t[(t.condicion == cond) & (t.conjunto == "evaluacion")]
        ycal = cal.verdad.map(GROUPS.index).to_numpy(); yev = ev.verdad.map(GROUPS.index).to_numpy()
        T = fit_temperature(cal[cols].to_numpy(), ycal)
        T0 = T if T0 is None else T0
        m, pred = metrics(ev[cols].to_numpy(), yev, T, rng)
        res.append({"condicion": cond, "calibracion": "recalibrada", **m})
        c = pd.crosstab(pd.Series([GROUPS[i] for i in yev], name="verdad"), pd.Series([GROUPS[i] for i in pred], name="predicho")).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
        c.insert(0, "condicion", cond); confs.append(c.reset_index())
    r = pd.DataFrame(res)
    r.to_csv(ROOT / R["tabla_resumen"], index=False, float_format="%.4g")
    pd.concat(confs).to_csv(ROOT / R["tabla_confusion"], index=False)
    print(r.round(3).to_string(index=False))
    u0, u1 = VAL["V0_recuperacion_sintetica"], VAL["V1_desajuste_de_simulador"]
    v0 = r[(r.condicion == "V0_misma_punta") & (r.calibracion == "recalibrada")].iloc[0]
    print()
    print("V0 frente a umbrales:")
    for name, val, thr, sense in (("H frente al resto", v0.H_vs_resto, u0["exactitud_top1_H_vs_resto_min"], ">="),
                                  ("grupos gruesos", v0.grupos_gruesos, u0["exactitud_top1_grupos_gruesos_min"], ">="),
                                  ("top-3", v0.top3, u0["exactitud_top3_biblioteca_min"], ">="),
                                  ("Brier", v0.brier, u0["brier_max"], "<="), ("ECE", v0.ece, u0["ece_max"], "<=")):
        ok = val >= thr if sense == ">=" else val <= thr
        print(f"  {name}: {val:.3f} (umbral {sense} {thr}) -> {'PASA' if ok else 'NO PASA'}")
    for cond in list(R["condiciones"])[1:]:
        v1 = r[(r.condicion == cond) & (r.calibracion == "recalibrada")].iloc[0]
        drop = v0.grupos_gruesos - v1.grupos_gruesos
        print(f"{cond}: caída en grupos gruesos {drop:.3f} (umbral <= {u1['caida_exactitud_grupos_gruesos_max']}) -> "
              f"{'PASA' if drop <= u1['caida_exactitud_grupos_gruesos_max'] else 'NO PASA'}; ECE recalibrada {v1.ece:.3f} "
              f"(umbral <= {u1['ece_max_tras_recalibrar']}) -> {'PASA' if v1.ece <= u1['ece_max_tras_recalibrar'] else 'NO PASA'}")
    print("FIN")


def _init(site, templ, tmeta):
    global SITE, TEMPL, TMETA
    SITE, TEMPL, TMETA = site, templ, tmeta


if __name__ == "__main__":
    main()
