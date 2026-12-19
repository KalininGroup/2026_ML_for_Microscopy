"""The studied site on the MEASURED stack of molecule 4. No probabilities: the synthetic calibration does not hold
when the model changes (ECE 0.33 with another conformation), so scores and their per-slice differences are reported.

Usage: python -u scripts/p4_aplicacion_sitio.py
1. Global pose: variant R = H (v3) is registered on the stack with the local metric (LoG + mask), free rotation,
   for each face and amplitude. That pose is used for every variant.
2. The crop centre is carried from the simulated to the experimental frame with a marker image.
3. For each group R: per-slice ZNCC, in the site crop, between the measured stack and the simulation of that variant
   placed with the global pose, allowing a common local shift of ± `busqueda_local_px` and a height offset per
   group (`desfases_z_A`).
4. Held-out slices test: the pose is fitted on the even slices only and evaluated on the odd ones.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import apply_pose, log_stack, register, zncc  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
# Sensibilidad a la punta (N9): `--punta K Q` usa las simulaciones df_k<K>_q<Q>_A*.npz en vez de las del método
TIP = (float(sys.argv[sys.argv.index("--punta") + 1]), float(sys.argv[sys.argv.index("--punta") + 2])) if "--punta" in sys.argv else None
# Sensibilidad a la deriva (N16): `--deriva-por-corte N` deja que CADA corte elija su desplazamiento en ± N px
PER_SLICE = int(sys.argv[sys.argv.index("--deriva-por-corte") + 1]) if "--deriva-por-corte" in sys.argv else None
SUF = ("" if TIP is None else f"_k{TIP[0]}_q{TIP[1]}") + ("" if PER_SLICE is None else f"_deriva{PER_SLICE}")


def dfname(amp):
    return f"df_A{amp:.2f}.npz" if TIP is None else f"df_k{TIP[0]}_q{TIP[1]}_A{amp:.2f}.npz"
VAL = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))
BLOQUE = sys.argv[sys.argv.index("--bloque") + 1] if "--bloque" in sys.argv else ""   # E1: p. ej. «_M1»
V, P, A, B, ML = cfg["variantes" + BLOQUE], cfg["ppafm"], cfg["aplicacion" + BLOQUE], cfg["busqueda"], cfg["metrica_local"]
GROUPS, FACES, AMPS = VAL["biblioteca_R"], cfg["registro"]["caras"], P["amplitudes_A"]
OUT = ROOT / V["salida"]
PX = P["paso_xy_A"]
RAD = int(round(V["recorte_radio_A"] / PX))
EXP = Stack.load(ROOT / "data/processed/pilas", A["experimento"])
if "z_rel_max_A" in A:          # E2: pilas más altas que la simulación (M3: 6,2 Å) se recortan a los cortes cercanos
    import dataclasses
    _k = (EXP.z_A - EXP.z_A[0]) <= A["z_rel_max_A"] + 1e-6
    EXP = dataclasses.replace(EXP, **{f: (getattr(EXP, f)[_k] if getattr(EXP, f) is not None and np.ndim(getattr(EXP, f)) >= 1
                                          and len(getattr(EXP, f)) == len(_k) else getattr(EXP, f))
                                    for f in ("z_A", "df_Hz", "df_aligned_Hz", "current", "shift_px", "noise_Hz", "noise_fast_Hz",
                                              "offset_Hz", "scans")})
MASK = molecule_mask_stack(EXP.df_Hz)
SIG = ML["log_sigma_A"] / EXP.dx_A
EXP_LOG = log_stack(EXP.df_Hz, SIG)


def site_px(face):
    s_ref, ref = sim.read_xyz(OUT / "H" / f"geometria_{face}.xyz")
    s_var, var = sim.read_xyz(OUT / "CH3" / f"geometria_{face}.xyz")
    hr, hv = np.array([a != "H" for a in s_ref]), np.array([a != "H" for a in s_var])
    d = np.linalg.norm(var[hv][:, None] - ref[hr][None], axis=2)
    new = var[hv][np.argmax(d.min(1))]
    anchor = ref[hr][np.argmin(np.linalg.norm(ref[hr] - new, axis=1))]
    lo = np.load(OUT / "H" / face / dfname(AMPS[0]))["lo"]
    xy = anchor[:2] + 0.8 * (new[:2] - anchor[:2]) - lo
    return int(round(xy[0] / PX)), int(round(xy[1] / PX))


def pose(args):
    face, amp, sl = args
    d = np.load(OUT / "H" / face / dfname(amp))
    df, z = d["df"], d["z"]
    e, ze = EXP_LOG[sl], EXP.z_A[sl]
    r = register(e, ze, log_stack(df, SIG), z, range(0, 360, B["paso_angulo_grueso"]), mask=MASK, z0_step=B["paso_z0_grueso"])
    fine = np.arange(r.angle_deg - B["ventana_angulo_fina"], r.angle_deg + B["ventana_angulo_fina"] + 0.1, B["paso_angulo_fino"])
    r2 = register(e, ze, log_stack(df, SIG), z, fine, mirrors=(r.mirror,), mask=MASK, z0_step=1)
    r = r2 if r2.score >= r.score else r
    r.sim_matched = None
    return face, amp, r


def local_scores(face, amp, reg, z_fit, rows_per_slice=None):
    """ZNCC por corte de cada grupo en el recorte del sitio, con la pose dada (ajustada sobre los cortes `z_fit`)."""
    shape = EXP.df_Hz.shape[1:]
    z = np.load(OUT / "H" / face / dfname(amp))["z"]
    cx, cy = site_px(face)
    marker = np.zeros((len(z),) + np.load(OUT / "H" / face / dfname(amp))["df"].shape[1:], np.float32)
    marker[:, cy - 2:cy + 3, cx - 2:cx + 3] = 1.0
    # la pose se definió con z_exp[0] = primer corte del ajuste; se evalúa en TODOS los cortes respecto a ese origen
    class _R:  # copia ligera de la pose con el origen de z desplazado al primer corte de toda la pila
        pass
    full = _R(); full.mirror, full.angle_deg, full.shift_px = reg.mirror, reg.angle_deg, reg.shift_px
    dz = z[1] - z[0]
    full.z0_index = reg.z0_index - (z_fit[0] - EXP.z_A[0]) / dz
    mk = apply_pose(marker, z, EXP.z_A, full, shape, fill="constant")[0]
    if mk.max() <= 0:
        return None
    sy, sx = np.unravel_index(np.argmax(ndi_gauss(mk)), mk.shape)
    m = A["busqueda_local_px"] if PER_SLICE is None else PER_SLICE
    r = min(RAD, sy - m, sx - m, shape[0] - 1 - sy - m, shape[1] - 1 - sx - m)
    out = {"sitio_fila": int(sy), "sitio_col": int(sx), "radio_px": int(r)}
    if r < 12:
        return out
    obs = EXP.df_Hz[:, sy - r:sy + r + 1, sx - r:sx + r + 1]
    res, dzs = {}, {}
    ident = _R(); ident.mirror, ident.angle_deg, ident.shift_px, ident.z0_index = reg.mirror, reg.angle_deg, reg.shift_px, 0
    rel = (EXP.z_A - EXP.z_A[0]) / dz
    for g in GROUPS:
        d = np.load(OUT / g / face / dfname(amp))
        rot = apply_pose(d["df"], d["z"], d["z"], ident, shape)      # girada y recortada una sola vez, en la malla z simulada
        best, best_off = None, 0.0
        # La altura se reajusta para CADA grupo (regla 8: el parámetro molesto se optimiza igual para todos los
        # candidatos, no solo para R = H). Un grupo que sobresale desplaza la altura óptima.
        for off in A["desfases_z_A"]:
            q = full.z0_index + off / dz + rel
            if q.min() < 0 or q.max() > len(d["z"]) - 1:
                continue
            lo = np.clip(np.floor(q).astype(int), 0, len(d["z"]) - 2); w = (q - lo)[:, None, None]
            st = (1 - w) * rot[lo] + w * rot[lo + 1]
            if PER_SLICE is None:
                for dy in range(-m, m + 1):
                    for dx in range(-m, m + 1):
                        c = st[:, sy - r + dy:sy + r + 1 + dy, sx - r + dx:sx + r + 1 + dx]
                        per = np.array([zncc(a, b) for a, b in zip(obs, c)])
                        if best is None or per.mean() > best.mean():
                            best, best_off = per, off
            else:                                    # cada corte elige su desplazamiento: absorbe la deriva entre cortes
                o = obs.reshape(len(obs), -1); o = o - o.mean(1, keepdims=True); o /= np.linalg.norm(o, axis=1, keepdims=True)
                per = np.full(len(obs), -np.inf)
                for dy in range(-m, m + 1):
                    for dx in range(-m, m + 1):
                        c = st[:, sy - r + dy:sy + r + 1 + dy, sx - r + dx:sx + r + 1 + dx].reshape(len(obs), -1)
                        c = c - c.mean(1, keepdims=True)
                        per = np.maximum(per, (o * c).sum(1) / np.maximum(np.linalg.norm(c, axis=1), 1e-12))
                if best is None or per.mean() > best.mean():
                    best, best_off = per, off
        res[g], dzs[g] = best, best_off
    out["por_corte"], out["desfase_z"] = res, dzs
    return out


def ndi_gauss(a):
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(a, 2)


def main():
    nz = len(EXP.z_A)
    all_sl, even, odd = slice(None), slice(0, nz, 2), slice(1, nz, 2)
    jobs = [(f, a, sl) for f in FACES for a in AMPS for sl in (all_sl, even)]
    with Pool(cfg["n_procesos"]) as p:
        poses = p.map(pose, jobs)
    rows, per_slice = [], []
    for (face, amp, sl), (_, _, reg) in zip(jobs, poses):
        kind = "todos" if sl == all_sl else "pares"
        ls = local_scores(face, amp, reg, EXP.z_A[sl])
        base = {"cara": face, "amplitud_A": amp, "pose_con_cortes": kind, "zncc_global_local": reg.score,
                "angulo": reg.angle_deg, "espejo": reg.mirror, "z0_indice": reg.z0_index}
        if ls is None or "por_corte" not in ls:
            rows.append({**base, "aviso": "el sitio cae fuera de la ventana experimental o demasiado cerca del borde",
                         **({} if ls is None else {k: v for k, v in ls.items()})})
            continue
        base.update({k: v for k, v in ls.items() if k not in ("por_corte", "desfase_z")})
        for g, per in ls["por_corte"].items():
            use = np.ones(nz, bool) if kind == "todos" else (np.arange(nz) % 2 == 1)
            rows.append({**base, "grupo": g, "desfase_z_A": ls["desfase_z"][g], "zncc_sitio": float(per[use].mean()),
                         "zncc_sitio_cortes_ajuste": float(per[~use].mean()) if kind == "pares" else np.nan,
                         "residuo_rel": float((1 - per[use] ** 2).mean()),
                         "residuo_rel_cortes_ajuste": float((1 - per[~use] ** 2).mean()) if kind == "pares" else np.nan})
            for k, v in enumerate(per):
                per_slice.append({"cara": face, "amplitud_A": amp, "pose_con_cortes": kind, "grupo": g, "corte": k,
                                  "z_A": EXP.z_A[k], "zncc": float(v)})
    t = pd.DataFrame(rows); ps = pd.DataFrame(per_slice)
    t.to_csv(ROOT / A["tabla"].replace(".csv", SUF + ".csv"), index=False, float_format="%.4g")
    ps.to_csv(ROOT / A["tabla_cortes"].replace(".csv", SUF + ".csv"), index=False, float_format="%.4g")
    # Diferencia por corte frente a R = H, para cada cara y amplitud (pose ajustada con todos los cortes)
    dif = []
    for (f, a), x in ps[ps.pose_con_cortes == "todos"].groupby(["cara", "amplitud_A"]):
        pv = x.pivot(index="corte", columns="grupo", values="zncc")
        for g in GROUPS:
            if g != "H":
                d = pv[g] - pv["H"]
                dif.append({"cara": f, "amplitud_A": a, "grupo": g, "dif_media": d.mean(), "dif_sd": d.std(ddof=1),
                            "ee_min": d.std(ddof=1) / np.sqrt(len(d)), "cortes_a_favor": int((d > 0).sum()), "n": len(d)})
    pd.DataFrame(dif).to_csv(ROOT / A["tabla_dif"].replace(".csv", SUF + ".csv"), index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(t[t.pose_con_cortes == "todos"].drop_duplicates(["cara", "amplitud_A"])[
        ["cara", "amplitud_A", "zncc_global_local", "angulo", "espejo", "z0_indice", "sitio_fila", "sitio_col", "radio_px"]].round(3).to_string(index=False))
    if "grupo" in t:
        a = t[(t.pose_con_cortes == "todos") & t.grupo.notna()]
        print(a.pivot_table(index="grupo", columns=["cara", "amplitud_A"], values="zncc_sitio").reindex(GROUPS).round(3).to_string())
        print(a.pivot_table(index="grupo", columns=["cara", "amplitud_A"], values="desfase_z_A").reindex(GROUPS).round(2).to_string())
    print("FIN")


if __name__ == "__main__":
    main()
