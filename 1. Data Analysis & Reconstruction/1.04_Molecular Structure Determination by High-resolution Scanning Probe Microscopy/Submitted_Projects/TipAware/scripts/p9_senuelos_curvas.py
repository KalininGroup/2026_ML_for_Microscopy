"""The article's molecule against the decoys, judged by the point spectra.

Usage: python -u scripts/p9_senuelos_curvas.py
For each candidate in `senuelos.candidatos` (decoy-test simulations in `senuelos.salida`, 0.5 N/m uncharged tip):
1. pose on the molecule-4 stack: local registration (−LoG + mask), refined ±`ventana_angulo_deg` around the rotation
   and mirror saved by the decoy test (`ajuste_A*.json`), at amplitude `amplitud_pose_A`; same pose for the three amplitudes;
2. at the 7 point-spectrum positions over the molecule (the same as the calibration), simulated against measured Δf(z):
   rms residual in Hz with a common height offset (global rms criterion), and
   Pearson r between the measured and simulated well height (first local minimum).
Each metric takes, per candidate, the best of 2 faces × 3 amplitudes. Criterion fixed before running.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import p8_calibracion_curvas as m  # noqa: E402
import p9_isodensidad as q  # noqa: E402

ROOT, C = m.ROOT, m.C
SC, S, B = {**m.cfg["senuelos_curvas"], **m.cfg["senuelos_curvas_remuestreo"]}, m.cfg["senuelos"], m.cfg["busqueda"]
OUT = ROOT / S["salida"]
MASK = m.molecule_mask_stack(m.EXP.df_Hz)
ELOG = m.log_stack(m.EXP.df_Hz, m.SIG)
MOL, E, POS, HYST, _, _ = m.experimental()
T7 = pd.read_csv(ROOT / "results/tables/p7_vpdata_M4.csv"); T7 = T7[T7.scan == 748].set_index("vp")
ZMED = T7.loc[MOL, "z_min_A"].to_numpy()
D = SC.get("desfases_z_A", C["desfases_z_A"]); OFFS = np.arange(D["min"], D["max"] + 1e-9, D["paso"])


def evaluate(args):
    name, face = args
    j = json.loads((OUT / name / face / f"ajuste_A{SC['amplitud_pose_A']:.2f}.json").read_text())
    d = np.load(OUT / name / face / f"df_A{SC['amplitud_pose_A']:.2f}.npz")
    w = SC["ventana_angulo_deg"]
    r = m.register(ELOG, m.EXP.z_A, m.log_stack(d["df"], m.SIG), d["z"], np.arange(j["angulo_local"] - w, j["angulo_local"] + w + 0.1, B["paso_angulo_fino"]),
                   mirrors=(j["espejo_local"],), mask=MASK, z0_step=1)
    ident = type("R", (), dict(mirror=r.mirror, angle_deg=r.angle_deg, shift_px=r.shift_px, z0_index=0))()
    rows = []
    for amp in m.P["amplitudes_A"]:
        s = np.load(OUT / name / face / f"df_A{amp:.2f}.npz"); z = s["z"]
        rot = m.apply_pose(s["df"], z, z, ident, m.EXP.df_Hz.shape[1:])
        S_ = np.array([rot[:, int(round(a)) - 1:int(round(a)) + 2, int(round(b)) - 1:int(round(b)) + 2].mean(axis=(1, 2)) for a, b in POS])
        best = (np.inf, np.nan, None)
        for o in OFFS:
            zq = z[0] + o + m.ZG
            if zq[0] < z[0] or zq[-1] > z[-1]:
                continue
            Sm = np.array([np.interp(zq, z, c) for c in S_])
            tot = float(np.sqrt(np.mean((Sm - E) ** 2)))
            if tot < best[0]:
                best = (tot, float(o), np.mean((Sm - E) ** 2, axis=1))     # el último: error cuadrático medio de cada curva
        zs = np.array([q.zmin_parab(z, c) for c in S_]); ok = np.isfinite(zs)
        rr = float(np.corrcoef(ZMED[ok], zs[ok])[0, 1]) if ok.sum() >= 5 else np.nan
        rows.append({"candidato": name, "cara": face, "amplitud_A": float(amp), "zncc_local_pose": float(r.score), "angulo_deg": r.angle_deg,
                     "espejo": bool(r.mirror), "rms_Hz": best[0], "desfase_z_A": best[1],
                     "desfase_en_el_borde": bool(np.isfinite(best[1]) and (abs(best[1] - OFFS[0]) < 1e-6 or abs(best[1] - OFFS[-1]) < 1e-6)),
                     "r_alturas": rr, "n_alturas": int(ok.sum()), "mse_por_curva": best[2], "z_pozo_sim": zs})
    return rows


def bootstrap(t, obj):
    """Remuestreo con reposición de las curvas, solo en la fila de amplitud del instrumento (`amplitud_A`).

    Pose y desfase de altura quedan fijos por fila (elegidos con todas las curvas): es optimista. Las muestras con menos
    de `min_curvas_distintas` curvas distintas se vuelven a sortear. Si la métrica del objetivo no es finita, cuenta
    como último. Además, dejar-uno-fuera: puesto del objetivo al quitar cada curva.
    """
    rng = np.random.default_rng(m.cfg["semilla"])
    t = t[np.isclose(t.amplitud_A, SC["amplitud_A"])]
    n = len(MOL); names = t.candidato.to_numpy()
    mse = np.stack(t.mse_por_curva.to_numpy()); zs = np.stack(t.z_pozo_sim.to_numpy())
    cands = sorted(set(names)); idx = {c: np.nonzero(names == c)[0] for c in cands}

    def ranks(k):
        rms = np.sqrt(mse[:, k].mean(1)); zk, mk = zs[:, k], ZMED[k]
        r = np.array([np.corrcoef(mk[np.isfinite(z)], z[np.isfinite(z)])[0, 1]
                      if len(set(k[np.isfinite(z)])) >= SC["min_curvas_distintas"] and np.std(mk[np.isfinite(z)]) > 0 else np.nan for z in zk])
        out = {}
        for key, v, better in (("rms_Hz", rms, np.nanmin), ("r_alturas", r, np.nanmax)):
            best = {c: better(v[idx[c]]) if np.isfinite(v[idx[c]]).any() else np.nan for c in cands}
            o = best[obj]; vals = np.array([best[c] for c in cands if c != obj])
            out[key] = len(cands) if not np.isfinite(o) else 1 + int(np.sum(vals <= o) if key == "rms_Hz" else np.sum(vals >= o))
        return out

    acc = {"rms_Hz": [], "r_alturas": []}; done = 0
    while done < SC["n_remuestreos"]:
        k = rng.integers(0, n, n)
        if len(set(k)) < SC["min_curvas_distintas"]:
            continue
        for key, v in ranks(k).items():
            acc[key].append(v)
        done += 1
    loo = [ranks(np.delete(np.arange(n), i)) for i in range(n)]
    res = {}
    for key in acc:
        a = np.array(acc[key]); l = [d[key] for d in loo]
        res[key] = (float(np.mean(a == 1)), float(np.mean(a <= SC["rango_aceptacion"])), int(min(l)), int(max(l)))
    return res


def main():
    names = list(S["candidatos"]); obj = S["objetivo"]
    jobs = [(n, f) for n in names for f in m.cfg["registro"]["caras"]]
    with Pool(SC["n_procesos"]) as p:
        rows = [r for rs in p.imap_unordered(evaluate, jobs) for r in rs]
    t = pd.DataFrame(rows).sort_values(["candidato", "cara", "amplitud_A"])
    boot = bootstrap(t, obj)
    t.drop(columns=["mse_por_curva", "z_pozo_sim"]).to_csv(ROOT / SC["tabla"], index=False, float_format="%.4g")
    res = t.groupby("candidato").agg(rms_Hz=("rms_Hz", "min"), r_alturas=("r_alturas", "max")).reset_index()
    res["rango_rms"] = res.rms_Hz.rank(method="min").astype(int)
    res["rango_r"] = res.r_alturas.rank(ascending=False, method="min").astype(int)
    res.sort_values("rms_Hz").to_csv(ROOT / SC["tabla_resumen"], index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(f"umbral de reproducción de P1b (2 × histéresis) = {2 * HYST:.2f} Hz")
    print(res.sort_values("rms_Hz").round(3).to_string(index=False))
    for key, asc in (("rms_Hz", True), ("r_alturas", False)):
        o = res.set_index("candidato")[key]; dec = o.drop(obj)
        best_dec = dec.min() if asc else dec.max()
        n_beat = int((dec > o[obj]).sum() if asc else (dec < o[obj]).sum())
        rank = int(res.set_index("candidato")["rango_rms" if key == "rms_Hz" else "rango_r"][obj])
        print(f"{key}: objetivo {o[obj]:.3f}, puesto {rank} de {len(o)}; supera a {n_beat} de {len(dec)} señuelos; mejor señuelo {best_dec:.3f} "
              f"({dec.idxmin() if asc else dec.idxmax()}); discrimina (puesto ≤ {SC['rango_aceptacion']}): {rank <= SC['rango_aceptacion']}")
        for amp, g in t.groupby("amplitud_A"):
            v = g.groupby("candidato")[key].agg("min" if asc else "max")
            print(f"   A = {amp} Å: puesto del objetivo {int(v.rank(ascending=asc, method='min')[obj])} de {len(v)}")
    print(f"remuestreo de las {len(MOL)} curvas con A = {SC['amplitud_A']} Å ({SC['n_remuestreos']} veces; desfase de altura y pose fijos; ≥ {SC['min_curvas_distintas']} curvas distintas): "
          f"fracción en que el objetivo es 1.º: residuo {boot['rms_Hz'][0]:.2f}, r {boot['r_alturas'][0]:.2f}; "
          f"queda entre los {SC['rango_aceptacion']} primeros: residuo {boot['rms_Hz'][1]:.2f}, r {boot['r_alturas'][1]:.2f}")
    print(f"dejar una curva fuera (A = {SC['amplitud_A']} Å): puesto del objetivo entre {boot['rms_Hz'][2]} y {boot['rms_Hz'][3]} con el residuo; "
          f"entre {boot['r_alturas'][2]} y {boot['r_alturas'][3]} con r")
    pd.DataFrame(boot, index=["frac_primero", "frac_entre_los_primeros", "puesto_min_dejando_uno", "puesto_max_dejando_uno"]).to_csv(ROOT / SC["tabla_remuestreo"], float_format="%.4g")
    m.plots.style()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, key, lab in ((axs[0], "rms_Hz", "residuo de Δf(z) en los 7 puntos (Hz) · menor es mejor"), (axs[1], "r_alturas", "r entre alturas del pozo medidas y simuladas · mayor es mejor")):
        o = res.sort_values(key, ascending=(key == "rms_Hz"))
        cols = [m.plots.ACCENT if c == obj else ("#f0ad4e" if c == "mol4_sin_COOH" else m.plots.MUTED) for c in o.candidato]
        ax.barh(range(len(o)), o[key], color=cols); ax.set_yticks(range(len(o))); ax.set_yticklabels(o.candidato, fontsize=7); ax.invert_yaxis()
        ax.set_title(lab, fontsize=9)
        if key == "rms_Hz":
            ax.axvline(2 * HYST, color="#d9534f", lw=1, ls="--"); ax.text(2 * HYST, len(o) - 0.5, " umbral P1b", color="#d9534f", fontsize=7)
            ax.set_xlim(min(o[key]) * 0.9, None)
    fig.suptitle("scripts/p9_senuelos_curvas.py · configs/simulacion.yaml (senuelos_curvas, senuelos) · M4, 7 curvas del barrido 748 · azul: estructura del artículo (R = H); naranja: la misma sin COOH",
                 fontsize=7, color=m.plots.MUTED)
    fig.tight_layout(); fig.savefig(ROOT / SC["figura"], dpi=95)
    print("FIN")


if __name__ == "__main__":
    main()
