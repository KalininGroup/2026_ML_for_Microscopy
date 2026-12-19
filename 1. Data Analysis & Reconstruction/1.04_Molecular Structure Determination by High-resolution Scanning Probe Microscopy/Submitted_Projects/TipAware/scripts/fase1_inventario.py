"""Phase 1: inventory of every GXSM image (.nc) in the dataset. READ-ONLY on data/raw.

Usage: python scripts/fase1_inventario.py [configs/fase1.yaml]
Outputs: one row per image (inventario_csv) and one row per scan (barridos_csv).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from afmstruct.io import read_gxsm  # noqa: E402

ROOT = Path(__file__).parents[1]


def row(args) -> dict:
    path, raw_root = args
    rel = path.relative_to(raw_root)
    r = {"molecula": rel.parts[0], "subcarpeta": "/".join(rel.parts[1:-1]), "archivo": path.name}
    try:
        im = read_gxsm(path)
    except Exception as e:  # se registra, no se oculta
        r["error"] = f"{type(e).__name__}: {e}"
        return r
    m = im.meta
    r.update({"scan": m.get("scan"), "canal": m.get("channel"), "prefijo": m.get("prefix"), "raiz": m.get("stem"), "unidad": im.unit, "etiqueta": im.label})
    for k in ("nx", "ny", "n_time", "n_value", "dz_scale", "range_x_A", "range_y_A", "dx_A", "dy_A", "offset_x_A",
              "offset_y_A", "rotation_deg", "bias_V", "z_setpoint_A", "current_setpoint_nA", "f0_center_Hz",
              "f_dds_monitor_Hz", "amplitude_setpoint_rawunits", "amplitude_monitor_rawunits", "exec_monitor_rawunits",
              "dfreq_monitor_Hz", "phase_setpoint_deg", "amplitude_controller_on", "dfreq_controller_on",
              "dfreq_setpoint_Hz", "z_servo_CP", "z_servo_CI", "slope_x", "slope_y", "scan_speed_A_per_s",
              "z_piezo_A_per_V", "scan_time_s", "t_start_unix", "t_end_unix", "scan_direction", "dateofscan", "title"):
        r[k] = m.get(k)
    d = im.data
    fin = np.isfinite(d)
    r["frac_no_finito"] = 1 - fin.mean()
    # filas no adquiridas (barrido interrumpido) quedan en 0 exacto
    r["filas_todo_cero"] = int((np.abs(d).sum(axis=1) == 0).sum())
    v = d[fin]
    for name, val in zip(("min", "p01", "mediana", "p99", "max"), np.percentile(v, [0, 1, 50, 99, 100])):
        r[f"dato_{name}"] = val
    r["dato_media"], r["dato_std"] = v.mean(), v.std()
    return r


def ventana(args) -> dict:
    """Ventana recién medida de un barrido a altura constante.

    Observado en la fase 1: GXSM no borra el búfer entre barridos, así que cada imagen conserva píxeles de barridos
    anteriores. Los píxeles medidos en ESTE barrido son los que tienen Topo == z_setpoint (tolerancia `tol_A`).
    Si un barrido anterior usó la misma consigna, la máscara incluye también sus píxeles (relleno < 1).
    """
    base, mol, scan, zsp, tol, sat, pre = args
    out = {"molecula": mol, "scan": scan}
    try:
        t = read_gxsm(base / f"{pre}-M-Xp-Topo.nc")
        f = read_gxsm(base / f"{pre}-Xp-McBSP-Freq.nc")
    except FileNotFoundError:
        return out
    if t.data.shape != f.data.shape:
        return out
    m = np.abs(t.data - zsp) < tol
    if not m.any():
        out["win_frac"] = 0.0
        return out
    ys, xs = np.where(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    box = np.zeros_like(m); box[y0:y1 + 1, x0:x1 + 1] = True
    d = f.data[m]
    out.update({"win_x0_px": x0, "win_x1_px": x1, "win_y0_px": y0, "win_y1_px": y1,
                "win_ancho_A": (x1 - x0 + 1) * f.meta["dx_A"], "win_alto_A": (y1 - y0 + 1) * f.meta["dy_A"],
                "win_frac": m.mean(), "win_relleno": m.sum() / box.sum(),
                "win_df_Hz_min": d.min(), "win_df_Hz_mediana": np.median(d), "win_df_Hz_max": d.max(),
                "win_df_Hz_std": d.std(), "win_df_saturado_px": int((d > sat).sum())})
    ip = base / f"{pre}-Xp-MixmIn-0mITunnel.nc"
    if ip.exists():
        i = read_gxsm(ip)
        if i.data.shape == m.shape:
            out.update({"win_I_min": i.data[m].min(), "win_I_max": i.data[m].max(), "win_I_std": i.data[m].std(),
                        "I_misma_malla_que_df": bool(np.allclose(i.x_A, f.x_A) and np.allclose(i.y_A, f.y_A)
                                                     and i.meta["offset_x_A"] == f.meta["offset_x_A"])})
    return out


def main():
    cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/fase1.yaml"))
    raw = ROOT / cfg["raw_root"]
    files = sorted(f for f in raw.rglob("*.nc") if not cfg.get("carpetas") or f.relative_to(raw).parts[0] in cfg["carpetas"])
    with Pool(cfg["n_procesos"]) as p:
        rows = p.map(row, [(f, raw) for f in files], chunksize=16)
    df = pd.DataFrame(rows).sort_values(["molecula", "subcarpeta", "scan", "canal"])
    out = ROOT / cfg["inventario_csv"]
    df.to_csv(out, index=False, float_format="%.12g")
    print(f"{len(df)} imágenes -> {out}; errores: {df['error'].notna().sum() if 'error' in df else 0}")

    # Resumen por barrido: altura z (media del canal Topo, Å) y Δf
    g = df[df.subcarpeta == ""]
    piv = {}
    for (mol, scan), s in g.groupby(["molecula", "scan"]):
        d = {"molecula": mol, "scan": scan, "prefijo": s.prefijo.iloc[0], "raiz": s.raiz.iloc[0], "canales": ";".join(sorted(s.canal))}
        f0 = s.iloc[0]
        for k in ("nx", "ny", "range_x_A", "range_y_A", "dx_A", "offset_x_A", "offset_y_A", "rotation_deg", "bias_V",
                  "z_setpoint_A", "current_setpoint_nA", "z_servo_CP", "z_servo_CI", "scan_time_s", "t_start_unix",
                  "amplitude_setpoint_rawunits", "f0_center_Hz", "scan_direction", "filas_todo_cero"):
            d[k] = f0[k]
        for canal, pref in (("M-Xp-Topo", "topo_A"), ("Xp-McBSP-Freq", "df_Hz"), ("Xp-MixmIn-0mITunnel", "I"),
                            ("Xp-McBSP-Ampl", "ampl"), ("Xp-McBSP-Exec", "exec")):
            c = s[s.canal == canal]
            if len(c):
                c = c.iloc[0]
                d[f"{pref}_unidad"] = c.unidad
                for q in ("min", "mediana", "max", "std"):
                    d[f"{pref}_{q}"] = c[f"dato_{q}"]
        piv[(mol, scan)] = d
    b = pd.DataFrame(piv.values()).sort_values(["molecula", "scan"])
    ch = b[(b.z_servo_CP == 0) & b.df_Hz_mediana.notna() & b.topo_A_mediana.notna()]
    args = [(ROOT / cfg["raw_root"] / r.molecula, r.molecula, int(r.scan), r.z_setpoint_A, cfg["tol_ventana_A"], cfg["saturacion_Hz"], r.raiz)
            for r in ch.itertuples()]
    with Pool(cfg["n_procesos"]) as p:
        w = pd.DataFrame(p.map(ventana, args, chunksize=4))
    b = b.merge(w, on=["molecula", "scan"], how="left")
    b["ventana_completa"] = ((b.win_relleno > cfg["relleno_min"]) & (b.win_df_saturado_px == 0)
                             & (b.win_ancho_A >= cfg["ventana_min_A"]) & (b.win_alto_A >= cfg["ventana_min_A"]))
    b["tiempo_incoherente"] = b.scan_time_s <= 0
    # Pilas en z: barridos consecutivos con la misma ventana (bbox ± tol px) y el mismo offset
    k = b[b.ventana_completa].copy()
    key = ["molecula", "offset_x_A", "offset_y_A", "win_x0_px", "win_x1_px", "win_y0_px", "win_y1_px"]
    pil = (k.groupby(key).agg(n_alturas=("z_setpoint_A", "nunique"), n_barridos=("scan", "size"),
                               scan_ini=("scan", "min"), scan_fin=("scan", "max"),
                               z_min_A=("z_setpoint_A", "min"), z_max_A=("z_setpoint_A", "max"),
                               ancho_A=("win_ancho_A", "first"), alto_A=("win_alto_A", "first"),
                               con_I=("win_I_std", "count")).reset_index()
           .sort_values(["molecula", "scan_ini"]))
    pil.to_csv(ROOT / cfg["pilas_csv"], index=False, float_format="%.8g")
    print(f"{len(pil)} grupos de ventana -> {cfg['pilas_csv']}")
    b.to_csv(ROOT / cfg["barridos_csv"], index=False, float_format="%.12g")
    print(f"{len(b)} barridos -> {cfg['barridos_csv']}")


if __name__ == "__main__":
    main()
