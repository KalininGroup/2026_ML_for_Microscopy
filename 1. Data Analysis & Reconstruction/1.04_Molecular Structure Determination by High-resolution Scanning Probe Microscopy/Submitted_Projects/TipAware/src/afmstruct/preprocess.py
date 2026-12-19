"""Building Δf(x, y, z) stacks from constant-height GXSM scans.

Each `.nc` is a mosaic: only the pixels with Topo == z_setpoint were measured in that scan. Here the full-window
scans that share a window are selected, cropped, sorted by height and aligned laterally.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from .io import read_gxsm

BBOX = ["win_x0_px", "win_x1_px", "win_y0_px", "win_y1_px"]


@dataclass
class Stack:
    """Pila de cortes a altura constante. Ejes de los arrays 3D: (z, y, x), z creciente = punta más lejos."""

    molecule: str
    z_A: np.ndarray                 # (nz,) posición Z del piezo; offset absoluto desconocido
    df_Hz: np.ndarray               # (nz, ny, nx) recorte tal como se midió (es el que se usa por defecto)
    df_aligned_Hz: np.ndarray       # (nz, ny, nx) registrado corte a corte; EXPLORATORIO, ver align_stack
    current: np.ndarray | None      # (nz, ny, nx) canal de corriente, unidades del archivo (escala sin verificar)
    shift_px: np.ndarray            # (nz, 2) desplazamiento (dy, dx) aplicado a cada corte
    noise_Hz: np.ndarray            # (nz,) ruido por píxel entre líneas de barrido, en el borde de la ventana
    noise_fast_Hz: np.ndarray       # (nz,) ídem a lo largo de la línea (subestima: píxeles correlacionados)
    offset_Hz: np.ndarray           # (nz,) mediana de Δf en el borde (nivel del sustrato)
    scans: np.ndarray               # (nz,) número de barrido de cada corte
    dx_A: float
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.df_Hz.shape

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in ("z_A", "df_Hz", "df_aligned_Hz", "shift_px", "noise_Hz",
                                                "noise_fast_Hz", "offset_Hz", "scans")}
        if self.current is not None:
            arrays["current"] = self.current
        np.savez_compressed(folder / f"{self.molecule}_pila.npz", **arrays)
        meta = dict(self.meta, molecule=self.molecule, dx_A=self.dx_A, shape_zyx=list(self.shape),
                    axes="(z, y, x); z creciente = punta más lejos", units={"df": "Hz", "z": "Å", "dx": "Å"})
        (folder / f"{self.molecule}_pila.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        return folder / f"{self.molecule}_pila.npz"

    @classmethod
    def load(cls, folder: str | Path, molecule: str) -> "Stack":
        folder = Path(folder)
        a = np.load(folder / f"{molecule}_pila.npz")
        meta = json.loads((folder / f"{molecule}_pila.json").read_text())
        return cls(molecule=molecule, z_A=a["z_A"], df_Hz=a["df_Hz"], df_aligned_Hz=a["df_aligned_Hz"],
                   current=a["current"] if "current" in a else None, shift_px=a["shift_px"],
                   noise_Hz=a["noise_Hz"], noise_fast_Hz=a["noise_fast_Hz"], offset_Hz=a["offset_Hz"], scans=a["scans"], dx_A=meta["dx_A"], meta=meta)


def select_scans(scans: pd.DataFrame, molecule: str, min_area_frac: float = 0.7, background_gap_A: float = 1.0,
                 min_window_A: float = 15.0, min_time_rel: float = 0.5, exclude=()):
    """Elige los barridos que forman la pila de una molécula y la ventana común.

    1. Candidatos: ventana completa, de al menos `min_window_A` de lado, no listados en `exclude`.
    2. Referencia = la ventana compartida por más alturas (mismo offset de barrido).
    3. Se apartan como fondo los barridos más altos que el último de la referencia en más de
       `background_gap_A`, y los medidos en menos de `min_time_rel` veces el tiempo mediano de la referencia
       (otra adquisición: más rápidos, otro ruido). El fondo no interviene en el recorte.
    4. Voraz de verdad: en cada paso se añade el barrido que más área común conserva, mientras la
       intersección mantenga `min_area_frac` del área de la referencia. El resultado no depende del orden
       de las filas.
    5. Con alturas repetidas se conserva el barrido más próximo en número a la serie de referencia (misma
       tanda de medida), no el más reciente.
    Devuelve (pila, fondo, bbox_común).
    """
    s = scans[(scans.molecula == molecule) & (scans.ventana_completa == True)  # noqa: E712
              & (scans.win_ancho_A >= min_window_A) & (scans.win_alto_A >= min_window_A)
              & ~scans.scan.isin(list(exclude))].copy()
    if s.empty:
        raise ValueError(f"{molecule}: ningún barrido de ventana completa")
    key = ["offset_x_A", "offset_y_A"] + BBOX
    groups = s.groupby(key).z_setpoint_A.nunique().sort_values(ascending=False)
    ref = dict(zip(key, groups.index[0]))
    s = s[np.isclose(s.offset_x_A, ref["offset_x_A"]) & np.isclose(s.offset_y_A, ref["offset_y_A"])]
    in_ref = np.ones(len(s), bool)
    for k in BBOX:
        in_ref &= (s[k] == ref[k]).to_numpy()
    r = s[in_ref]
    zr = np.sort(r.z_setpoint_A.unique())
    z_top = zr[np.concatenate([[True], np.cumsum(np.diff(zr) > background_gap_A) == 0])].max()
    is_bg = (s.z_setpoint_A > z_top + background_gap_A) | (s.scan_time_s < min_time_rel * r.scan_time_s.median()) \
        | (in_ref & (s.z_setpoint_A > z_top))
    bg, s = s[is_bg], s[~is_bg]
    ref_scan = float(s[(s[BBOX] == [ref[k] for k in BBOX]).all(axis=1)].scan.median())
    # Alturas repetidas: se resuelven ANTES de intersecar, para que un barrido descartado no recorte la ventana
    s = s.assign(_d=(s.scan - ref_scan).abs()).sort_values(["_d", "scan"]).drop_duplicates("z_setpoint_A", keep="first")
    s = s.drop(columns="_d")
    box = [ref[k] for k in BBOX]                                   # x0, x1, y0, y1
    area = lambda b: max(0, b[1] - b[0] + 1) * max(0, b[3] - b[2] + 1)  # noqa: E731
    inter = lambda b, q: [max(b[0], q.win_x0_px), min(b[1], q.win_x1_px), max(b[2], q.win_y0_px), min(b[3], q.win_y1_px)]  # noqa: E731
    ref_area, keep, pool = area(box), [], list(s.itertuples())
    while pool:
        best = max(pool, key=lambda q: (area(inter(box, q)), -q.scan))
        new = inter(box, best)
        if area(new) < min_area_frac * ref_area:
            break
        box = new; keep.append(best.Index); pool.remove(best)
    return s.loc[keep].sort_values("z_setpoint_A"), bg.sort_values("z_setpoint_A"), dict(zip(BBOX, map(int, box)))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def drift_from_repeats(scans: pd.DataFrame, molecule: str, raw_root: str | Path, upsample: int = 10,
                       smooth_px: float = 2.0, min_overlap_px: int = 60, min_ncc: float = 0.8) -> pd.DataFrame:
    """Deriva lateral medida con pares de barridos repetidos a la MISMA consigna de altura.

    Columnas: `shift_fila_px`, `shift_col_px` = desplazamiento que hay que aplicar al barrido b para
    superponerlo al a (convención de `skimage.registration.phase_cross_correlation(a, b)`); el rasgo se movió
    en sentido contrario. La fila crece hacia y física decreciente (barrido TopDown). `deriva_A` es el módulo.
    `ncc` es la correlación normalizada entre a y b ya superpuestos: mide si el pico es real. `fiable` exige
    ncc >= `min_ncc`; por debajo, el contraste de los dos barridos no es el mismo (la altura real derivó) y el
    desplazamiento no debe usarse.
    """
    s = scans[(scans.molecula == molecule) & (scans.ventana_completa == True)]  # noqa: E712
    rows = []
    for (_, _, z), g in s.groupby(["offset_x_A", "offset_y_A", "z_setpoint_A"]):
        g = g.sort_values("scan")
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            x0, x1 = int(max(a.win_x0_px, b.win_x0_px)), int(min(a.win_x1_px, b.win_x1_px))
            y0, y1 = int(max(a.win_y0_px, b.win_y0_px)), int(min(a.win_y1_px, b.win_y1_px))
            if x1 - x0 < min_overlap_px or y1 - y0 < min_overlap_px:
                continue
            ims = [read_gxsm(Path(raw_root) / molecule / (f"{q.raiz}-Xp-McBSP-Freq.nc" if isinstance(getattr(q, "raiz", None), str) else f"Cu111-Ar5x-{int(q.scan)}-Xp-McBSP-Freq.nc")) for q in (a, b)]
            ca, cb = (im.data[y0:y1 + 1, x0:x1 + 1] for im in ims)
            pa, pb = (ndi.gaussian_filter(c - np.median(c), smooth_px) for c in (ca, cb))
            (dy, dx), _, _ = phase_cross_correlation(pa, pb, upsample_factor=upsample, normalization=None)
            m = int(np.ceil(max(abs(dy), abs(dx)))) + 1
            reg = ndi.shift(cb, (dy, dx), order=1, mode="nearest")
            ncc = _ncc(ca[m:-m, m:-m], reg[m:-m, m:-m]) if 2 * m < min(ca.shape) - 20 else np.nan
            px = ims[0].meta["dx_A"]
            dt = (ims[1].meta["t_start_unix"] - ims[0].meta["t_start_unix"]) / 3600
            rows.append({"molecula": molecule, "z_A": z, "scan_a": int(a.scan), "scan_b": int(b.scan), "dt_h": dt,
                         "shift_fila_px": dy, "shift_col_px": dx, "deriva_A": float(np.hypot(dx, dy) * px),
                         "ncc": ncc, "fiable": bool(ncc >= min_ncc), "df_max_a_Hz": float(ca.max()),
                         "df_max_b_Hz": float(cb.max())})
    return pd.DataFrame(rows)


def border_mask(shape, frac: float) -> np.ndarray:
    ny, nx = shape
    by, bx = max(2, int(round(frac * ny))), max(2, int(round(frac * nx)))
    m = np.ones(shape, bool)
    m[by:-by, bx:-bx] = False
    return m


def noise_estimate(img: np.ndarray, mask: np.ndarray, axis: int = 0) -> float:
    """Ruido por píxel: desviación robusta (MAD) de las diferencias entre vecinos a lo largo de `axis`, /√2.

    axis=0 (por defecto): entre líneas de barrido, donde los píxeles no están correlacionados. Es la
    estimación que se usa. axis=1: a lo largo de la línea (eje rápido); ahí el filtro de la PLL correlaciona
    los píxeles vecinos y el resultado subestima el ruido entre 2 y 6 veces en estos datos (revisión del
    2026-12-15). Supone ruido blanco entre líneas; no incluye deriva lenta de nivel.
    """
    d = np.diff(img, axis=axis)
    m = (mask[1:] & mask[:-1]) if axis == 0 else (mask[:, 1:] & mask[:, :-1])
    d = d[m]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def align_stack(df: np.ndarray, upsample: int = 10, smooth_px: float = 2.0):
    """Registro corte a corte por correlación de fase, acumulado desde el corte más cercano. EXPLORATORIO.

    Advertencia: no está validado. El contraste cambia con la altura y no se sabe cuánto error añade eso al
    desplazamiento estimado. Acumula 0,7 Å en M1 y 5,7 Å en M5, del mismo orden que la deriva medida con
    barridos repetidos (`drift_from_repeats`), así que tampoco puede descartarse.
    Devuelve (pila registrada, desplazamientos (nz, 2) en píxeles).
    """
    nz = df.shape[0]
    shifts = np.zeros((nz, 2))
    prep = [ndi.gaussian_filter(s - np.median(s), smooth_px) for s in df]
    for i in range(1, nz):
        step, _, _ = phase_cross_correlation(prep[i - 1], prep[i], upsample_factor=upsample, normalization=None)
        shifts[i] = shifts[i - 1] + step
    aligned = np.stack([ndi.shift(s, sh, order=1, mode="nearest") for s, sh in zip(df, shifts)])
    return aligned, shifts


def build_stack(scans: pd.DataFrame, molecule: str, raw_root: str | Path, cfg: dict) -> Stack:
    """Lee, recorta, ordena y alinea la pila de una molécula. `cfg` = contenido de configs/pilas.yaml."""
    sel, alg, rui = cfg["seleccion"], cfg["alineamiento"], cfg["ruido"]
    use, bg, box = select_scans(scans, molecule, sel["area_min_frac"], sel["salto_fondo_A"], sel["ventana_min_A"],
                                sel["tiempo_min_rel"], cfg["moleculas"][molecule].get("excluir_scans", ()))
    m = sel["margen_px"]
    ys = slice(box["win_y0_px"] + m, box["win_y1_px"] + 1 - m)
    xs = slice(box["win_x0_px"] + m, box["win_x1_px"] + 1 - m)
    base = Path(raw_root) / molecule

    raiz = dict(zip(use.scan, use.raiz)) if "raiz" in use else {}

    def name(scan: int, channel: str) -> str:
        return f"{raiz[scan]}-{channel}.nc" if isinstance(raiz.get(scan), str) else f"Cu111-Ar5x-{scan}-{channel}.nc"

    def crop(scan: int, channel: str):
        return read_gxsm(base / name(scan, channel))

    first = crop(int(use.scan.iloc[0]), "Xp-McBSP-Freq")
    df = np.stack([crop(int(s), "Xp-McBSP-Freq").data[ys, xs] for s in use.scan])
    has_i = all((base / name(int(s), "Xp-MixmIn-0mITunnel")).exists() for s in use.scan)
    cur = np.stack([crop(int(s), "Xp-MixmIn-0mITunnel").data[ys, xs] for s in use.scan]) if has_i else None
    aligned, shifts = align_stack(df, alg["upsample"], alg["suavizado_px"])
    bm = border_mask(df.shape[1:], rui["borde_frac"])
    meta = {"bbox_px": box, "margen_px": m, "n_cortes": int(len(use)),
            "fondo": [{"scan": int(r.scan), "z_A": float(r.z_setpoint_A)} for r in bg.itertuples()],
            "aviso_z": "Z es la consigna del piezo: offset desconocido y deriva vertical de décimas de Å "
                       "durante la pila (barridos repetidos a igual consigna dan contraste distinto)",
            "bias_V": float(use.bias_V.iloc[0]), "f0_center_Hz": float(use.f0_center_Hz.iloc[0]),
            "amplitude_setpoint_rawunits": float(use.amplitude_setpoint_rawunits.iloc[0]),
            "offset_xy_A": [float(use.offset_x_A.iloc[0]), float(use.offset_y_A.iloc[0])]}
    return Stack(molecule=molecule, z_A=use.z_setpoint_A.to_numpy(float), df_Hz=df, df_aligned_Hz=aligned,
                 current=cur, shift_px=shifts, noise_Hz=np.array([noise_estimate(s, bm, 0) for s in df]),
                 noise_fast_Hz=np.array([noise_estimate(s, bm, 1) for s in df]),
                 offset_Hz=np.array([np.median(s[bm]) for s in df]), scans=use.scan.to_numpy(int),
                 dx_A=float(first.meta["dx_A"]), meta=meta)
