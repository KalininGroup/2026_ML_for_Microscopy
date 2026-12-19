"""Builds the Δf(x, y, z) stacks and the map of the Δf(z) minimum for the molecules in configs/pilas.yaml.

Usage: python scripts/p1_construir_pilas.py [configs/pilas.yaml]
Reads data/raw (read-only) and results/tables/inventario_barridos.csv; writes data/processed/pilas/,
data/processed/descriptores/ and results/tables/p1_pilas_resumen.csv.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct.features import zmin_map  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.preprocess import build_stack, drift_from_repeats  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/pilas.yaml"
cfg = yaml.safe_load(open(cfg_path))
scans = pd.read_csv(ROOT / cfg["barridos_csv"])
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
rows, drifts = [], []
for mol, info in cfg["moleculas"].items():
    st = build_stack(scans, mol, ROOT / cfg["raw_root"], cfg)
    st.meta.update({"fig10": info["fig10"], "papel": info["papel"], "script": "scripts/p1_construir_pilas.py",
                    "config": str(cfg_path.relative_to(ROOT) if cfg_path.is_absolute() else cfg_path), "commit": commit})
    st.save(ROOT / cfg["salida_pilas"])
    zc = cfg["zmin"]
    drifts.append(drift_from_repeats(scans, mol, ROOT / cfg["raw_root"], cfg["alineamiento"]["upsample"],
                                     cfg["alineamiento"]["suavizado_px"]))
    zm = zmin_map(st.df_Hz, st.z_A, st.noise_Hz, zc["suavizado_px"], zc["n_montecarlo"], cfg["semilla"])
    # Sensibilidad a la deriva: mismo cálculo sobre la pila registrada corte a corte (exploratoria)
    za = zmin_map(st.df_aligned_Hz, st.z_A, 0.0, zc["suavizado_px"], 0, cfg["semilla"])
    mol_mask = molecule_mask_stack(st.df_Hz)               # las estadísticas de z* se dan solo sobre la molécula
    both = zm.valid & za.valid & mol_mask
    on = zm.valid & mol_mask
    out = ROOT / cfg["salida_descriptores"]; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{mol}_zmin.npz", z_star_A=zm.z_star_A, df_min_Hz=zm.df_min_Hz, valid=zm.valid,
                        sigma_z_A=zm.sigma_z_A, z_star_registrada_A=za.z_star_A, molecula=mol_mask)
    (out / f"{mol}_zmin.json").write_text(json.dumps(
        {"molecule": mol, "parametros": zc, "semilla": cfg["semilla"], "script": "scripts/p1_construir_pilas.py",
         "commit": commit, "units": {"z_star": "Å (Z del piezo, offset desconocido)", "df_min": "Hz"}}, indent=1,
        ensure_ascii=False))
    rows.append({"molecula": mol, "fig10": info["fig10"], "papel": info["papel"], "n_cortes": len(st.z_A),
                 "z_min_A": st.z_A.min(), "z_max_A": st.z_A.max(), "paso_z_mediana_A": np.median(np.diff(st.z_A)),
                 "ny": st.shape[1], "nx": st.shape[2], "ancho_A": st.shape[2] * st.dx_A, "alto_A": st.shape[1] * st.dx_A,
                 "ruido_Hz_mediana": np.median(st.noise_Hz), "ruido_Hz_min": st.noise_Hz.min(),
                 "ruido_Hz_max": st.noise_Hz.max(), "ruido_eje_rapido_Hz_mediana": np.median(st.noise_fast_Hz),
                 "sustrato_Hz_min": st.offset_Hz.min(), "sustrato_Hz_max": st.offset_Hz.max(),
                 "deriva_fiable_max_A": drifts[-1][drifts[-1].fiable].deriva_A.max() if len(drifts[-1]) else np.nan,
                 "n_pares_repetidos": len(drifts[-1]), "n_pares_fiables": int(drifts[-1].fiable.sum()) if len(drifts[-1]) else 0,
                 "registro_acumulado_A": float(np.hypot(*st.shift_px[-1]) * st.dx_A),
                 "n_fondo": len(st.meta["fondo"]), "con_corriente": st.current is not None,
                 "frac_molecula": mol_mask.mean(), "zmin_frac_valida_en_molecula": on.sum() / mol_mask.sum(),
                 "zmin_dif_registro_mediana_A": np.median(np.abs(zm.z_star_A - za.z_star_A)[both]),
                 "zmin_dif_registro_p95_A": np.percentile(np.abs(zm.z_star_A - za.z_star_A)[both], 95), "zmin_sigma_mediana_A": np.median(zm.sigma_z_A[on]),
                 "z_star_p05_A": np.percentile(zm.z_star_A[on], 5), "z_star_p95_A": np.percentile(zm.z_star_A[on], 95),
                 "scans": " ".join(map(str, st.scans))})
    print(mol, "cortes", len(st.z_A), "forma", st.shape, flush=True)
pd.concat(drifts).to_csv(ROOT / cfg["deriva_csv"], index=False, float_format="%.4g")
df = pd.DataFrame(rows)
df.to_csv(ROOT / cfg["resumen_csv"], index=False, float_format="%.5g")
print(df.T.to_string())
