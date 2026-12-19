"""Simulated Δf on a fine grid of amplitudes, from the forces already computed.

Usage: python -u scripts/p8_amplitudes_finas.py
Does not repeat the tip relaxation: `ppafm-plot-results` turns the saved forces (OutFz) into Δf for each amplitude.
Writes df_k<k>_q<q>_A<a>.npz in `<variantes>/<variant>/<face>/fino/`.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from ppafm import io as pio

ROOT = Path(__file__).parents[1]
cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
C, P = cfg["calibracion_curvas"], cfg["ppafm"]
BASE = ROOT / cfg["variantes"]["salida"] / C["variante"]
BIN = Path.home() / "miniconda3/envs/afm/bin"
env = dict(os.environ, OMP_NUM_THREADS="2", PATH=f"{BIN}:{os.environ['PATH']}")
a = C["amplitudes_A"]
amps = np.linspace(a["min"], a["max"], a["n"])
for face in cfg["registro"]["caras"]:
    lo = np.load(BASE / face / f"df_A{P['amplitudes_A'][0]:.2f}.npz")["lo"]
    out = BASE / face / "fino"; out.mkdir(exist_ok=True)
    for k, q in C["puntas"]:
        wd = BASE / face if (k, q) == (P["klat_N_m"], P["charge"]) else BASE / f"{face}_desajuste"
        if all((out / f"df_k{k}_q{q}_A{amp:.2f}.npz").exists() for amp in amps):      # reanudable
            print(face, k, q, "ya estaba", flush=True); continue
        with open(wd / f"plot_fino_k{k}_q{q}.log", "w") as f:
            subprocess.run(["nice", "-n", "19", "ppafm-plot-results", "-k", str(k), "-q", str(q), "--arange", str(a["min"]),
                            str(a["max"]), str(a["n"]), "--df", "--save_df"], cwd=wd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        for amp in amps:
            F, lvec, _, _ = pio.loadXSFData(str(wd / f"Q{q:.2f}K{k:.2f}" / f"Amp{amp:.2f}" / "df.xsf"))
            df = np.transpose(F, (2, 1, 0))
            z = lvec[0][2] + np.arange(df.shape[0]) * P["paso_z_A"]
            np.savez_compressed(out / f"df_k{k}_q{q}_A{amp:.2f}.npz", df=df.astype(np.float32), z=z, lo=lo)
        print(face, k, q, "hecho", flush=True)
print("FIN")
