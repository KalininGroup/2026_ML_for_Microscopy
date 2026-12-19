"""Reading of GXSM point spectra (`.vpdata`, "Vector Probe"): curves against Z at one point of the image.

Format checked on the dataset files: header of `#` lines, channel table with its scale factor, list of sections
(`# S[i]`) and a tab-separated data table whose name line starts with `#C Index`. Values are already in physical units.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class VPCurve:
    path: Path
    data: pd.DataFrame            # una fila por punto; columnas con unidad en el nombre, p. ej. "McBSP Freq (Hz)"
    meta: dict = field(default_factory=dict)


def read_vpdata(path: str | Path) -> VPCurve:
    path = Path(path)
    lines = path.read_text(errors="ignore").split("\n")
    meta = {}
    for l in lines[:60]:
        if m := re.search(r"date=(.+)$", l):
            meta["fecha"] = m.group(1).strip()
        if m := re.search(r"X0=(\S+) Ang\s+Y0=(\S+) Ang", l):
            meta["offset_x_A"], meta["offset_y_A"] = float(m.group(1)), float(m.group(2))
        if m := re.search(r"DSP-XSpos=(-?\d+) DSP-YSpos=(-?\d+)", l):
            meta["col_px"], meta["fila_px"] = int(m.group(1)), int(m.group(2))     # píxel dentro del marco de barrido
        if m := re.search(r"Bias=(\S+) V, Current=(\S+) nA", l):
            meta["bias_V"], meta["current_setpoint_nA"] = float(m.group(1)), float(m.group(2))
        if m := re.search(r"Probe Data Number\s+:: N=(\d+)", l):
            meta["n_declarado"] = int(m.group(1))
    head = next(i for i, l in enumerate(lines) if l.startswith("#C Index"))
    names = [c.strip().strip('"') for c in lines[head][3:].split("\t")]
    seen, cols = {}, []
    for c in names:                                   # nombres repetidos (Zmon, Time): se numeran
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c} [{seen[c]}]")
    rows = [l.split("\t") for l in lines[head + 1:] if l and not l.startswith("#")]
    arr = np.array([r[:len(cols)] for r in rows if len(r) >= len(cols)], float)
    m = re.match(r".*-(\d+)-VP(\d+)-VP\.vpdata$", path.name)
    if m:
        meta["scan"], meta["vp"] = int(m.group(1)), int(m.group(2))
    return VPCurve(path=path, data=pd.DataFrame(arr, columns=cols), meta=meta)
