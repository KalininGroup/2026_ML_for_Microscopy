# -*- coding: utf-8 -*-
"""v5: la v2 con una emision distinta.

La v2 supone  D(k) = D_anchor / k  y le suma un termino constante `off`:
    var(k) = 2 * D_anchor * dt * s * e / k  +  off

Midiendo el MSD sobre tramos de numero de enlaces VERDADERO constante (examples_bonds),
k * D(k) no es constante: sube un 14-23 % de k = 1 a k = 6. Una friccion constante en serie,
    1 / D(k) = k / D_anchor + c
ajusta esos puntos al 0,4-3,0 %. Esta version usa esa ley:
    var(k) = 2 * dt * s * e / (k / D_anchor + c)

Son los MISMOS cinco parametros que la v2 (aqui `off` hace de c), asi que el resto del
ajuste -- paso E, paso M, SQUAREM -- no cambia, y las verosimilitudes de las dos versiones
son directamente comparables.
"""
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
for _p in (AQUI.parent / "v2", AQUI.parent / "v2_hmm", AQUI.parent):
    if (_p / "hmm_v2.py").exists():
        sys.path.insert(0, str(_p))
        break
import hmm_v2 as M  # noqa: E402

_ORIG = dict(varianza=M.varianza, arranque=M.arranque)


def varianza_serie(N, th, dt, saltos):
    """(S, Q, N): varianza del paso de s fotogramas con 1/D(k) = k/D_anchor + c."""
    ks = np.arange(1, N + 1, dtype=float)
    inv_D = ks[None, None, :] / th["D_anchor"] + th["off"]          # th["off"] es c
    return (2 * dt * np.asarray(saltos, float)[:, None, None]
            * M.ESC[None, :, None] / inv_D)


def arranque_serie(d, N, dt, previo):
    """El arranque de la v2, reinterpretado para la ley en serie.

    La v2 arranca con un D_anchor que es, en la practica, el D aparente con un enlace.
    Si queremos que la ley en serie de ese mismo D(1) de partida, basta con
    D_anchor <- 1,25 * D(1)  y  c <- 0,2 / D(1), que ademas cae donde lo situa la medida
    directa (c = 0,36 a 0,46).
    """
    th, pi, con_previo = _ORIG["arranque"](d, N, dt, previo)
    d1 = max(th["D_anchor"], 1e-3)
    th = dict(th, D_anchor=1.25 * d1, off=0.2 / d1)
    return th, pi, con_previo


def activar(modo):
    """modo 'serie' instala la ley nueva; 'v2' devuelve el comportamiento original."""
    if modo == "serie":
        M.varianza, M.arranque = varianza_serie, arranque_serie
    elif modo == "v2":
        M.varianza, M.arranque = _ORIG["varianza"], _ORIG["arranque"]
    else:
        raise ValueError(modo)


def procesar(ruta, N, dt, n_frames, salida, previo=None, movie_id=None, modo="serie", **kw):
    activar(modo)                                  # idempotente: vale en cada subproceso
    return M.procesar(ruta, N, dt, n_frames, salida, previo, movie_id, **kw)


def D_de_k(th, N):
    """La curva D(k) que implica un ajuste, para comparar con la medida directa."""
    ks = np.arange(1, N + 1, dtype=float)
    return 1.0 / (ks / th["D_anchor"] + th["off"])
