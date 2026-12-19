"""Corrected theory libraries for Layers C and D of the transfer study (protocol Sections 9, 10 and 14, A6-A8).

A correction learned on the kappa = 1 total at one parameter point is applied to all 86 library members: every row
at nu >= 0 is pushed along the energy map (A_f and A_c separately, source axis +-250 meV, stored on +-110 meV) and
relabelled to the filling given by the inverse reset-timing warp; rows at nu < 0 receive the particle-hole image of
the same correction. Applying one map to both orbitals and to all members is an assumption that these layers add.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import transfer_common as tc
from chreal.library import Library, add_qmc
from chreal.realfit import CONFIG

WSRC, WLIB = 250.0, 110.0
ARMS = {"registered": CONFIG["r_cf"], "r0": (0.0,), "r03": (0.3,), "r1": (1.0,)}     # tip weight of the c orbital


def load_fits(path=None):
    """All-observed fits of the confirmatory run: {learning temperature: {method: parameters}}."""
    z = json.loads(Path(path or tc.OUT / "confirm.json").read_text())
    return {float(d["learn_T"]): {m: list(d["fitted"][m]["x"]) for m in d["fitted"]} for d in z["deploy"]}


def library_specs(fits):
    """name -> (method, parameters) of every library used in Layers C and D. None = the official library, untouched."""
    specs = {"original": None, "identity": ("C1", [1.0])}             # identity: the same code path with a null map
    for T in (46.4, 11.6):
        for m in ("C1", "C2", "C3"):
            specs[f"{m}@{T}"] = (m, fits[T][m])
    return specs


def correct_item(it, w, method, x):
    """(nu, A_f, A_c) of one library member after the correction (w symmetric about zero)."""
    kind, pe, q = tc.unpack(method, x)
    Tw = tc.energy_map(w, kind, pe)
    nu = np.asarray(it["nu"], float)
    pos = nu >= -1e-9
    out = []
    for key in ("Af", "Ac"):
        A = np.asarray(it[key], float)
        B = np.empty_like(A)
        B[pos] = tc.pushforward(A[pos], w, Tw)
        if (~pos).any():                                            # particle-hole image: mirror, correct, mirror back
            B[~pos] = tc.pushforward(A[~pos][:, ::-1], w, Tw)[:, ::-1]
        out.append(B)
    nu_new = np.where(pos, 1.0, -1.0) * tc.unwarp(np.abs(nu), q)
    assert np.all(np.diff(nu_new) > 0), "the relabelled fillings must stay ordered"
    return nu_new, out[0], out[1]


def corrected_library(spec=None):
    """The 86-member library with a correction applied (spec = (method, parameters)) or untouched (spec = None)."""
    if spec is None:
        return Library(wcrop=WLIB)
    lib = Library(wcrop=WSRC)
    w = lib.w
    assert np.allclose(w, -w[::-1]), "the energy axis must be symmetric"
    sel = np.abs(w) <= WLIB + 1e-9
    for it in lib.items:
        nu, Af, Ac = correct_item(it, w, *spec)
        it["nu"], it["Af"], it["Ac"] = nu, np.ascontiguousarray(Af[:, sel]), np.ascontiguousarray(Ac[:, sel])
    lib.w = w[sel]; lib.w0 = float(lib.w[0]); lib.wcrop = WLIB
    return lib


def reference_truths():
    """Reference-only library with the two truths of Layer C: the 11.6 K CT-QMC total and the matched IPT at 11.6 K."""
    ref = Library(names=[])
    k_q = add_qmc(ref)                                              # sorted loader; A_f = total, A_c = 0
    ipt = tc.load_ipt(11.6)
    k_i = ref.add("ipt_matched_T11.6", ipt["nu"], ipt["w"], ipt["Af"], ipt["Ac"], kind="ipt-offgrid", theta=1.05, eps=6.0, w0w1=0.8)
    return ref, k_q, k_i
