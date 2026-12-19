"""Planted faults: each is one small, deliberate mistake in a repaired copy of the simulator.

They measure the referee itself: how many real mistakes it catches, which ones it misses, and whether it blames the wrong law.
The list, and the law each should break, was written before any of them was run. Four are meant to be missed: small, or of a kind
no law here looks at.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Fault:
    id: str
    what: str
    should_break: tuple      # empty: expected to be missed
    edits: tuple             # (file, old text, new text)


SIM, PHY, EXP, PRO = "js/sim.js", "js/physics.js", "js/export.js", "js/profile.js"
FAULTS = {f.id: f for f in (
    Fault("atoms-gain-weight", "atoms widened by heat or coarse pixels gain weight (as in the original)", ("heating", "composition_zoom"),
          ((PHY, "norm = (r2 / s2) * Math.sqrt(s2 / tot);", "norm = Math.sqrt(s2 / tot);"),)),
    Fault("heat-sharpens", "atoms get narrower when heated", ("heating",), ((PHY, "0.0064 * (u2r - 1)", "0.0064 * (1 - u2r)"),)),
    Fault("no-thermal-motion", "heating does nothing to the atoms", ("heating",), ((PHY, "0.0064 * (u2r - 1)", "0 * (u2r - 1)"),)),
    Fault("half-thermal-motion", "thermal motion grows half as fast as it should", (), ((PHY, "0.0064 * (u2r - 1)", "0.0032 * (u2r - 1)"),)),
    Fault("camera-2-percent", "the diffraction scale is wrong by 2 %", ("lattice_spacing",), ((SIM, "this.diffDisp = { arr: out, W, kPerPx };", "this.diffDisp = { arr: out, W, kPerPx: kPerPx * 1.02 };"),)),
    Fault("camera-half-percent", "the diffraction scale is wrong by 0.5 %", (), ((SIM, "this.diffDisp = { arr: out, W, kPerPx };", "this.diffDisp = { arr: out, W, kPerPx: kPerPx * 1.005 };"),)),
    Fault("no-relativity", "the electron wavelength ignores relativity", ("thon_rings",), ((PHY, "return 12.2643 / Math.sqrt(V * (1 + 0.978476e-6 * V));", "return 12.2643 / Math.sqrt(V);"),)),
    Fault("defocus-scale", "the lens defocuses 15 % more than the knob says", ("thon_rings",), ((SIM, "(this.S.mis?.df ?? 0)) * 10; }", "(this.S.mis?.df ?? 0)) * 11.5; }"),)),
    Fault("cs-doubled", "spherical aberration counts twice", ("thon_rings",), ((PHY, "const th = Math.sqrt(t2), ph = Math.atan2(ky, kx);", "const th = Math.sqrt(t2), ph = Math.atan2(ky, kx); C3 *= 2;"),)),
    Fault("no-envelope", "energy spread does not limit TEM images", ("info_limit",), ((SIM, "const Et = Math.exp(-0.5 * Math.PI * Math.PI * lam * lam * D * D * k2 * k2);", "const Et = 1;"),)),
    Fault("width-mixup", "energy spread: full width used as if it were the standard deviation", ("info_limit",), ((PRO, "sE = pr.dE / 2.355 / E", "sE = pr.dE / E"),)),
    Fault("probe-ignores-spread", "energy spread does not blur the scanning probe (as in the original)", ("probe_blur",), ((SIM, "df + (q / 2) * D, Cs, ab)", "df, Cs, ab)"),)),
    Fault("too-quiet", "the detector records ten times too many electrons", ("shot_noise",), ((EXP, "S.dose * sim.tem.dx ** 2 *", "10 * S.dose * sim.tem.dx ** 2 *"),)),
    Fault("same-noise-always", "noise is that of 400 electrons per square angstrom at every dose", ("shot_noise",), ((EXP, "S.dose * sim.tem.dx ** 2 *", "400 * sim.tem.dx ** 2 *"),)),
    Fault("damage-only-when-imaging", "the beam damages graphene only in TEM and STEM (as in the original)", ("damage_any_mode",), ((SIM, "if (['ltem', 'lstem', 'tomo', 'ed3d', 'spa'].includes(S.mode)) return;", "if (!['tem', 'stem'].includes(S.mode)) return;"),)),
    Fault("low-threshold", "carbon atoms need half the energy to leave graphene", ("damage_threshold",), ((PHY, "export function knockOnBarn(kV, Ed = 21.14)", "export function knockOnBarn(kV, Ed = 10.57)"),)),
    Fault("damage-too-steep", "damage rises too fast from 200 to 300 kV (as in the original)", ("damage_voltage",), ((SIM, "const relP = P.knockOnBarn(S.kV) / P.knockOnBarn(200),", "const relP = Math.pow(Math.max(0, (S.kV - 86) / 114), 1.5),"),)),
    Fault("radiolysis-no-voltage", "beam-sensitive crystals survive the same dose at every voltage", ("radiolysis_voltage",), ((SIM, "Math.pow(P.betaOf(this.S.kV) / P.betaOf(300), 2)", "1"),)),
    Fault("radiolysis-weak", "the critical dose follows the speed of the electrons, not its square", ("radiolysis_voltage",), ((SIM, "Math.pow(P.betaOf(this.S.kV) / P.betaOf(300), 2)", "Math.pow(P.betaOf(this.S.kV) / P.betaOf(300), 1)"),)),
    Fault("auto-contrast", "each dark-field image is scaled to its own maximum (as in the original)", ("haadf_thickness",), ((SIM, "const mh = 1e4, ml = 1e4;", "let mh = 1e-9, ml = 1e-9; for (let i = 0; i < n * n; i++) { mh = Math.max(mh, maps.zHi[i]); ml = Math.max(ml, maps.zLo[i]); }"),)),
    Fault("thickness-root", "dark-field signal grows as the fourth root of thickness", ("haadf_thickness",), ((PHY, "zExp = spec.zExp ?? 0.85;", "zExp = spec.zExp ?? 0.25;"),)),
    Fault("z-linear", "dark-field signal grows as Z instead of Z^1.7", ("z_contrast",), ((PHY, "VP.push(Math.pow(Z, 0.75)); ZH.push(Math.pow(Z, 1.7));", "VP.push(Math.pow(Z, 0.75)); ZH.push(Math.pow(Z, 1.0));"), (PHY, "export const ZH = EL.map((e) => Math.pow(e.Z, 1.7));", "export const ZH = EL.map((e) => Math.pow(e.Z, 1.0));"))),
    Fault("z-slightly-steep", "dark-field signal grows as Z^1.85 instead of Z^1.7", (), ((PHY, "VP.push(Math.pow(Z, 0.75)); ZH.push(Math.pow(Z, 1.7));", "VP.push(Math.pow(Z, 0.75)); ZH.push(Math.pow(Z, 1.85));"), (PHY, "export const ZH = EL.map((e) => Math.pow(e.Z, 1.7));", "export const ZH = EL.map((e) => Math.pow(e.Z, 1.85));"))),
    Fault("long-mean-free-path", "electrons lose energy 1.6 times too rarely", ("eels_thickness",), ((PHY, "return (106 * F * kV)", "return (170 * F * kV)"),)),
    Fault("oxygen-double", "X-rays from oxygen count double at every zoom", (), ((SIM, "compSym[e.sym] = (compSym[e.sym] || 0) + si.comp[e.key];", "compSym[e.sym] = (compSym[e.sym] || 0) + si.comp[e.key] * (e.sym === 'O' ? 2 : 1);"),)),
)}
