"""Fourteen laws of physics as executable checks.

Every law gives one number: what the twin did, divided by what physics says it should do (or the number named in `quantity`).
The allowed band of each law was written here before the law was first run, with the reason beside it. An agent can choose
where to test a law, inside the range where the law is valid. It cannot change a band, a formula or a verdict.
"""
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from . import physics as P
from . import measure as M

CAMERA = {80: 620, 200: 1000, 300: 1270}          # camera length (mm) that puts the same spots on the detector at each voltage


@dataclass(frozen=True)
class Law:
    id: str
    statement: str
    quantity: str
    band: tuple
    why_band: str
    cites: tuple
    scope: dict
    panel: tuple
    run: Callable = field(repr=False)


def start(tem, **settings):
    """The same starting point for every experiment, so no experiment depends on the one before it."""
    tem.set_profile(tem._start_profile)
    tem.set(mode="tem", specimen="au", kV=200, corrector=True, holder="room", realistic=False, dose=400, defocus_nm=0,
            thickness_nm=40, tilt_x_deg=0, tilt_y_deg=0)
    tem.fresh_specimen()
    if settings:
        tem.set(**settings)


# ---------------------------------------------------------------------------------------------------- crystals and heat
def run_heating(tem, specimen, thickness_nm, kV, T_hot):
    start(tem, mode="diff", specimen=specimen, kV=kV, thickness_nm=thickness_nm, camera_length_mm=CAMERA[kV], holder="heat", temperature_K=293)
    tem.step(40)
    a = tem.acquire()
    cold, k, T0 = a["pattern"], a.calibration["k_per_px_invA"], tem.state()["temperature_K"]
    tem.set(temperature_K=T_hot)
    tem.step(40)
    hot, T1 = tem.acquire()["pattern"], tem.state()["temperature_K"]
    s = M.find_spots(cold, k, 0.20, 0.62)
    Ic = np.array([M.spot_sum(cold, i, j) for i, j, _ in s])
    Ih = np.array([M.spot_sum(hot, i, j) for i, j, _ in s])
    g = np.array([q[2] for q in s])
    ok = Ic > 1e-3 * Ic.max()
    Ic, Ih, g = Ic[ok], Ih[ok], g[ok]
    R, E = Ih.sum() / Ic.sum(), (Ic * P.debye_waller(g, T0, T1)).sum() / Ic.sum()
    jack = np.array([np.delete(Ih, i).sum() / np.delete(Ic, i).sum() for i in range(len(g))])
    err = 2 * np.sqrt((len(g) - 1) / len(g) * ((jack - jack.mean()) ** 2).sum()) + 0.005
    return dict(value=(1 - R) / (1 - E), err=err / (1 - E), measured=f"{len(g)} inner spots x{R:.3f} on heating {T0:.0f} to {T1:.0f} K",
                expected=f"x{E:.3f} (single scattering)")


def run_spacing(tem, specimen, kV):
    known = {"sto": [np.hypot(h, l) / 3.905 for h, l in ((1, 0), (1, 1), (2, 0), (2, 1), (2, 2))], "si": [1 / 3.1356, 1 / 1.9201, 1 / 1.6375, 1 / 1.3578]}[specimen]
    start(tem, mode="diff", specimen=specimen, kV=kV, camera_length_mm=CAMERA[kV])
    a = tem.acquire()
    p, k = a["pattern"], a.calibration["k_per_px_invA"]
    c = p.shape[0] / 2 - 0.5
    s = M.find_spots(p, k, 0.24, 0.76, n_max=16)
    g = np.array([np.hypot(*(np.array(M.spot_centre(p, i, j)) - c)) * k for i, j, _ in s])
    ref = np.array([min(known, key=lambda q: abs(q - x)) for x in g])
    r = (ref / g)[np.abs(ref / g - 1) < 0.06]
    return dict(value=r.mean(), err=2 * r.std(ddof=1) / np.sqrt(len(r)), measured=f"spacing / known spacing = {r.mean():.4f} ({len(r)} spots)",
                expected="1.000 (a = 3.905 A)" if specimen == "sto" else "1.000 (a = 5.431 A)")


# ---------------------------------------------------------------------------------------------------- electrons and noise
def run_noise(tem, mode, specimen, dose):
    start(tem, mode=mode, specimen=specimen, fov_nm=10, realistic=True, dose=dose, defocus_nm=-60)
    if mode == "stem":
        tem.set(detector="bf")
    a = tem.acquire()
    N = dose * a.calibration["pixel_A"] ** 2
    x = M.repeat_noise(a["image"], tem.acquire()["image"])
    return dict(value=x * np.sqrt(N), err=0.02 * max(x * np.sqrt(N), 0.05), measured=f"noise {100 * x:.2f} % of the mean at {dose:g} e/A2 ({N:.1f} electrons per pixel)",
                expected=f"{100 / np.sqrt(N):.1f} % for a perfect detector, more for a real one")


# ---------------------------------------------------------------------------------------------------- beam damage
def _graphene_loss(tem, mode, kV, dose, exposure, repeats=1, fov=6):
    """Atoms in view and atoms lost. exposure = dose setting x seconds, so a higher dose setting only makes the run shorter."""
    n0 = n1 = 0
    for _ in range(repeats):
        start(tem, mode="tem", specimen="gr", kV=kV, fov_nm=fov, dose=dose)
        tem.fresh_specimen()
        tem.set(mode=mode)
        a = tem.structure()["atoms_in_view"]
        tem.step(max(1, int(round(exposure / dose * 20))))
        n0 += a
        n1 += tem.structure()["atoms_in_view"]
    return n0, n0 - n1


def run_damage_mode(tem, mode, kV, dose):
    (a, x), (b, y) = _graphene_loss(tem, "tem", kV, dose, 40000), _graphene_loss(tem, mode, kV, dose, 40000)
    r = (y / b) / (x / a)
    return dict(value=r, err=max(2 * r * np.sqrt(1 / max(x, 1) + 1 / max(y, 1)), 3 / max(x, 1)),
                measured=f"{mode}: {100 * y / b:.1f} % of graphene atoms lost", expected=f"{100 * x / a:.1f} %, as in TEM mode with the same beam")


def run_damage_low(tem, mode, dose):
    (a, x), (b, y) = _graphene_loss(tem, mode, 200, dose, 40000), _graphene_loss(tem, mode, 80, dose, 40000)
    r = (y / b) / (x / a)
    return dict(value=r, err=3 / max(x, 1) if y == 0 else 2 * r * np.sqrt(1 / x + 1 / y), measured=f"80 kV: {y} atoms lost; 200 kV: {x} atoms lost",
                expected="none at 80 kV: below the knock-on threshold")


def run_damage_kV(tem, mode, dose):
    r, n = {}, {}
    for kV in (200, 300):
        a, x = _graphene_loss(tem, mode, kV, dose, 4000, repeats=24, fov=8)
        r[kV], n[kV] = -np.log(1 - x / a), x
    q, e = r[300] / r[200], P.knock_on_barn(300) / P.knock_on_barn(200)
    return dict(value=q / e, err=2 * q / e * np.sqrt(1 / n[200] + 1 / n[300]), measured=f"damage rate at 300 kV = {q:.2f} x the rate at 200 kV ({n[300]} and {n[200]} atoms)",
                expected=f"{e:.2f} x (McKinley-Feshbach: {P.knock_on_barn(300):.1f} and {P.knock_on_barn(200):.1f} barn)")


def run_radiolysis(tem, dose):
    half, q = {}, max(1, int(round(2 / dose)))          # one sample every 0.1 e/A2
    for kV in (300, 80):
        start(tem, mode="diff", specimen="mof", kV=kV, camera_length_mm=4000 if kV == 300 else 1890, dose=dose)
        tem.fresh_specimen()
        a = tem.acquire(steps=1)
        k, first = a.calibration["k_per_px_invA"], a["pattern"]
        s = M.find_spots(first, k, 0.10, 0.22, n_max=16)
        I = lambda p: sum(M.spot_sum(p, i, j, 4) for i, j, _ in s)
        t, y, I0 = [0.0], [1.0], I(first)
        while y[-1] > 0.35 and len(t) < 200:
            y.append(I(tem.acquire(steps=q)["pattern"]) / I0)
            t.append(t[-1] + q)
        half[kV] = float(np.interp(0.5, y[::-1], t[::-1])) if y[-1] < 0.5 else np.nan
    r, e = half[80] / half[300], P.beta2(80) / P.beta2(300)
    return dict(value=r / e, err=q / half[80] * r / e, measured=f"spots fade to half after {r:.2f} x the 300 kV dose", expected=f"{e:.2f} x (stopping power, about 1 / v2)")


# ---------------------------------------------------------------------------------------------------- optics
def run_probe(tem, kV, convergence_mrad, Cc_mm, dE_eV):
    g = np.sqrt(2) / 3.905
    A, T = [], []
    for Cc, dE in ((tem._start_profile["Cc"], tem._start_profile["dE"]), (Cc_mm, dE_eV)):
        start(tem)
        tem.set_profile({**tem._start_profile, "Cc": Cc, "dE": dE})
        tem.set(mode="stem", specimen="sto", kV=kV, corrector=True, fov_nm=3, detector="haadf", convergence_mrad=convergence_mrad, defocus_nm=0)
        a = tem.acquire()
        A.append(np.sqrt(M.lattice_peaks(a["image"], a.calibration["pixel_A"], g, n=4)))
        T.append(P.lattice_contrast(P.probe(kV, convergence_mrad, 0, 0, P.focal_spread(kV, Cc, dE)), g))
    tem.set_profile(tem._start_profile)
    L, E = 1 - A[1] / A[0], 1 - T[1] / T[0]
    return dict(value=L / E, err=0.05 / E, measured=f"lattice contrast falls by {100 * L:.1f} %", expected=f"{100 * E:.0f} % (Cc {Cc_mm} mm, energy spread {dE_eV} eV)")


def run_info(tem, kV, dE_eV):
    lam, g = P.wavelength(kV), 1 / 2.13
    p0 = tem._start_profile
    I, D = [], []
    for dE in (p0["dE"], dE_eV):
        start(tem)
        tem.set_profile({**p0, "dE": dE})
        tem.set(mode="tem", specimen="gr", kV=kV, corrector=True, fov_nm=8, defocus_nm=-round(0.05 / (lam * g**2), 1))
        tem.aberrations(Cs_um=0)
        tem.fresh_specimen()
        a = tem.acquire(steps=1)
        I.append(M.lattice_peaks(a["image"], a.calibration["pixel_A"], g))
        D.append(P.focal_spread(kV, p0["Cc"], dE, p0["dVV"], p0["dII"]))
    tem.set_profile(p0)
    got = -np.log(I[1] / I[0]) / (np.pi**2 * lam**2 * g**4)
    e = D[1] ** 2 - D[0] ** 2
    return dict(value=got / e, err=0.05, measured=f"graphene fringes weaken as for a focal spread of {np.sqrt(max(got + D[0] ** 2, 0)):.0f} A", expected=f"{D[1]:.0f} A from Cc, energy spread and supplies")


def run_thon(tem, kV, defocus_nm, corrector):
    start(tem, mode="tem", specimen="au", kV=kV, corrector=corrector, fov_nm=20, defocus_nm=defocus_nm)
    a = tem.acquire()
    st = tem.state()
    Cs, knob = st["Cs_um"] * 1e4, st["defocus_nm"]     # the twin limits the range with the corrector off, so read the knob
    z, c = M.fit_defocus(a["image"], a.calibration["pixel_A"], P.wavelength(kV), Cs)
    return dict(value=z / (-10 * knob), err=10 / (-10 * knob), measured=f"rings fit {-z / 10:.1f} nm (match {c:.2f})", expected=f"{knob:g} nm, the knob's reading")


# ---------------------------------------------------------------------------------------------------- signals
def run_haadf(tem, t1_nm, t2_nm):
    v = []
    for t in (t1_nm, t2_nm):
        start(tem, mode="stem", specimen="sto", kV=200, fov_nm=4, detector="haadf", thickness_nm=t, convergence_mrad=22)
        v.append(float(tem.acquire()["image"].mean()))
    r, e = v[1] / v[0], P.haadf_reference(t2_nm) / P.haadf_reference(t1_nm)
    return dict(value=r / e, err=0.03 * r / e, measured=f"x{r:.2f} brighter from {t1_nm:g} to {t2_nm:g} nm", expected=f"x{e:.2f} (full multislice)")


def run_zcontrast(tem, kV, convergence_mrad):
    """Groups of 16 well-separated atoms on a thin carbon support. Each element, and an empty group, visits each of five places
    in turn, so the uneven support under a group is measured there and subtracted."""
    Z = {"Si": 14, "Ge": 32, "Ag": 47, "Au": 79, "": 0}
    places, names = ((-21, -21), (21, -21), (0, 0), (-21, 21), (21, 21)), list(Z)
    v = np.zeros((5, 5))                                        # element, place
    for turn in range(5):
        here = {names[(i + turn) % 5]: i for i in range(5)}
        atoms = [(e, places[i][0] + 2.5 * p - 3.75, places[i][1] + 2.5 * q - 3.75) for e, i in here.items() if e for p in range(4) for q in range(4)]
        tem.set_profile(tem._start_profile)
        tem.load_xyz(f"{len(atoms)}\nsingle atoms\n" + "\n".join(f"{e} {x} {y} 0" for e, x, y in atoms))
        cx, cy = np.mean([a[1] for a in atoms]), np.mean([a[2] for a in atoms])     # the twin centres a structure on its mean
        tem.set(mode="stem", kV=kV, corrector=True, realistic=False, detector="haadf", fov_nm=8, thickness_nm=1, defocus_nm=0, convergence_mrad=convergence_mrad)
        tem.move(dx_nm=-cx / 10, dy_nm=-cy / 10)
        a = tem.acquire()
        im, px = np.array(a["image"], float), a.calibration["pixel_A"]
        n = im.shape[0]
        yy, xx = (np.mgrid[:n, :n] - (n - 1) / 2) * px
        for e, i in here.items():
            v[names.index(e), i] = im[np.maximum(abs(xx - places[i][0]), abs(yy - places[i][1])) < 7].sum() * px**2
    d = v[:4] - v[4]                                            # each element minus the empty group at the same place
    z = np.log([Z[e] for e in names[:4]])
    sd = v[4].std(ddof=1)                                       # how much the bare support varies from place to place

    def power(k):                                               # weighted fit: faint silicon counts for less than bright gold
        s = np.clip(d[:, k].mean(1), 1e-9, None)
        return np.polyfit(z, np.log(s), 1, w=s / sd)[0]
    m = power(list(range(5)))
    ms = [power([k for k in range(5) if k != i]) for i in range(5)]
    return dict(value=m, err=2 * np.sqrt(4 / 5 * ((np.array(ms) - np.mean(ms)) ** 2).sum()) + 0.02, measured=f"atoms of Si, Ge, Ag, Au: brightness ~ Z^{m:.2f}", expected="Z^1.6 to Z^2")


def si_fraction(fov_nm, n=1200):
    """O/Si atom ratio really in the field of TEM-view's Si/SiO2 specimen: its interface line and densities (js/physics.js, makeSilicon)."""
    q = (np.arange(n) + 0.5) / n * fov_nm * 10 - fov_nm * 5
    X, Y = np.meshgrid(q, q)
    b = 3 * np.sin(Y / 19) + 1.6 * np.sin(Y / 6.1 + 2) + np.where(np.sin(0.9 * Y) > 0.85, 1.5, 0)
    cry, ox = (X < b).mean(), (X > b + 0.8).mean()
    return 0.066 * 0.667 * ox / (8 / 5.431**3 * cry + 0.066 * 0.333 * ox)


def run_composition(tem, fov_nm):
    r = []
    for f in (fov_nm, 20):
        start(tem, mode="eds", specimen="si", fov_nm=f, dose=20000, thickness_nm=80)
        a = tem.acquire(steps=200)
        e = a.calibration["energy_keV_per_bin"]
        r.append(M.peak_counts(a["spectrum"], e, 0.525, 0.10) / M.peak_counts(a["spectrum"], e, 1.740, 0.12) / si_fraction(f))
    return dict(value=r[0] / r[1], err=0.03 * r[0] / r[1], measured=f"O/Si from X-rays is x{r[0] / r[1]:.2f} the true ratio in a {fov_nm:g} nm field", expected="x1.00, as in a 20 nm field")


def run_eels(tem, thickness_nm, kV):
    start(tem, mode="eels", specimen="si", kV=kV, thickness_nm=thickness_nm, fov_nm=4, eels_range="low")
    tem.move(dx_nm=-4)
    tem.set(eels_current_pA=5, eels_exposure_s=0.0005)
    a = tem.acquire(steps=60)
    c, s = a.calibration, np.array(a["spectrum"], float)
    E = c["energy_start_eV"] + (np.arange(len(s)) + 0.5) * c["energy_eV_per_channel"]
    t = np.log(s.sum() / s[np.abs(E) < 3].sum())
    e = thickness_nm / P.malis_mfp(kV, 14, c["collection_semi_angle_mrad"])
    tem.move(dx_nm=4)
    return dict(value=t / e, err=0.03 * t / e, measured=f"ln(total / zero loss) = {t:.3f}", expected=f"{e:.3f} (t / mean free path, Malis et al.)")


def c(text, url, query):
    return dict(text=text, url=url, valency_query=query)


SUSI = c("Susi et al., Nat. Commun. 7, 13040 (2016)", "https://pubmed.ncbi.nlm.nih.gov/27721420/", "isotope analysis in the transmission electron microscope graphene displacement threshold energy eV fitted from 12C and 13C displacement cross sections")
MEYER = c("Meyer et al., Phys. Rev. Lett. 108, 196102 (2012)", "https://arxiv.org/abs/1203.2372", "graphene knock-on displacement cross section measurement electron energy")
KV = [80, 200, 300]
LAWS = {l.id: l for l in (
    Law("heating", "Heating a thin crystal dims its main diffraction spots", "dimming / dimming expected", (0.3, 2.0),
        "Full multislice (abTEM) gives 0.4 to 1.0 times the simple law up to 3 nm; above that a real crystal can go either way, so the law is not applied there.",
        (c("Peng, J. Electron Microsc. 54, 199 (2005)", "https://pubmed.ncbi.nlm.nih.gov/16076864/", "Debye-Waller factors and absorptive scattering factors for electron diffraction, temperature dependence of Bragg intensities"),
         c("Gao and Peng, Acta Cryst. A 55, 926 (1999)", "https://pubmed.ncbi.nlm.nih.gov/10927302/", "Debye-Waller factors and absorptive scattering factors for electron diffraction, temperature dependence of Bragg intensities")),
        dict(specimen=["sto", "si"], thickness_nm=(1, 3), kV=KV, T_hot=(600, 1200)),
        (dict(specimen="sto", thickness_nm=2, kV=200, T_hot=1000), dict(specimen="sto", thickness_nm=3, kV=80, T_hot=1000), dict(specimen="si", thickness_nm=2, kV=300, T_hot=1000)), run_heating),
    Law("shot_noise", "Fewer electrons give a noisier image", "noise / noise of a perfect detector", (0.8, 2.5),
        "No detector beats Poisson counting (1.0, with 20 % slack); 2.5 allows a detector that catches one electron in six.",
        (c("Lee et al., Ultramicroscopy 145, 3 (2014)", "https://pubmed.ncbi.nlm.nih.gov/24566042/", "electron dose dependence of signal-to-noise ratio, atom contrast and resolution in transmission electron microscope images"),),
        dict(mode=["tem", "stem"], specimen=["au", "sto", "si"], dose=(1, 2000)),
        (dict(mode="tem", specimen="au", dose=20), dict(mode="tem", specimen="sto", dose=400), dict(mode="stem", specimen="sto", dose=100)), run_noise),
    Law("damage_any_mode", "The beam does the same damage whichever detector is in use", "loss / loss in TEM mode", (0.5, 2.0),
        "Same beam, same dose: equal within counting error. A factor of two is generous.", (MEYER,),
        dict(mode=["stem", "diff", "eds", "eels", "cbed", "oah"], kV=[200, 300], dose=(1000, 20000)),
        (dict(mode="stem", kV=200, dose=10000), dict(mode="diff", kV=200, dose=10000), dict(mode="eels", kV=300, dose=20000)), run_damage_mode),
    Law("damage_threshold", "An 80 kV beam cannot knock atoms out of perfect graphene", "loss at 80 kV / loss at 200 kV", (0.0, 0.05),
        "McKinley-Feshbach with the 21.14 eV threshold of Susi et al. gives zero at 80 kV; 5 % leaves room for thermal motion.", (MEYER, SUSI),
        dict(mode=["tem", "stem"], dose=(1000, 20000)), (dict(mode="tem", dose=10000), dict(mode="stem", dose=10000)), run_damage_low),
    Law("damage_voltage", "Knock-on damage grows only slowly from 200 to 300 kV", "increase / increase expected", (0.5, 2.0),
        "McKinley-Feshbach cross-sections with the 21.14 eV threshold of Susi et al.; a factor of two is generous.", (MEYER, SUSI),
        dict(mode=["tem", "stem"], dose=(2000, 20000)), (dict(mode="tem", dose=20000), dict(mode="stem", dose=20000)), run_damage_kV),
    Law("radiolysis_voltage", "A slower beam destroys a beam-sensitive crystal at a lower dose", "dose ratio / ratio expected", (0.75, 1.33),
        "Radiolysis follows the energy deposited, about 1 / v2 between 80 and 300 kV.",
        (c("Egerton, Microsc. Res. Tech. 75, 1550 (2012)", "https://pubmed.ncbi.nlm.nih.gov/22807142/", "radiolysis damage dose scales with incident electron velocity squared, accelerating voltage 10 to 300 kV beam-sensitive specimens"),
         c("Yoshida et al., Microscopy (2023), doi:10.1093/jmicro/dfac068", "https://pubmed.ncbi.nlm.nih.gov/36495192/", "electron dose for radiolysis damage depends on beam energy as velocity squared, inverse inelastic cross section, 80 kV versus 300 kV critical dose ratio")),
        dict(dose=(0.5, 2)), (dict(dose=1), dict(dose=0.5)), run_radiolysis),
    Law("probe_blur", "A lens and gun with a wide energy spread blur the scanning probe", "contrast lost / loss expected", (0.6, 1.4),
        "Wave optics averaged over the focal spread; 40 % slack for specimen effects.",
        (c("Kuramochi et al., Ultramicroscopy 110, 36 (2009)", "https://pubmed.ncbi.nlm.nih.gov/19818560/", "chromatic aberration broadens the probe in aberration-corrected STEM at low accelerating voltage, effect of energy spread on ADF image contrast"),),
        dict(kV=KV, convergence_mrad=(15, 35), Cc_mm=(2, 10), dE_eV=(1, 3)),
        (dict(kV=80, convergence_mrad=30, Cc_mm=3, dE_eV=1.5), dict(kV=200, convergence_mrad=30, Cc_mm=5, dE_eV=2)), run_probe),
    Law("info_limit", "Energy spread limits the detail a TEM image can carry", "focal spread (squared) / expected", (0.7, 1.4),
        "Temporal-coherence envelope for a weak object; 40 % slack for the weak-object approximation.",
        (c("Barthel and Thust, Phys. Rev. Lett. 101, 200801 (2008)", "https://pubmed.ncbi.nlm.nih.gov/19113326/", "focal spread, chromatic aberration and energy spread set the information limit of the transmission electron microscope, temporal coherence envelope measurement"),),
        dict(kV=KV, dE_eV=(1, 2.5)), (dict(kV=200, dE_eV=1.5), dict(kV=80, dE_eV=1.0), dict(kV=300, dE_eV=2.0)), run_info),
    Law("thon_rings", "The rings in an image of carbon give back the defocus that was set", "fitted / set defocus", (0.93, 1.07),
        "CTFFIND3 reports about 10 nm error on images with carbon; 7 % of 150 nm.",
        (c("Mindell and Grigorieff, J. Struct. Biol. 142, 334 (2003)", "https://pubmed.ncbi.nlm.nih.gov/12781660/", "contrast transfer function defocus determination from Thon rings, CTF estimation electron micrographs"),),
        dict(kV=KV, defocus_nm=(-300, -80), corrector=[True, False]),
        (dict(kV=200, defocus_nm=-150, corrector=True), dict(kV=300, defocus_nm=-200, corrector=False), dict(kV=80, defocus_nm=-100, corrector=True)), run_thon),
    Law("lattice_spacing", "Diffraction spots give the crystal's known spacing at every voltage", "measured / known spacing", (0.99, 1.01),
        "Careful selected-area diffraction reaches 0.1 %; 1 % is an ordinary calibration.",
        (c("Czigany and Kis, Microsc. Res. Tech. 86, 144 (2023)", "https://pubmed.ncbi.nlm.nih.gov/36069159/", "electron diffraction lattice parameter measurement accuracy camera length calibration standard SAED"),),
        dict(specimen=["sto", "si"], kV=KV), tuple(dict(specimen="sto", kV=k) for k in KV), run_spacing),
    Law("haadf_thickness", "A thicker crystal scatters more electrons onto the dark-field detector", "brightness gain / gain expected", (0.6, 1.6),
        "Full multislice (abTEM) with the twin's own detector angles; experiments match such simulations closely up to 120 nm.",
        (c("LeBeau et al., Phys. Rev. Lett. 100, 206101 (2008)", "https://pubmed.ncbi.nlm.nih.gov/18518557/", "quantitative HAADF STEM intensity on an absolute scale as a function of specimen thickness, SrTiO3"),),
        dict(t1_nm=(5, 20), t2_nm=(20, 80)), (dict(t1_nm=10, t2_nm=40), dict(t1_nm=5, t2_nm=20), dict(t1_nm=20, t2_nm=80)), run_haadf),
    Law("z_contrast", "Heavier atoms look brighter in dark field, as Z^1.6 to Z^2", "power of Z", (1.4, 2.0),
        "Rutherford scattering gives 2 and screening lowers it; the challenge brief names 1.7.",
        (c("Treacy, Microsc. Microanal. 17, 847 (2011)", "https://pubmed.ncbi.nlm.nih.gov/22051035/", "annular dark-field STEM image intensity of single atoms depends on atomic number Z to the power 1.6 to 2, atom-by-atom chemical analysis"),
         c("Krivanek et al., Nature 464, 571 (2010)", "https://pubmed.ncbi.nlm.nih.gov/20336141/", "annular dark-field STEM image intensity of single atoms depends on atomic number Z to the power 1.6 to 2, atom-by-atom chemical analysis")),
        dict(kV=KV, convergence_mrad=(15, 30)), (dict(kV=200, convergence_mrad=22), dict(kV=80, convergence_mrad=22)), run_zcontrast),
    Law("composition_zoom", "Composition from X-rays does not depend on the zoom", "X-ray / true composition, relative to 20 nm", (1 / 1.2, 1.2),
        "Ordinary quantification is good to about 10 %; 20 % was the limit set before the first run.",
        (c("Watanabe and Williams, J. Microsc. 221, 89 (2006)", "https://pubmed.ncbi.nlm.nih.gov/16499549/", "Cliff-Lorimer quantitative X-ray microanalysis of thin specimens, composition from peak intensity ratio independent of probe or magnification"),),
        dict(fov_nm=(3, 30)), (dict(fov_nm=3), dict(fov_nm=5), dict(fov_nm=12)), run_composition),
    Law("eels_thickness", "The energy-loss spectrum gives the thickness", "measured / expected t over mean free path", (0.75, 1.3),
        "The formula of Malis et al. is stated to be good to 20 %.",
        (c("Malis, Cheng and Egerton, J. Electron Microsc. Tech. 8, 193 (1988)", "https://pubmed.ncbi.nlm.nih.gov/3246607/", "EELS log-ratio technique for specimen thickness measurement, inelastic mean free path in the TEM"),),
        dict(thickness_nm=(10, 100), kV=KV), (dict(thickness_nm=20, kV=200), dict(thickness_nm=80, kV=200), dict(thickness_nm=40, kV=300)), run_eels),
)}
