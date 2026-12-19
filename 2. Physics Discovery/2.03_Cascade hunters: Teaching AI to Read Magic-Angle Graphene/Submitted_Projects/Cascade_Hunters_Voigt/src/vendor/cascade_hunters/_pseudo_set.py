# Copied from https://github.com/omniscale-ai/tbg-ipt (src/pseudo_set.py, commit ce4ddf0), MIT License.
"""Hackathon set of pseudo-experiments with hidden answers: grid cascades passed through four distortion
profiles of the STM measurement at three difficulty levels.

Profiles (each a group of instrument effects of src/pseudoexp.py):
  noisy-tip      random noise: white, floor, 1/f along bias, column jitter, tip glitches, tip/transmission background
  warm-broad     energy resolution (T, lock-in, extra broadening), filling inhomogeneity under the tip, c weight
  miscalibrated  gate map (offset, lever arm, non-linearity), bias offset, tip-induced gating
  mixed          all of the above
Levels scale every effect: easy x0.5, medium x1 (typical of Wong et al. 2020), hard x2; each value is drawn
from 0.7-1.3 of that, signs at random. The noise study (checks/noise_study.py) shows that random noise barely
matters and that the axis distortions (miscalibrated) make the task hard.

The negative-filling side is the particle-hole mirror of the computed nu >= 0 side, A(w, -nu) = A(-w, nu),
so every map covers nu = -4..4 on the gate grid of Wong 2020 (low resolution).

    uv run python src/pseudo_set.py --grid runs/grid --n 40 --seed 2026 --out runs/pseudo_set
      public/<level>/pe_<id>/{bias,gate,didv,current}.npy + meta.json   (for participants)
      truth/<level>/pe_<id>.json                                          (hidden: cascade, profile, all parameters)
"""
import json, re, argparse
from pathlib import Path
import numpy as np
from ._pseudoexp import TheoryCascade, Grid, make_pseudo, nuisance_off

DV = 9.5   # V per unit nu: the nominal ("reported") gate calibration given to participants
FAMILIES = {                   # parameter -> value at level x1
    "white noise":        dict(noise_white=0.035),
    "noise floor":        dict(noise_floor=0.012),
    "1/f noise (bias)":   dict(noise_pink=0.01),
    "column jitter":      dict(col_jitter=0.05),
    "tip glitches":       dict(p_glitch=0.02),
    "energy resolution":  dict(T_exp=2.5, V_mod=1.25, sigma_E=1.0),
    "nu inhomogeneity":   dict(sigma_nu=0.025),
    "gate calibration":   dict(V_cnp=0.5, dV_per_nu=0.03),        # V offset; relative error of the lever arm
    "gate nonlinearity":  dict(c_nl=0.05),                        # V per nu^2
    "bias offset":        dict(dE0=0.5),
    "tip gating":         dict(gamma_tip=0.5),                    # meV per unit nu
    "background (tip/T)": dict(kappa=0.15, c1=1e-3, c2=5e-6),
    "c weight at tip":    dict(r_cf=0.15),                        # capped at 0.3: larger shows k-mesh ripples of A_c
}
SIGNED = ("V_cnp", "dE0", "gamma_tip", "kappa", "c1", "c2", "c_nl")
PROFILES = {
    "noisy-tip": ["white noise", "noise floor", "1/f noise (bias)", "column jitter", "tip glitches", "background (tip/T)"],
    "warm-broad": ["energy resolution", "nu inhomogeneity", "c weight at tip"],
    "miscalibrated": ["gate calibration", "gate nonlinearity", "bias offset", "tip gating"],
}
PROFILES["mixed"] = sorted({f for v in PROFILES.values() for f in v})
LEVELS = {"easy": 0.5, "medium": 1.0, "hard": 2.0}


def params_for(families, level, rng, jitter=(1.0, 1.0)):
    """Instrument parameters with the given families switched on at `level` x nominal, the rest off."""
    p = nuisance_off()
    for fam in families:
        for k, v in FAMILIES[fam].items():
            x = v * level * rng.uniform(*jitter)
            if k == "dV_per_nu":
                p[k] = DV * (1 + rng.choice([-1, 1]) * x)
            elif k in SIGNED:
                p[k] = float(rng.choice([-1, 1]) * x)
            else:
                p[k] = float(x)
    p["r_cf"] = min(p["r_cf"], 0.3)
    return p


def mirrored(c):
    """Add the nu < 0 side by particle-hole symmetry, A(w, -nu) = A(-w, nu); needs a symmetric w grid."""
    assert np.allclose(c.w, -c.w[::-1]), "w grid is not symmetric"
    neg = c.nu > 1e-9
    return TheoryCascade(c.w, np.concatenate([-c.nu[neg][::-1], c.nu]),
                         np.concatenate([c.Af[neg][::-1, ::-1], c.Af]), np.concatenate([c.Ac[neg][::-1, ::-1], c.Ac]),
                         dict(c.meta, mirrored=True))


def label(name):
    m = re.match(r"th([\d.]+)(?:_w([\d.]+))?_xi(\d+)_eps(\d+)", name)
    return dict(theta=float(m[1]), w0w1=float(m[2] or 0.8), xi_nm=float(m[3]), eps=float(m[4]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="runs/grid")
    ap.add_argument("--n", type=int, default=40, help="pseudo-experiments per level")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="runs/pseudo_set")
    a = ap.parse_args()
    grid = Path(a.grid); out = Path(a.out)
    names = sorted(d.name for d in grid.glob("th*") if d.is_dir())
    cas = {}
    rng = np.random.default_rng(a.seed)
    ids = rng.permutation(10000)[: a.n * len(LEVELS)]          # random ids: the name tells nothing
    k = 0
    for level, scale in LEVELS.items():
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(a.n)]
        rng.shuffle(profs)
        for prof in profs:
            name = names[rng.integers(len(names))]
            if name not in cas:
                cas[name] = mirrored(TheoryCascade.load(grid / name))
            seed = int(rng.integers(2**31))
            r = np.random.default_rng(seed)
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cas[name], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
            pid = f"pe_{ids[k]:04d}"; k += 1
            d = out / "public" / level / pid; d.mkdir(parents=True, exist_ok=True)
            for key in ("bias", "gate", "didv", "current"):
                np.save(d / f"{key}.npy", pe[key].astype(np.float32))
            (d / "meta.json").write_text(json.dumps(dict(
                id=pid, level=level, units=dict(bias="mV", gate="V", didv="nS", current="nA"),
                layout="arrays (n_bias, n_gate)", nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV),
                setpoint=dict(V_set=p["V_set"], I_set=p["I_set"])), indent=1))
            t = out / "truth" / level; t.mkdir(parents=True, exist_ok=True)
            (t / f"{pid}.json").write_text(json.dumps(dict(
                id=pid, level=level, profile=prof, families=PROFILES[prof], cascade=name, **label(name),
                params=p, seed=seed, nu_true=pe["truth"]["nu_true"], glitch_columns=pe["truth"]["glitch_columns"],
                source=pe["truth"]["source"]), indent=1))
        print(f"{level}: {a.n} pseudo-experiments")
    print(f"{len(cas)} distinct cascades used; public -> {out}/public, hidden answers -> {out}/truth")


if __name__ == "__main__":
    main()
