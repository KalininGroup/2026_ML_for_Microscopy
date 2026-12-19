"""Predeclared A3 variants: feature families, fallbacks and distance. Shared by make_configs and training checks."""

CORE_GEOMETRY = ["P1", "b0", "w0", "rr"]          # pinned fraction, descent fraction, plateau-0 fraction, R1/R2
CORE_ENERGY = ["J1", "J2", "de55", "de70", "de85"]  # reset jumps, plateau-referenced branch energies
WEIGHT = ["La", "Lb"]                              # central weight fraction, first and second half of cycle 1
ASYM = ["Aa", "Ab"]                                # signed fixed-filling asymmetry, both halves of cycle 1
ABS_GEOMETRY = ["R1", "R2", "D1", "W1", "B0", "W0"]
ABS_ENERGY = ["dep1", "dep2", "epin", "e55", "e70", "e85"]
FALLBACK = {"geometry": "pinfrac", "energy": "medabsE", "weight": "Lall", "asym": "Aall"}

VARIANTS = {
    "core": {"families": {"geometry": CORE_GEOMETRY, "energy": CORE_ENERGY, "weight": WEIGHT}},
    "absolute": {"families": {"geometry": ABS_GEOMETRY, "energy": ABS_ENERGY, "weight": WEIGHT}},
    "energy": {"families": {"energy": CORE_ENERGY}},
    "geometry": {"families": {"geometry": CORE_GEOMETRY}},
    "no_pin": {"families": {"geometry": ["rr"], "energy": CORE_ENERGY, "weight": WEIGHT}},
    "asym": {"families": {"geometry": CORE_GEOMETRY, "energy": CORE_ENERGY, "weight": WEIGHT, "asym": ASYM}},
    "alternative": {"families": {"geometry": CORE_GEOMETRY, "energy": CORE_ENERGY, "weight": WEIGHT},
                    "distance": "mahalanobis", "shrink": 0.3, "clip": 4.0},
}
ORDER = ["core", "absolute", "energy", "geometry", "no_pin", "asym", "alternative"]


def params_for(variant, fit):
    """Config params for one variant from the fit JSON (bias/scale for used features and fallbacks only)."""
    spec = VARIANTS[variant]
    fams = spec["families"]
    used = sorted({n for names in fams.values() for n in names} | {FALLBACK[f] for f in fams})
    feats = fit["features"]
    p = {"families": fams, "fallback": {f: FALLBACK[f] for f in fams},
         "bias": {n: round(feats[n]["bias"], 6) for n in used},
         "scale": {n: round(feats[n]["scale"], 6) for n in used},
         "huber": 1.5, "distance": spec.get("distance", "huber"),
         "phases": [0.0, 0.25, 0.5, 0.75], "default": [1.04, 7.0, 0.8]}
    if p["distance"] == "mahalanobis":
        names = [n for n in fit["corr_names"] if n in used]
        idx = [fit["corr_names"].index(n) for n in names]
        p.update(shrink=spec["shrink"], clip=spec["clip"], corr_names=names,
                 corr=[[fit["corr"][a][b] for b in idx] for a in idx])
    return p
