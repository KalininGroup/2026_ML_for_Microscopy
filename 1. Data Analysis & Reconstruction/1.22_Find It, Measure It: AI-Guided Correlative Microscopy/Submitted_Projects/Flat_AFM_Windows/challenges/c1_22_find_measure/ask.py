"""Requests in words. A small fixed grammar: an element, a kind of object, high or low relief, an order (largest, tallest, deepest), and what to measure.
Every answer names its evidence. It refuses when no channel supports the request, and it refuses every word it does not know, by name."""

import re
import numpy as np
from scipy import ndimage as ndi
from find import G

ELEMENT = {
    "copper": "Cu",
    "cu": "Cu",
    "zinc": "Zn",
    "zn": "Zn",
    "niobium": "Nb",
    "nb": "Nb",
    "tin": "Sn",
    "sn": "Sn",
    "tantalum": "Ta",
    "ta": "Ta",
    "silicon": "Si",
    "si": "Si",
    "aluminium": "Al",
    "aluminum": "Al",
    "al": "Al",
    "oxygen": "O",
    "carbon": "C",
    "nitrogen": "N",
    "iron": "Fe",
    "fe": "Fe",
    "lead": "Pb",
    "pb": "Pb",
    "nickel": "Ni",
    "ni": "Ni",
    "titanium": "Ti",
    "ti": "Ti",
    "silver": "Ag",
    "ag": "Ag",
    "gold": "Au",
    "au": "Au",
    "manganese": "Mn",
    "mn": "Mn",
    "chromium": "Cr",
    "cr": "Cr",
    "cobalt": "Co",
    "magnesium": "Mg",
    "mg": "Mg",
    "sulfur": "S",
    "sulphur": "S",
    "phosphorus": "P",
    "calcium": "Ca",
    "tungsten": "W",
}
PHRASE = [
    ("low areas?", ["low area"]),
    ("thick areas?", ["thick area"]),
    ("raised (?:bits?|particles?|features?|objects?)", ["bit", "island", "hill"]),
    ("barriers?", ["barrier"]),
    ("jackets?", ["jacket"]),
    ("holes?", ["hole"]),
    ("islands?|domains?", ["island"]),
    ("bits?", ["bit"]),
    ("hills?|bumps?", ["hill"]),
    ("inclusions?", ["inclusion"]),
    ("scratch(?:es)?", ["scratch"]),
    ("filaments?", ["filament"]),
    ("bundles?", ["bundle"]),
    ("pores?|voids?", ["pore"]),
    ("cracks?", ["crack"]),
    ("(?:dark )?(?:defects?|spots?)", ["dark defect"]),
    ("particles?|specks?", ["signal"]),
]
WISH = {
    "roughness": "height",
    "height": "height",
    "heights": "height",
    "depth": "height",
    "topography": "height",
    "stiffness": "stiffness",
    "softness": "stiffness",
    "composition": "eds",
    "spectrum": "eds",
    "elements": "eds",
}
FILL = set(
    "a an the of and or with for to in on at is are me my where what which show find list give locate identify recommend suggest please should i we you can measure measured measurement first next rich region regions area areas place places feature features object objects material notable surface their its it them that have has high size most alloy alloys phase from this these sample field image there do does be then".split()
)
OVERLAP = {
    "Ta": "the Ta M line (1.71 keV) lies on the Si K line (1.74 keV), so this map shows silicon or tantalum, not which. The strongest Ta L line (8.15 keV) does not help: it lies on Cu K (8.05 keV) and this sample is full of copper. Record a full spectrum at 15 kV or more and look at Ta L-beta (9.34 keV, beyond Cu K-beta at 8.91), or use a wavelength-dispersive spectrometer"
}


def parse(text):
    t = text.lower().replace("-", " ")
    used = set()
    q = dict(elements=[], kinds=[], relief=None, order=None, wish=None)
    for pat, kind in PHRASE:
        m = re.search(rf"\b({pat})\b", t)
        if m and not set(m.group(1).split()) <= used:
            q["second"] = m.group(1) if q["kinds"] else None
            q["kinds"] = q["kinds"] or kind
            used |= set(m.group(1).split())
    w = re.findall(r"[^\s,.;:!?\"'()]+", t)
    for x in w:
        hit = True
        if x in ELEMENT:
            q["elements"].append(ELEMENT[x])
        elif x in WISH:
            q["wish"] = q["wish"] or WISH[x]
        elif x in ("relief", "rough", "raised"):
            q["relief"] = q["relief"] or "high"
        elif x in ("flat", "smooth", "flattest", "smoothest"):
            q["relief"] = "low"
        elif x in ("largest", "biggest", "large", "big"):
            q["order"] = "largest"
        elif x in ("smallest", "small"):
            q["order"] = "smallest"
        elif x in ("tallest", "highest"):
            q["order"] = "tallest"
        elif x in ("deepest",):
            q["order"] = "deepest"
        else:
            hit = False
        if hit:
            used.add(x)
    q["unknown"] = list(dict.fromkeys(x for x in w if x not in used and x not in FILL))
    q["elements"] = list(dict.fromkeys(q["elements"]))
    return q


def answer(text, P, top=5):
    q = parse(text)
    C = P.X["comp"]
    d = P.d
    px = d["px"]
    have = P.s.info["instruments"]
    no = lambda t: dict(request=text, understood=q, refused=True, answer="refused: " + t, list=[])
    miss = [e for e in q["elements"] if e not in d["eds"]]
    if miss:
        return no(f"no {' or '.join(miss)} map was recorded for this field")
    if q["unknown"]:
        return no("I do not know " + ", ".join(f"'{x}'" for x in q["unknown"]) + ", and without it the answer could be wrong")
    if not (q["elements"] or q["kinds"] or q["relief"] or q["order"] in ("tallest", "deepest")):
        return no("I found no element, kind of object or relief word")
    if len(q["elements"]) > 1 or q.get("second"):
        return no("two elements or two kinds of object in one request; ask for one at a time")
    e = q["elements"][0] if q["elements"] else None
    spots = q["kinds"] == ["signal"]
    if e in OVERLAP:
        return no(OVERLAP[e])
    if spots and not e:
        return no("say which element the particles should hold")
    if e and not spots and not (C and e in C["use"]):
        return no(
            f"the {e} map of this field shows no regions (structure {C['score'][e]:.2f}, mean share {100 * C['share'][e]:.0f} %)"
        )
    wish = {"height": "AFM height", "stiffness": "AFM stiffness", "eds": "EDS spectrum"}.get(q["wish"], "AFM height")
    can = q["wish"] == "eds" or (q["wish"] or "height") in have
    if q["wish"] == "stiffness" and not can:
        return no("this data set has no stiffness channel for this field")
    tail = "" if can else " This data set holds no AFM for this field: take a finer SE scan first."
    if q["kinds"] or q["order"] in ("tallest", "deepest"):
        name = (
            (f"{'Si or Ta' if e == 'Si' else e} signal",)
            if spots
            else tuple(q["kinds"])
            or (("bit", "island", "hill", "thick area") if q["order"] == "tallest" else ("hole", "low area", "pore", "inclusion"))
        )
        hit = lambda o: max((p for c, p in o["p"].items() if any(k in c for k in name)), default=0) if not o.get("blank") else 0
        E = [(i, o, hit(o)) for i, o in enumerate(P.everything())]
        E = [
            t for t in E if t[2] > 0.3 and (spots or not e or t[1]["elements"].get(e, 0) >= 0.3 * sum(t[1]["elements"].values()))
        ]
        if not E:
            return no(f"no object of this field reads as {' or '.join(name)}" + (f" and holds {e}" if e else ""))
        h = np.array([np.nan if o.get("height_est_nm") is None else o["height_est_nm"] for i, o, p in E], float)
        v = np.array([p for i, o, p in E])
        size = np.array([o["area_um2"] for i, o, p in E])
        if q["order"] in ("tallest", "deepest"):
            ok = np.isfinite(h)
            if not ok.any():
                return no("no height is known for these objects: measure some first")
            E = [t for t, g in zip(E, ok) if g]
            v = (h if q["order"] == "tallest" else -h)[ok]
            tail += f" Ranked by height; {int((~ok).sum())} more have no height."
        else:
            v = v * (np.sqrt(size) if q["order"] == "largest" else 1 / np.sqrt(size) if q["order"] == "smallest" else 1.0)
            v = np.array([x if not t[1]["measured"] else x - v.max() - 1 for x, t in zip(v, E)])
            tail += " Not yet measured ones first." if any(t[1]["measured"] for t in E) else ""
        out = []
        for a in np.argsort(-v)[:top]:
            i, o, p = E[a]
            k = o.get("height_est_nm")
            out.append(
                dict(
                    id=i + 1,
                    x_um=round(o["x_um"], 1),
                    y_um=round(o["y_um"], 1),
                    cls=o["cls"],
                    sure=round(o["sure"], 2),
                    area_um2=round(o["area_um2"], 2),
                    height_nm=k,
                    height_is=None if k is None else "AFM" if o["measured"] else "BSD, scaled",
                    evidence=o["channels"] + (o["measured"]["channels"] if o["measured"] else []),
                    next="already measured" if o["measured"] else wish if can else "finer SE scan",
                )
            )
        return dict(request=text, understood=q, refused=False, answer=f"{len(E)} candidates.{tail}", list=out)
    if q["relief"] == "low" and getattr(P, "flat", None) is not None:
        return flat_answer(text, q, e, P, wish, can, top)
    # places: windows of 2 um, or 1/20 of a wide field
    side = max(2.0, P.s.size[0] / 20) if P.s.size[0] > 100 else 2.0
    n = [int(round(side / p)) for p in px]
    mask = P.X["mask"]
    sc = [s / np.mean(px) for s in (side / 12, side / 1.5)]
    src, name = (1000 * d["hsaved"], "BSD height") if d["hsaved"] is not None else (d["se"], "SE texture")
    b = G(src, max(0.7, sc[0])) - G(src, sc[1])
    good = [i for i, r in C["rel"].items() if r.get(e, 0) > 0.6] if e else []
    body = np.zeros(mask.shape, bool)
    for o in P.O:
        if o["kind"] == "body":
            body |= ndi.binary_dilation(
                o["mask"], iterations=8
            )  # the step at the rim of an inclusion is not the roughness of the alloy
    M = np.isin(C["classes"], good) if e else np.ones(mask.shape, bool)
    rows = []
    for r in range(0, 1000 - n[1] + 1, n[1]):
        for c in range(0, 1000 - n[0] + 1, n[0]):
            s = np.s_[r : r + n[1], c : c + n[0]]
            if (
                mask[s].mean() > 0.95
                and body[s].mean() < 0.01
                and P.X["voids"][s].mean() < 0.02
                and (not e or P.X["seen"][s].mean() > 0.98)
            ):
                rows.append(
                    (
                        (c + n[0] / 2) * px[0],
                        (r + n[1] / 2) * px[1],
                        float(M[s].mean()),
                        float(b[s].std()),
                        float(P.scratch[s].mean()),
                    )
                )
    Z = np.array(rows)
    R = Z[Z[:, 2] > 0.8]
    if not len(R):
        return no(f"no window of {side:.0f} um lies in {e}-rich material: it is thinner than the window")
    z = R[:, 3] / np.median(Z[:, 3])
    v = R[:, 2] ** 2 * (1 / z if q["relief"] == "low" else z) * (1 - np.minimum(0.8, 2 * R[:, 4]))
    out = []
    for a in np.argsort(-v)[:top]:
        out.append(
            dict(
                x_um=round(R[a, 0], 1),
                y_um=round(R[a, 1], 1),
                side_um=round(side, 1),
                share_of_material=round(R[a, 2], 2) if e else None,
                relief_times_median=round(z[a], 1),
                scratched=round(R[a, 4], 2),
                evidence=([f"EDS {e}"] if e else []) + [name],
                next=f"{wish}, 2 um window" if can else "finer SE scan",
            )
        )
    flat = [v[0] for k, v in P.relief.items() if e and k[0] == "region" and k[1].startswith(f"{e}-rich")]
    if flat and max(abs(x) for x in flat[0]) < 10:
        tail = f" The {e}-rich material itself measured {min(flat[0]):+.0f} to {max(flat[0]):+.0f} nm across its border: the relief in these windows is marks and scratches.{tail}"
    return dict(
        request=text,
        understood=q,
        refused=False,
        answer=(f"{len(R)} windows of {len(Z)} lie in {e}-rich material; " if e else f"{len(R)} windows, ")
        + f"ranked by {name}, scratched ones lowered.{tail}",
        list=out,
    )


def flat_answer(text, q, e, P, wish, can, top):
    """Flat places of one material: the flat plan, read for the element asked."""
    F = P.flat
    rich = lambda k, ws: e is None or k.startswith(f"{e}-rich") or np.median([w.get("share", {}).get(e, 0) for w in ws]) > 0.5
    pick = [(k, ws) for k, ws in F.groups.items() if rich(k, ws)]
    if not pick:
        return dict(request=text, understood=q, refused=True, answer=f"refused: no flat material of this field is {e}-rich", list=[])
    out = []
    for k, ws in pick:
        p = F.plan[k]
        for w in (p["measured"] or p["best_places"])[:top]:
            out.append(dict(material=k, x_um=round(w["x_um"], 2), y_um=round(w["y_um"], 2), side_um=w["side_um"], rms_nm=w.get("rms_nm"), evidence=(["EDS " + e] if e else []) + ["BSD slopes" if P.d["q"] else "SE", "edges kept 0.1 um away"], next="already measured" if w.get("rms_nm") is not None else wish if can else "finer SE scan"))
    say = "; ".join(f"{k}: {len(ws)} flat windows, {F.plan[k]['verdict']}" + (f", roughness {F.plan[k]['roughness_nm']} nm" if F.plan[k]["roughness_nm"] else "") for k, ws in pick)
    return dict(request=text, understood=q, refused=False, answer=say + ". One window per material and a control; the others have the same composition.", list=out)
