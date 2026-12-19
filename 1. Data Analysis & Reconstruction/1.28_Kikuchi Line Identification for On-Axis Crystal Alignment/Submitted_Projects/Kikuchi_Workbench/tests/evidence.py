"""Prints the numbers of README.md, section "Evidence": the result for right and for wrong theory.

Takes about 10 minutes. Start it with the project's Python:  python tests/evidence.py
Reads the known frames of the project only, never the validation folder.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from conftest import flucam_files, load
from workbench import analysis, compare, stage
from workbench.crystal import F_CENTRING, Crystal, gaas

RESULTS = ("match", "partial", "none", "unclear")


def cubic(name: str, a: float, atoms, centring=F_CENTRING) -> Crystal:
    """atoms: (element, position) of one lattice point."""
    places = [(element, np.add(shift, position) % 1) for shift in ((0, 0, 0), *centring) for element, position in atoms]
    return Crystal(name, (a, a, a, 90.0, 90.0, 90.0), tuple((tuple(map(float, p)), e, 1.0) for e, p in places), centring)


def crystals() -> dict[str, Crystal]:
    zero, quarter, half = (0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)
    return {
        "GaAs (a = 5.6533)": gaas(), "Supplied GaAs.cif (a = 5.7502)": gaas(a=5.7501821), "Al0.3Ga0.7As": gaas(0.3), "AlAs": gaas(1.0),
        "Si": cubic("Si", 5.431, [("Si", zero), ("Si", quarter)]), "Ge": cubic("Ge", 5.658, [("Ge", zero), ("Ge", quarter)]),
        "InAs": cubic("InAs", 6.058, [("In", zero), ("As", quarter)]), "NaCl": cubic("NaCl", 5.640, [("Na", zero), ("Cl", half)]),
        "Al": cubic("Al", 4.0495, [("Al", zero)]), "Cu": cubic("Cu", 3.615, [("Cu", zero)]), "Fe (body-centred)": cubic("Fe", 2.866, [("Fe", zero)], (half,)),
    }


def frame(path) -> dict | None:
    """The result of every case for one measured frame, and the ranking of the zone axes; None if the frame is refused."""
    pattern = load(path)
    found = analysis.detect(pattern)
    if found["reasons"]:
        return None
    measured, crystal, rows = compare.Placement((1, 1, 0), (found["pole"]["x"], found["pole"]["y"]), found["pattern_rotation"]), gaas(), []
    reference = stage.correction(pattern.centre, measured.pole)

    def add(name, crystal, place, free=None):
        r = compare.run(pattern, crystal, place, free=free)
        away = np.hypot(r["correction"]["d_alpha"] - reference[0], r["correction"]["d_beta"] - reference[1])
        rows.append(dict(name=name, result=r["verdict"]["result"], r=r["correlation"], turned=r["control"]["best"], away=float(away) if free is not None else None))
    for name, c in crystals().items():
        add(name, c, measured, free=())  # as the page does it: the position is fitted with the loaded structure
    ranked = compare.rank_axes(pattern, crystal, measured)["axes"]
    for axis in ranked:
        if not axis["current"]:
            add("GaAs, wrong zone axes at their best rotation", crystal, replace(measured, uvw=tuple(axis["uvw"]), rotation=axis["rotation"]))
    for turn in (45, 90):
        add("GaAs, turned by 45 or 90 degrees", crystal, measured.turned(measured.rotation + turn))
    for d in (3, 6, 10, 20):
        add(f"GaAs, shifted by {'3' if d == 3 else '6, 10 or 20'} px", crystal, replace(measured, pole=(measured.pole[0] + d, measured.pole[1])))
    return dict(rows=rows, ranked=ranked)


def main():
    with ProcessPoolExecutor(4) as pool:
        frames = [f for f in pool.map(frame, flucam_files()) if f]
    table = defaultdict(list)
    for row in (row for f in frames for row in f["rows"]):
        table[row["name"]].append(row)
    print(f"{len(frames)} files\n\n| Theory | Agrees | Partial | No agreement | No verdict | Mean correlation | Largest distance of the tilts from the measured result |\n|---|---|---|---|---|---|---|")
    for name, rows in table.items():
        away = [row["away"] for row in rows if row["away"] is not None]
        farthest = f"{max(away):.3f} deg" if away else ""
        print(f"| {name} | " + " | ".join(str(sum(row["result"] == kind for row in rows)) for kind in RESULTS) + f" | {np.mean([row['r'] for row in rows]):.2f} | {farthest} |")
    right, turned = np.array([(f["rows"][0]["r"], f["rows"][0]["turned"]) for f in frames]).T
    print(f"\nGaAs [110]: correlation {right.min():.2f} to {right.max():.2f}; the best wrong rotation reaches {100 * (turned / right).min():.0f} to {100 * (turned / right).max():.0f}% of it")
    first = [f["ranked"] for f in frames if f["ranked"][0]["current"]]
    second = [100 * ranked[1]["r"] / ranked[0]["r"] for ranked in first]
    print(f"Test the zone axes: [110] first in {len(first)} of {len(frames)} files; the next axis reaches {min(second):.0f} to {max(second):.0f}% of it")


if __name__ == "__main__":
    main()
