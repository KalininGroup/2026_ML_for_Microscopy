"""Matched-site data for known-position HR-AFM classification."""
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import random

from rdkit import Chem

from ..site_patches import core_split
from .complex_batch import Comparison, SCAFFOLDS, _reference_xy, build_graph
from .pilot import CORES, GROUPS

PRIMARY = ("pentacene", "pyrene", "perylene", "tetracene")
# Atom order is the one in data/known_molecules.csv. Keep it when attaching groups.
BENCHMARK = {
    "TOAT": "N(c1c(O2)cccc1O3)(c1c2cccc1O4)c1c3cccc14",
    "H2Pc": "N1C2=C3C=CC=CC3=C1N=C4N=C(N=C5NC(=NC6=NC(=N2)C7=CC=CC=C76)C8=CC=CC=C85)C9=CC=CC=C94",
    "PTCDA": "C1=CC2=C3C(=CC=C4C3=C1C5=C6C4=CC=C7C6=C(C=C5)C(=O)OC7=O)C(=O)OC2=O",
}
SCAFFOLD = {**CORES, **SCAFFOLDS["fused"], **SCAFFOLDS["heterocyclic"],
            **SCAFFOLDS["partially_saturated"]}
TRANSFER = tuple(core for core in SCAFFOLD if core not in PRIMARY)
SCAFFOLD.update(BENCHMARK)
SF_CORES = {232: "perylene", 233: "dibenzothiophene", 234: "benzothiophene",
            235: "pentacene", 236: "thiophene"}
SCAFFOLD.update(thiophene="c1ccsc1", benzothiophene="c1ccc2sccc2c1",
                dibenzothiophene="c1ccc2c(c1)sc1ccccc12")
SF_TIPS = ("F", "CF3", "SH", "SO2CH3")
MIXED_CORES = {237: "perylene", 238: "dibenzothiophene", 239: "pyrene",
               240: "tetracene", 241: "pentacene"}
MIXED_TIPS = ("F", "SH", "NH2", "COOH")
DIFFICULT = ("COOH", "CH2CH3", "NH2", "OH")
FLIPS = ("OH", "OCH3", "CHO", "COOH", "SH", "SCH3", "OCF3")
TIP_CONTROLS = (("k025", .25, 60), ("k050", .50, 60),
                ("A50", .34, 50), ("A70", .34, 70))
SWAP_PAIRS = (("COOH", "OH"), ("COOH", "CH2CH3"), ("CH2CH3", "NH2"))


def panel_groups(batch, panel):
    if batch in MIXED_CORES:
        if panel == 5:
            return ("H", "CF3", "OCF3", "SCH3", "OH", "NH2", "COOH", "CH2CH3")
        return ("H", "F", "Cl", "Br", "SH", "OH", "NH2", "COOH")
    if batch in SF_CORES:
        return ("H", "F", "CF3", "SH", "SCH3", "OCF3", "SO2CH3",
                "CHF2" if panel in (0, 1, 2, 6, 7) else "SO3H")
    return tuple(GROUPS)


def has_swaps(batch):
    """Keep regular transfer batches alongside the targeted positional swaps."""
    return batch in MIXED_CORES or batch in SF_CORES or (batch >= 58 and (batch-58) // 6 % 3 != 2)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class SiteCase(Comparison):
    panel_id: str = ""
    graph_id: str = ""

    @property
    def mol_id(self):
        return self.graph_id

    @property
    def sample_id(self):
        return self.panel_id + "_" + digest(str((self.groups, self.variant)))[:10]

    @property
    def noise_seed(self):
        return int(digest(self.sample_id)[:15], 16)


@lru_cache(maxsize=64)
def _sites(core):
    mol = Chem.MolFromSmiles(SCAFFOLD[core])
    sites = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"
             and a.GetIsAromatic() and a.GetTotalNumHs() == 1]
    classes = Chem.CanonicalRankAtoms(mol, breakTies=False)
    return sites, list(classes), Chem.GetDistanceMatrix(mol)


def core_for_batch(batch):
    """Four priority cores per six batches, plus two transfer cases."""
    if batch < 4:
        raise ValueError("Site batches start at 004")
    if batch in MIXED_CORES:
        return MIXED_CORES[batch]
    if batch in SF_CORES:
        return SF_CORES[batch]
    if batch >= 98 and (batch-98) % 18 == 0:
        return tuple(BENCHMARK)[((batch-98)//18) % len(BENCHMARK)]
    cycle, slot = divmod(batch - 4, 6)
    return PRIMARY[slot] if slot < 4 else TRANSFER[(2*cycle + slot-4) % len(TRANSFER)]


def targets_depth(batch):
    """Bias selected training panels toward tilted, recessed edges only."""
    if batch in MIXED_CORES or batch in SF_CORES:
        return False
    return batch >= 142 and (batch-142)//6 % 3 != 1 and core_split(core_for_batch(batch)) == "train"


def _swap_panels(panel, labels, order, distances, rng, remote):
    """Change one fixed group so two rows have equal formula but different connectivity."""
    a = panel.groups[0][0]
    others = [i for i in order if i != a]
    # A third spectator can break a symmetry of the two substitution sites.
    for b in sorted(others, key=lambda i: distances[a, i], reverse=remote):
        extra = sorted((i for i in others if i != b),
                       key=lambda i: min(distances[a, i], distances[b, i]), reverse=True)
        third = rng.choice(("CN", "Br", "Cl", "CH3", "CHO", "OCH3", "NO2"))
        options = [((i, third),) for i in extra]
        if not remote:
            options.insert(0, ())
        for fixed in options:
            left, right = labels
            x = replace(panel, groups=((a, left), (b, right)) + fixed)
            y = replace(panel, groups=((a, right), (b, left)) + fixed)
            if Chem.MolToSmiles(build_graph(x)[0]) != Chem.MolToSmiles(build_graph(y)[0]):
                return (replace(x, groups=((a, "H"),) + x.groups[1:]),
                        replace(y, groups=((a, "H"),) + y.groups[1:]))
    raise ValueError(f"No distinguishable positions on {panel.core}")


def site_cases(batch, attempt=0):
    """Ten complete eight-class panels plus sixteen tip and four torsion controls."""
    core = core_for_batch(batch)
    sites, classes, distances = _sites(core)
    rng = random.Random(217306 + batch * 101 + attempt)
    order = list(sites)
    rng.shuffle(order)
    anchor = sites[((batch-4)//6 + attempt) % len(sites)]
    if targets_depth(batch):
        # Tilt about y precedes the in-plane azimuth, so the template's x
        # extremities experience the largest change in support distance.
        x = _reference_xy(SCAFFOLD[core])[:, 0]
        limit = .75 * max(abs(x[i]) for i in sites)
        edge = [i for i in order if abs(x[i]) >= limit]
        anchor = edge[0]
    first = order[0]
    second = next((s for s in order if classes[s] != classes[first]), order[1])
    other = max((i for i in order if i not in (first, second)),
                key=lambda i: min(distances[first, i], distances[second, i]))
    edge_groups = list(GROUPS)[1:]
    isomer_fixed = ((other, rng.choice(edge_groups)),)
    common = () if ((batch-4)//6) % 3 == 0 else (
        (rng.choice([s for s in order if s != anchor]), rng.choice(edge_groups)),)
    if targets_depth(batch) and common:
        # A tall spectator on the target edge can shift the LJ reference
        # with the target carbon and erase the intended change in distance.
        opposite = [i for i in order if x[i] * x[anchor] < 0 and abs(x[i]) >= limit]
        if not opposite:
            opposite = [i for i in order if x[i] * x[anchor] < 0]
        common = ((opposite[0], common[0][1]),)
    panels = []
    if batch in MIXED_CORES:
        common = ()
        isomer_fixed = ((other, "CF3" if batch % 2 else "SO2CH3"),)
    if batch in SF_CORES:
        common = ()
        isomer_fixed = ((other, "F" if batch % 2 else "SH"),)
    for p in range(10):
        if p in (1, 2):
            panels.append(replace(panels[0], tilt=-6. if p == 1 else 6.,
                                  panel_id=f"b{batch:03d}p{p:02d}"))
            continue
        site = order[p % len(order)]
        tilt = rng.choice((-5., -3., 0., 3., 5.))
        angle = round(rng.uniform(0., 360.), 4)
        if p == 0:
            site, fixed, tilt = anchor, common, 0.
        elif p in (3, 4):
            site, fixed = (first if p == 3 else second), isomer_fixed
            if p == 4:
                # The H controls have the same chemical graph. Avoid resimulating
                # an identical pose when both embeddings reach the same minimum.
                angle, tilt = round((panels[3].angle + 31.) % 360, 4), panels[3].tilt
        elif p == 5:
            fixed = ()
        else:
            if p == 6 and targets_depth(batch):
                site = edge[-1]
                tilt = 6. if x[site] > 0 else -6.
            eligible = [s for s in order if s != site]
            if p == 6:
                near = min(eligible, key=lambda s: distances[site, s])
                fixed = ((near, rng.choice(DIFFICULT)),)
            else:
                choices = edge_groups + ["CN", "NO2", "Br", "Cl"]
                fixed = tuple((s, rng.choice(choices)) for s in rng.sample(eligible, 2 if p >= 8 else 1))
        panels.append(SiteCase("site", core, SCAFFOLD[core], ((site, "H"),) + fixed,
                               rng.randrange(1, 2**31), angle, tilt,
                               panel_id=f"b{batch:03d}p{p:02d}"))
    if has_swaps(batch):
        cycle, offset = divmod(batch - 58, 6)
        pair = SWAP_PAIRS[(cycle - cycle//3 + offset) % len(SWAP_PAIRS)]
        swaps = ((6, ("NH2", "OH")), (8, pair))
        if batch in MIXED_CORES:
            swaps = ((6, ("NH2", "OH")), (8, ("Cl", "Br")))
        if batch in SF_CORES:
            swaps = ((6, ("F", "SH")), (8, ("CF3", "SCH3")))
        for p, labels in swaps:
            left, right = _swap_panels(panels[p], labels, order, distances, rng, p == 8)
            panels[p] = left
            panels[p+1] = replace(right, panel_id=panels[p+1].panel_id)
    elif targets_depth(batch):
        panels[7] = replace(panels[6], tilt=-panels[6].tilt, panel_id=panels[7].panel_id)
    cases, extras = [], []
    tips = MIXED_TIPS if batch in MIXED_CORES else SF_TIPS if batch in SF_CORES else DIFFICULT
    for p, panel in enumerate(panels):
        # The three tilt panels start from the exact same optimized conformer.
        phase = random.Random(panel.seed)
        for group in panel_groups(batch, p):
            torsion = None
            if group in FLIPS:
                torsion = phase.choice((0, 180))
            elif group == "CH2CH3":
                torsion = phase.choice((-90, 90, 0, 180))
            groups = ((panel.groups[0][0], group),) + panel.groups[1:]
            case = replace(panel, groups=groups, torsion_deg=torsion)
            canonical = Chem.MolToSmiles(build_graph(case)[0])
            case = replace(case, graph_id="mol_" + digest(canonical))
            cases.append(case)
            if p == 0 and group in tips:
                extras.extend(replace(case, variant=name, klat=k, amplitude_pm=a)
                              for name, k, a in TIP_CONTROLS)
            if (p == 5 and group in FLIPS) or (batch in SF_CORES and p == 6 and group == "SH"):
                extras.append(replace(case, variant="rot180", torsion_deg=180-torsion))
    return cases + extras
