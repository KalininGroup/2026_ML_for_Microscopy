"""The three "look here" flags shown to the reader. Built on the unchanged ruler.

Notation: position i along a traced line, Δ = 25 nm, s_i = SEPARATION, w_i = prototypes.local_width.
"""
import numpy as np

import prototypes as P

LOOK_NM = 500.0                  # a thicker or thinner stretch is listed from this length
BREAK_NM = 100.0
HALF_NM = 100.0                  # half of the window of the likeness score
BREAK_Q = 5.0                    # percentile of the line's own scores
REACH_NM = 150.0


def likeness(r):
    """How much each place looks like the rest of this membrane:

    T(x) = mean of y_j(x) over all positions, |x| <= 150 nm;
    Y_i(x) = mean of y_j(x), line_j = line_i and |pos_j - pos_i| <= 100 nm;
    c_i = Pearson correlation of Y_i and T.   y is the profile across the line (r["strip"]).
    """
    keep = np.abs(r["x_nm"]) <= REACH_NM
    strip, pos, line = r["strip"][keep], r["pos_um"] * 1000, r["line"]
    template = strip.mean(axis=1)
    out = np.empty(strip.shape[1])
    for i in range(len(out)):
        near = (line == line[i]) & (np.abs(pos - pos[i]) <= HALF_NM)
        out[i] = np.corrcoef(strip[:, near].mean(axis=1), template)[0, 1]
    return out


def runs(flag, r, min_nm):
    """Maximal runs of consecutive True positions on one line with (count x Δ) >= min_nm.

    Returns a list of index arrays.
    """
    out = []
    for li in np.unique(r["line"]):
        at = np.flatnonzero(r["line"] == li)
        x = np.r_[0, flag[at].astype(int), 0]
        edges = np.flatnonzero(np.diff(x))
        out += [at[a:b] for a, b in zip(edges[::2], edges[1::2]) if (b - a) * r["step_nm"] >= min_nm]
    return out


def possible_break_places(r):
    """b_i = [at least half of the positions within ±100 nm have c_j < q5],
    q5 = 5th percentile of c over this traced membrane (so a few places are low on ANY image)."""
    c = likeness(r)
    low = c < np.percentile(c, BREAK_Q)
    pos, line = r["pos_um"] * 1000, r["line"]
    return np.array([low[(line == line[i]) & (np.abs(pos - pos[i]) <= HALF_NM)].mean() >= 0.5
                     for i in range(len(c))])


def find(r):
    """All flagged stretches, longest first:

    "thicker": run of w_i > 1.25 M of >= 500 nm;   "thinner": run of w_i < 0.75 M of >= 500 nm;
    "possible break": run of b_i of >= 100 nm.      M = median s of the traced membrane.
    Each item: kind, indices, line, start_um, length_nm, change (mean w / M - 1, or None).
    """
    f = P.width_flags(r)
    found = [("thicker", a) for a in runs(f["thick"], r, LOOK_NM)]
    found += [("thinner", a) for a in runs(f["thin"], r, LOOK_NM)]
    found += [("possible break", a) for a in runs(possible_break_places(r), r, BREAK_NM)]
    out = []
    for kind, at in found:
        line = int(r["line"][at[0]])
        start = r["pos_um"][r["line"] == line][0] - r["step_nm"] / 2000
        change = None if kind == "possible break" else float(np.nanmean(f["w"][at]) / f["ref"] - 1)
        out.append(dict(kind=kind, at=at, line=line + 1, start_um=float(r["pos_um"][at[0]] - start),
                        length_nm=float(len(at) * r["step_nm"]), change=change))
    return sorted(out, key=lambda x: -x["length_nm"])


# What published studies report for such a change (PubMed, checked 2026-12-17). This is context for
# the reader, never a finding about the image in front of them.
DIABETES_LUNG = ("**Diabetes.** The alveolar basement membrane was thicker in 6 diabetic people than "
                 "in 6 without (176 vs 121 nm, epithelial side) — [Weynand 1999]"
                 "(https://doi.org/10.1159/000029331).")
DIABETES_KIDNEY = ("**Diabetic kidney disease.** Thickening of the glomerular basement membrane is "
                   "its first stage — [Tervaert 2010](https://doi.org/10.1681/ASN.2010010010).")
THIN_KIDNEY = ("**Thin basement membrane nephropathy**, an inherited kidney condition — "
               "[Tryggvason & Patrakka 2006](https://doi.org/10.1681/ASN.2005070737).")
INVASION = ("**Cancer invasion.** A break through the basement membrane is what separates invasive "
            "from non-invasive carcinoma — [Chang 2017](https://doi.org/10.1016/j.matbio.2016.12.005), "
            "[Ghannam 2023](https://doi.org/10.1136/jcp-2022-208584).")
ASSOCIATED = {
    ("lung", "thicker"): DIABETES_LUNG + " Diabetes thickens the membrane everywhere, so one thick "
                         "patch is not its usual picture.",
    ("lung", "thinner"): "No lung study of local thinning was checked, so none is named.",
    ("lung", "possible break"): INVASION,
    ("band", "thicker"): DIABETES_KIDNEY,
    ("band", "thinner"): THIN_KIDNEY,
}
