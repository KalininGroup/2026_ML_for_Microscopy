# What the visible LSCO marks can rule out

All lengths below are in µm, all areas in µm². This is a retrospective derivation using the reported visible measurements and the rounded constant-step prediction. It makes no change to any reader, threshold, assessment protocol or path. The 36.30 example belongs to the constant-step method only.

## 1. When a fixed location is untenable

Let all tip contacts of interest lie inside translates of one square of side W. These translates can move continuously within rasters. Let X and Y be the ranges of the physical scan center along the square's two axes. The union fits inside a rectangle of sides W + X and W + Y.

Use only visible cells of a calibrated overview. Each cell is a square of side h. Suppose a fraction f of the selected cells have centers within distance r of true tip contact, allowing for mapping error and bounded offset of surface response from contact. The rest can be arbitrary. Allow any common rotation between overview cells and contact axes. A cell extends no farther than h/√2 from its center along either axis. The qualified cells are disjoint except at boundaries. Their area therefore satisfies

    f A ≤ (W + X + 2r + √2 h)(W + Y + 2r + √2 h).

Consequently the larger range D = max(X,Y) obeys

    D ≥ max(0, √(f A) − W − 2r − √2 h).

For a proposed displacement limit d, the largest compatible fraction is at most

    f_max(d,r) = min(1, (W + d + 2r + √2 h)² / A).

Use the eroded development area A = 12.9638671875, W = 2 and h = 10/256. The unobserved continuation is unnecessary. Discarding a true part of the region weakens this test.

| Error allowance r | Largest compatible fraction for a fixed field | Minimum D if half of cells qualify |
|---:|---:|---:|
| 0 nm | 32.6% | 491 nm |
| 50 nm | 35.8% | 391 nm |
| 100 nm | 39.2% | 291 nm |
| 250 nm | 50.4% | 0 nm |

Numbers are rounded for scale. The bound concerns range, not net motion, time of motion or thermal cause. It requires correct size and a common orientation for the nominal fields. A changed scan angle, unknown field distortion, unknown overview scale or an unbounded marker discrepancy would need another allowance. Neither f nor r has been calibrated here. The 84.98% internally strong texture fraction uses the segmentation signal itself and cannot supply f.

**A prospective way to make the bound operational.** Before any new data, fix a meaningful d and the maximum positioning uncertainty r. Independently validate a lower bound on the fraction of eroded cells attributable to actual contact under that tolerance. For example, use a registered contact reference on a controlled test sample, count all unexplained cells against the claim and treat separate scans or instruments as the replication units. If the lower fraction exceeds f_max, reject a field confined to range d. Otherwise withhold that conclusion. This proposal does not authorize acquisition.

## 2. Clipping is necessary for one proposed path

Assume 30 identical squares with centers separated by a constant vector. Write a,b for its absolute coordinate steps in the square's axes and assume a,b < 2. A point in the current and any previous square must also lie in the immediately previous square, since both center coordinates vary monotonically. Each new square therefore adds exactly

    e = 4 − (2 − a)(2 − b) = 2(a+b) − ab
    U = 4 + 29e.

A step of 2 or above in either axis would give U = 120. For U = 36.30 the gain e is 1.1137931 and each coordinate step is at most e/2 = 0.556897. For containment in a 10 × 10 overview aligned with the squares, each step would need to be at most 8/29. As e increases in both coordinates, the largest such union is

    U_max = 4 + 29[4(8/29) − (8/29)²] = 33.7931034.

This contradiction is independent of the unknown origin. A variable but monotone path also has U ≤ 4 + 2(8+8) = 36 under full containment. A reversing path need not obey this latter inequality.

**A counterexample to scoring only the scalar.** A horizontal step a = e/2 gives a rectangle of length 18.15 and width 2. Place its left end at x = 3.65 and place its width inside a [0,10]² overview. The visible area is 2(10 − 3.65) = 12.70. Translating the same path to start at x = 3.14422607421875 gives the visible area 13.7115478515625. These are exact continuous-area constructions. Neither is a proposed fit to the actual boundary or direction. The paper's scalar by itself cannot distinguish a clipped long path from a short one.

## 3. Edge lengths challenge the sharp square model

Assume the visible binary mask equals the union sampled at cell centers, with all 30 squares aligned to the overview. Assume the candidate goes from the lower-right side toward the upper left or follows the reverse path. Use inward coordinates u from the right and v from the bottom so both center coordinates increase. A common translation is arbitrary. Write h = 10/256. Count the right column from (h/2,h/2) upward and the bottom row from that point leftward.

The reported mask touches 26 right cells, 51 bottom cells, zero top and zero left. A square meeting the right column that does not touch the top must also meet the bottom row. Otherwise its full 2 µm vertical span would occupy at least 51 right cells. In particular its center obeys

    u ≤ 1 + h/2,      v < (26 + 1/2) h − 1 = 0.03515625.

Take the last square meeting the right column. All earlier visible cells then lie in a small corner rectangle, at most 52 × 26 cells. There must be a later square, since 8,986 visible cells were counted. The next center has increased v by at most 0.557. Its square still includes the bottom row, so its u must now exceed 1 + h/2 or it would still meet the right column. Consecutive horizontal intervals overlap because a < 2. The bottom row must contain every pixel center from index 0 through index 51, or **at least 52 occupied cells**. The observed 51 contradict exact equality for any translation.

**Sensitivity.** The exact discrepancy is only one cell. It does not survive arbitrary segmentation error. Allow the right count to be at most 27 and the bottom at most 52, retaining zero top contact and a large observed patch. If b ≤ (2 − 27h)/2 = 0.47265625, the following **two** squares still meet the bottom. Both must exist, since the earlier corner plus at most one more square could occupy no more than 52 × 27 + 52² = 4,108 cells. The constant-step area forces

    a = (e − 2b)/(2 − b) ≥ 0.11030955.

Bottom coverage now extends through at least floor((2 + a)/h) + 1 = 55 cells, exceeding 52. A larger vertical step or errors that change which portion of the edge is visible escape this stricter statement. A tolerance on occupied edge counts is distinct from morphological erosion or dilation. Neither is a statistical interval. Edge wear, variable scan times, subpixel conventions or an incorrect quadrant could spoil the ideal model.

## 4. An additional conditional check if the last center is independently located

Suppose the last center is within 0.2 per axis of the 10 × 10 overview center. Suppose the nominal path reaches both the lower and right edges. Let M = max(a,b) and q = min(a,b)/M. Reaching the edge normal to the smaller step while still touching the window on the faster axis requires q ≥ (4 − 0.2)/(6 + 0.2) = 3.8/6.2, allowing an arbitrary center in this tolerance. Then

    e = 2M(1 + q) − qM²
    M ≤ 0.371498.

The last 11 whole squares fit inside the window, since 10M < 3.8. Their union covers at least 4 + 10e = 15.13793. To account for cell-center sampling, shrink each square by h/2 on all edges. Each point in one of these smaller squares belongs to an occupied cell, because the closest grid center lies inside the original square. Thus even the rasterized area has the lower bound

    (2 − h)² + 10[e − h(a + b)] ≥ (2 − h)² + 10[e − 2h × 0.371498]
                                  > 14.6929.

The one-cell dilation measured 14.34784. Consequently an independently verified centering tolerance of 0.2 and the assumed complete contact-to-mask mapping would conflict with the constant-step model, even at that enlarged area. No such center anchor was established. Equality of commanded scanner offsets alone would not constrain true specimen drift during the field change and the later acquisition. This argument cannot choose which assumption failed.

**Provenance.** [Source review and limitations](README.md), [paper](https://doi.org/10.1002/celc.202500426), [open dataset](https://doi.org/10.26165/JUELICH-DATA/PW9ZQQ) and development mask report. The bounds and the scalar counterexample are mathematical deductions, separate from the published authors' claims.
