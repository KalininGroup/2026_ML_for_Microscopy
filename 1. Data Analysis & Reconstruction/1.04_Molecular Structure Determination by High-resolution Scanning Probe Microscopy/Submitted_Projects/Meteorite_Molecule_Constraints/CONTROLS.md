# Control battery — frozen 2026-12-17 21:24 EST, BEFORE any real AFM image was opened

Pipeline under test: skeletal features from an HR-AFM image -> constrained
enumeration against the measured FT-ICR MS formula list -> ranked shortlist.

## Plants (must pass)
P1. Build synthetic AFM-like dF maps from known molecular skeletons whose
    (ring count R, core heavy-atom count, out-of-plane side-group count) are
    written down first. Push each through the production entry point.
    PASS: extracted R equals planted R for every plant; the planted true
    formula appears in the returned shortlist.
P2. Awkward corners: a 1-ring molecule, a 7-ring molecule, a molecule with
    an out-of-plane side group, a molecule whose DBE exceeds its ring count
    by >= 3 (exocyclic pi bonds). PASS as P1.
P3. The shortlist must be *smaller* than the unconstrained measured list
    (n = 19706 acetone-fraction formulas) by a stated factor, recorded.

## Corruptions (must fire, loudly, with a clean twin passing silently)
C1. Scale corruption: image metre-per-pixel scale multiplied by 2.
    Expect: heavy-atom count / ring-size check fails and the run aborts.
C2. Label swap: ring count passed as pi-bond count.
    Expect: DBE consistency check fails.
C3. Noise flood: dF map replaced by pure Gaussian noise of the same variance.
    Expect: no skeleton extracted; run refuses to emit a shortlist.
C4. Formula-list truncation: feed the engine the first 100 rows only.
    Expect: the engine reports the reduced denominator, does not silently
    return a tiny "confident" shortlist.
C5. DBE column corrupted (all zeros). Expect: DBE filter rejects everything
    and the run says so rather than returning the full list.

## Nulls (must return the exact baseline)
N1. Zero constraints (no ring count, no composition restriction) must return
    exactly the full measured list, |list| == 19706 for acetone.
N2. A constraint already known to be satisfied by the whole list (DBE >= 0)
    must return the list unchanged, element for element.

## Pass criteria
- Every number reported in SUMMARY.md traces to a file in results/.
- No unique structure is claimed. The deliverable is a shortlist with a
  stated reduction factor and the n at each stage.
- Any control firing on real data stops the run.

## Amendments (appended, originals not edited)
- 21:30 EST: C2 RETIRED as undetectable by construction. DBE = rings + pi
  bonds is symmetric under swapping the two arguments, so a swap of those
  two labels cannot be detected by any DBE check. Replaced by C2b.
- 21:30 EST: C2b added. Ring-centre nearest-neighbour spacing must be
  ~2.46 Angstrom (fused-hexagon spacing); a scan whose extracted spacing is
  off by more than 25 percent aborts. This is the detector C1 relies on.
- 21:55 EST, AFTER the first real-data run (which was at 21:38): the
  threshold-stability sweep was added. It is therefore NOT part of the frozen battery and must not be read
  as a pre-registered control. It is a diagnostic, designed once the first
  real run returned 147 rings for a molecule that cannot hold ten. Its strict
  level (agreement over 4 consecutive thresholds) was chosen first; the loose
  level (2 consecutive) was chosen afterwards, because the plants cleared 2
  but not 4. Both levels are reported, and the loose one is openly described
  as set to the plants.
- 22:00 EST, later still: two further controls were added after a reviewer
  pointed out that the plants had never been pushed through the preprocessing
  the measured frames receive, so the comparison was not controlled. The new
  controls are (i) the plants through that preprocessing and (ii) a frame of
  pure substrate noise containing no molecule. Both are diagnostics added after
  the fact, not pre-registered controls, and both changed the conclusion: the
  over-counting is caused by our own preprocessing, not by the measured data.
