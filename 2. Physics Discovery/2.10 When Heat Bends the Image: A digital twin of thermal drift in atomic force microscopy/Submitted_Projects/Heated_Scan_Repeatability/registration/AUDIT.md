# Independent checks on the sealed external study

[Summary and figure](README.md)

## What lets adjacent cycles count

All three pairwise shifts in a consecutive triplet must exist. The direct shift and the sum of the shorter shifts must agree within three pixels separately on the full image and the two sets of strips. Each weakest-to-strongest curvature ratio must reach 1/9. A candidate must agree with each estimate within four pixels per axis. Count each distinct adjacent link once, including when two triplets share it. Report disconnected intervals separately. A complete path also requires the original fit to pass and the difference constraints to be feasible. In LSFO the 9→11 link alone cannot bridge the missing 9→10 comparison.

## What the bounds permit

* The [registered contact calculation](methods/held13.md) uses the full 3 × 3 neighborhood for erosion. The detector’s separate diagnostic uses the four neighbors sharing cell sides. Both reproduce. **If** half of LSFO's 12.7533 µm² eroded mask lies within 100 nm of actual contact, a fixed-orientation 2 µm square must span at least **0.270 µm on one axis**. A stationary field could explain at most 39.88% at that tolerance. LSMO's 2.3239 µm² supplies a zero lower bound. Its algebraic fraction limit of 2.189 is vacuous and caps at 100%. No measured contact fraction or confidence guarantee exists.
* **If** every triangle-backed link is accurate within three pixels per coordinate, the nominal square unions lie in 14.28–31.65 µm² for LSFO and 10.54–71.70 µm² for LSMO. Requiring that accuracy for all pre-fit links is inconsistent on LSMO. LSFO's all-link interval is 20.01–26.36 µm², or 19.24–27.36 allowing the stated within-scan motion. The [derivation of the spatial bound](GEOMETRY.md) and the [difference constraints](FINDINGS.md) make different assumptions. None equates surface wear with a contact union.

These checks reuse the line-time reader’s measured links, which favors agreement with its own solution. Shared features can mislead all three strip checks. Counts describe internal consistency on two serial recordings. They establish no gain in motion accuracy, calibrated risk, thermal attribution or hardware performance.

## Format intervention and independent verification

The [initial run](partial.sha256) stopped at the LSMO height header. The [continuation](methods/CONT13.md) allowed its documented constant 1.399859 V offset with unchanged span and sensitivity. Relative heights alone were used. LSMO remains exploratory. The LSFO prediction was byte-identical to the original. The [completion manifest](evidence/complete.sha256) and its nested hashes verified, including both predictions in the pre-overview ledger.

[audit.py](audit.py) independently reproduced all 20 method-by-material area and support records, both mask hashes, the erosion conventions, loop closures and conditional bounds. It reads release files and receipts only. [figure.py](figure.py) draws the figure without re-estimating a path or segmenting an image. Run from this directory with Python, NumPy and Pillow.

~~~sh
python3 -B audit.py
python3 -B figure.py
~~~

Adapted from Muzaffar Maksumov, Anton Kaus, Karin Kleiner, Felix Gunkel, Rüdiger-A. Eichel and Florian Hausen (2026), [Jülich DATA v1](https://doi.org/10.26165/JUELICH-DATA/PW9ZQQ), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Published removed-strip areas from [ChemElectroChem §3.4](https://doi.org/10.1002/celc.202500426). Display processing, mask outlines and consistency checks are independent adaptations.

## Portable checks

The portable script verifies the first LSFO prediction against both signed digests. The original terminal logs and duplicate prediction were omitted. From this directory, run `python3 -IB audit.py` to check the registration summaries, masks and geometry. The figure source uses the same data and requires Pillow.
