# Reproducibility and provenance

The [Level 3 launcher](solve.py) estimates 52 properties of a simulated electron microscope. The saved practice comparison, the analytical example and the metered simulator run answer different questions. [Choose a starting point](START-HERE.md).

## What the checks establish

| Record | What can be checked here | What remains outside the check |
|---|---|---|
| [63 practice instruments](science/CONFIRMATION.md) | Nine aggregate files, acquisition counts, eight methods, component scores, paired differences and decision criteria | Individual images, subject-level forecasts and new bootstrap draws |
| [Identification classes](evidence/identifiability/README.md) | Cross-tabulations against the organizer’s 87-setting nominal design | Which labels would hold with identical acquisition settings and priors |
| [Analytical example](tests/detached.txt) | Two fits using 102 manufactured summaries, including one missed position interval | How often that failure occurs on new instruments |
| [Launcher tests](SOFTWARE.md) | The executable digest and recorded outcomes on a single repeated public fixture | Performance on hardware or hidden competition instruments |

The 63-instrument comparison used one sequence of 102 simulated images per instrument, billed at 51 units. The seven alternatives reused those measurements. After a supervising process stopped, six workers completed the original records. The team reconstructed the combined forecast record before grading. No instrument was replaced or measured again. The [recovery and grading account](evidence/recovery/METHODS.md) explains the conservative CPU charge and the separate environment correction.

## File identities

Run these read-only checks from `study/` with CPython 3.12, assertions enabled and no extra packages.

~~~sh
python3.12 -IBS check_package.py
python3.12 -IBS verify.py --quick
python3.12 -IBS tests/test_saved.py
~~~

- [PACKAGE.sha256](PACKAGE.sha256) covers the files listed for this study directory. The [software manifest](software.sha256) and [solver inventory](solver-inventory.json) identify the implementation and its dependencies separately from the guides.
- The [aggregate manifest](evidence/recovery/aggregate.sha256) covers the nine numerical exports. The historical [completion record](evidence/recovery/complete.sha256) also identifies withheld artifacts. Only the aggregate manifest can be checked in full from this folder.
- The [notebook record](tests/notebook.json) and [software tests](VERIFICATION.md) describe the tested interpreter, dependency sets and saved outputs. The [figure guide](science/EVIDENCE.md) identifies the inputs behind each plot.

## Interpreting a new run

For a public practice run, preserve the true process exit status, standard error and independent final server information. A saved checkpoint can survive an accounting failure. A successful receipt verifies structure and cost, while positional accuracy requires an independent comparison. See [Level 3 simulator](README.md#level-3-simulator).

[Research contributions](../CONTRIBUTIONS.md) · [Contributors, AI assistance and software notices](ATTRIBUTION.md) · [Earlier practice panels](science/HISTORY.md)
