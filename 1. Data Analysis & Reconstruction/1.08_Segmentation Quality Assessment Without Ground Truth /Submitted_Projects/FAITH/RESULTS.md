# FAITH results

Fidelity Assessment using Image Tests and Heuristics

Start with the top-level README for the reusable command. The ZIP contains
source, its synthetic control test, dependencies, and audit output derived from
the public challenge inputs. The bundled 3D example contains a public CryoET020 crop and eight supplied candidate masks. Source and coordinates are in README.md. Reference labels and answer keys are kept out of the package.

## Challenge outputs

- results/ranking.csv: one column named file, highest edge-evidence score
  first within each case. Use coverage-by-case.csv to identify case counts.
- results/metric-ranks.csv: separate rankings and scores for each check.
- results/review-locations.csv: up to five boundary review locations per mask,
  ranked by priority. These files use coordinates relative to the scored
  image or 3D window, not global tomo coordinates. The single-case CLI
  returns original-image coordinates instead.
- results/coverage-by-case.csv: exact scope by case.
- results/coverage.json: case and mask counts by modality. The per-case
  file is authoritative for window extent.
- results/checks.json: validation summary kept distinct from mask scores.

## Coverage and interpretation

SEM: 169 images, 676 predictions, full image planes. Placenta CT: 20 volumes,
200 predictions, sampled windows, not full-volume audit. Most CT cases use
40 x 256 x 256 central windows. WL006 and WL007 use full-width XY at native
resolution for zero-based Z sections 12–35 inclusive; earlier center windows
had no usable boundaries for some masks, so a shared alternative was used for
all candidates in those two cases. CryoET: 20 locally available cases and
51 predictions from the partial local archive, using the same center-window
policy. The complete public set contains 47 tomograms; this CSV does not
claim complete CryoET coverage. The separate video shows eight predictions
from a public CryoET020 crop; that example is not an extra row in this batch.

The overall score measures image-supported boundary fit, not segmentation
accuracy. Rankings compare masks of the same image or volume. For expert
triage, inspect strongest flags first within each mask; keep unscorable
inputs visible, not at the bottom of a made-up quality ranking. The optional
experiments described in the project summary are not enabled in this build.

See [DATA-SOURCES.md](DATA-SOURCES.md) for dataset credits and reuse terms.

