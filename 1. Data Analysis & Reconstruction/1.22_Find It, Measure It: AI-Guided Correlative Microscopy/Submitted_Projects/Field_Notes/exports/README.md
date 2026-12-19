# Can the supplied maps support the next measurement?

A local methods supplement for the three Quantum Design sample exports in Microscopy Hackathon 3, challenge 1.22. The user supplies authorized copies of the exports. This folder contains analysis code only. It carries no images, example scores, reference results or fitted position table.

## Run from this directory

Use the unmodified open-format exports in the supplied arrangement. Provide the directory that contains `Brass`, `Polymer` and `Superconducting_Wire`. Keep all results local. The original proprietary viewer and acquisition files are unnecessary.

    python -I -B check_exports.py --data "D:/path/to/your/local/exports"

The program prints a JSON result. Add `--inventory` to include the exact relative input names and local fingerprints for comparison on the same approved workstation. A fingerprint generated from local files records what you used. It does not authenticate their source. Only run this on the expected exports from a trusted source. Do not use optimized Python. The reference environment is CPython 3.12.6, NumPy 2.1.1, SciPy 1.14.1 and Pillow 13.0.0 on Windows. Dependencies are external.

## Read the output

- **Brass.** The analysis reconstructs the displayed copper and zinc maps from the native element grids using the supplied extents. A match at stored precision checks the interpolation convention. It does not establish registration. In each of sixteen 128 by 128 windows, only complete native footprints contribute. The first proposal uses mean copper signal. The second requires full stage-mask support for at least four fifths of the native samples in a window. Both allow three slots. Smaller row-major identifiers resolve equal scores. Inspect any lost locations and empty slots. A supported copper signal is not a measured concentration or a confirmed rough site.
- **Polymer survey.** Each of two fields uses the same four image cues to select three regions before scoring the mechanical channels. For each of nine shifts, compare the sum of selected ranks with the proportional all-window mean, separately for topography, stiffness and adhesion. A low rank in either pass limits the result. These are repeated checks on the same images.
- **Polymer geometry.** Fit a single-axis response and a two-axis response to the saved shape reconstruction on four guarded corner patches. A fit must pass the existing corner checks. Map sixteen windows to the processed AFM passes by saved nominal coordinates only. Inspect both axes and both directions. Compare with zero slope and the supplier reconstruction. Each direction and control uses the same central mask. An offset is in BSD pixels, applied to the target sampling grid. The neighboring controls are diagnostic and cannot be used to select a new registration. A null component correlation indicates insufficient variation or samples. This test deliberately uses the ordinary processed AFM height, separate from earlier historical FIRE window tests.
- **Wire.** The four elemental gradients locate a candidate region in the 60 micrometre field. Compare filter width, channel omissions and relative gains. A stable region can still have an unstable peak. Missing overlap values mean that the leading region changed. Do not simply transfer its position to a smaller field.

## Limits and attribution

The program assumes the original channel names and dimensions, positive raster axes, micrometre units for polymer heights, and equal scan angles for the nominal comparison. It uses the delivered layer order and makes no automatic correction for drift, rotation conventions or a reversed pass. A local failure is a reason to check the inputs. It cannot certify aligned pixels or true performance on other materials. The reference study uses a different, synthetic success criterion. No score from that study is computed here.

Quantum Design USA supplied the challenge and experimental exports. This is SciencesLoop local research code. The earlier project supplied the survey, two-axis estimator, geometry guards and perturbation tests. The lead set the scientific goals and review requirements. OpenAI Codex assisted with implementation, testing and documentation. Source rights and permission to share results need separate review. No instrument, service, account or language model is required at runtime.
