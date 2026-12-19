# Trustworthy electron holography · sources and contributions

This project addresses [challenge 3.20](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/3.%20Active%20Experiment/3.20_Trust%20the%20field/3.20_README.md), proposed by Bashir Kazimi. The terms below apply to the named components. No license is granted here for the package as a whole.

## Challenge software and numerical models

- Bashir Kazimi and contributors, [Trustworthy Holography starter](https://github.com/DL4EM/michack3-trustworthy-holography/tree/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17), 2026, MIT. Keep the full [copyright and permission notice](STARTER-LICENSE.txt) with all copies. [starter.py](holography/starter.py) is the upstream `core.py` under a local filename and [synthetic.py](holography/synthetic.py) is the upstream generator. Both match the pinned source byte for byte. The [evaluation protocol](https://github.com/DL4EM/michack3-trustworthy-holography/blob/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17/docs/evaluation.md) defines the fixed-resolution comparison.
- The sequential policies, physical fits, temporal residual correction, display diagnostics and package interfaces are project work. The [scheduled tree and quadratic fits](science/FORECASTS.md) use simulated training histories and separate refusal calibration. [Stored coefficients and cutoffs](holography/stopping/_pins.py) fix those models for replay. The fitted tolerance for matching the starter report count is a separate control.
- The [motion parameters](holography/motion/_pins.py) include temporal fits from 1,920 simulated training histories spanning three laws. The upper-tail tile model used 640 additional simulated training fields spanning the starter and three propagated-wave laws. The ranker failed its reporting screen. Its scores cannot authorize quantitative display. [Toy fixtures](holography/fixtures.py) are deterministic illustrations. The separate [transfer demonstration](../motion-check/README.md) uses project-trained weights and physical controls. No third-party pretrained network or raw measured stack is bundled.
- The [CLI](requirements.txt) uses external NumPy, SciPy and Pillow. The [3.12 notebook environment](requirements-notebook-312.txt) and [3.14 notebook environment](requirements-notebook.txt) have separate pins. Use one environment at a time. The distributions retain their own licenses and bundled-component notices.

## Experimental sources and changes

**Vacuum references.** Luo Ye, [*Holograms*](https://doi.org/10.5281/zenodo.22226804), Zenodo 22226804, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [associated paper](https://doi.org/10.1002/advs.77380) lists Ye Luo et al. The [diagnostic](holography/reference/luo.py) matches object and reference images by exposure label within detector group, filters a Fourier sideband, unwraps phase and compares changes in spatial correspondence. Repeated processing of 38 pairs uses 76 images. Two unmatched references are excluded. The pairs do not establish independent repeat measurements of one stationary scene.

**Magnetite.** Alexander Clausen and Malika Khelfallah, [*Off-axis electron holography stacks and reconstruction results*](https://doi.org/10.5281/zenodo.21108532), Zenodo 21108532, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [derived reference tables](science/reference/README.md) use one session of 30 object and 30 reference frames. Changes include aperture filtering, amplitude registration, alternate Fourier origins, phase integration and half-stack contrasts. The [comparison figure](../docs/origins.png) adds false color and outlines the two measurement regions. This processing check identifies sensitivity to origin choice. It cannot establish magnetic polarity or independent phase truth.

Include the relevant creator, title, source, license and processing changes alongside derived figures or in linked credits. No endorsement is implied. Independent bounds on differential tilt and appropriate physical calibration remain necessary.

### Preparing the external vacuum diagnostic

Obtain an authorized local copy of `Extracted.zip` as described in the [starter data notes](https://github.com/DL4EM/michack3-trustworthy-holography/blob/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17/data/README.md). The expected size is 81,701,665 bytes and the published MD5 is `ed00d823c67b175900d57e94dfe75abc`. With the pinned upstream checkout in `STARTER` and the local archive path in `ARCHIVE`, run the following commands in `study/` from the [numerical environment](README.md). Use a fresh local directory for the prepared images and results. This optional path is separate from the offline replay.

```sh
VACUUM="$(mktemp -d)"
python -IB "${STARTER:?}/src/holo_challenge/download.py" --archive "${ARCHIVE:?}" --output "${VACUUM:?}/input"
python -IB run.py public "${VACUUM:?}/input" "${VACUUM:?}/diagnostic"
```

The diagnostic requires the original `manifest.json` with SHA-256 `d5fc9b8b2f6ab6f03378c156e4b3cb59b9d1d44123640cfdd994e72fbed19041` and the matching `Extracted` folder. Stop if access or a check fails. The original source check verified the public citation metadata and upstream preparation code. An anonymous [archive request](https://zenodo.org/records/22226804/files/Extracted.zip?download=1) on December 16 returned all 81,701,665 bytes and matched the published MD5. The SHA-256 was `36c8d2dbd465805d264d6f9e285920168246936c127126b7fec4ad7481383abb`. Some header requests failed. This access check streamed bytes only. It did not decode or redistribute the images. No measured-data result should be inferred from the synthetic examples.

Scientific plots use Matplotlib with DejaVu Sans. The SVGs contain glyph outlines. The [DejaVu notices distributed with Matplotlib 3.10.8](https://github.com/matplotlib/matplotlib/blob/v3.10.8/lib/matplotlib/mpl-data/fonts/ttf/LICENSE_DEJAVU) identify Bitstream, Inc., Tavmjong Bah and the DejaVu changes.

## Research contributions

[Author’s acknowledgment and experimental scope](../CONTRIBUTIONS.md)

The team had no access to experimental equipment. The recorded examples reanalyze existing data. Acquisition savings and recovery counts describe simulations only.
