# Data sources and attribution

No microscopy data are committed. Original data retain their authors' rights. Cite the Zenodo release and its associated paper whenever presenting results.

## Synthetic demo

`holo_challenge.synthetic` creates procedural 128 × 128 interference images with known phase and independent Poisson object/reference observations. Use these small scenes for comparisons with known phase; their noise model is not calibrated to a physical electron dose. All realizations of a scene stay together in validation or test.

## Small public vacuum dataset

- Record: [HoloDenoiser data, Zenodo 22226804](https://zenodo.org/records/22226804).
- File: `Extracted.zip`, **81,701,665 bytes**, published MD5 `ed00d823c67b175900d57e94dfe75abc`.
- Download: `https://zenodo.org/api/records/22226804/files/Extracted.zip/content`.
- Licence: **CC BY 4.0**; cite the original creators through the release's citation export and the associated [HoloDenoiser paper](https://advanced.onlinelibrary.wiley.com/doi/10.1002/advs.77380?af=R).

The archive contains 78 LZW-compressed float32 TIFFs, each 512 × 512. Filename groups are `Counting-dose10`, `Counting-dose20`, `Linear-dose10`, `Linear-dose20`. Within each group, object/reference labels are matched only at the same exposure label. Both `obj/ref` and `ob/re` conventions are handled explicitly. There are 38 complete filename pairs. `Linear-dose20` contains only reference images at exposure labels 0.2 and 0.8; these are recorded under `unpaired` and excluded from pairing. Filename-derived labels are not a substitute for validated acquisition metadata.

Preparation validates exact archive size/MD5, rejects unsafe paths and oversized archives, checks ZIP CRCs, decodes every image and records SHA256 per TIFF. A local original archive can be passed with `--archive`; checks remain mandatory. Download uses the public API file endpoint because the browser-style URL can return 403 in some environments.

The notebook selects the `Counting-dose10` exposure 1.0 object/reference filenames. The strongest non-DC reference FFT peak in the right half-plane is a **suggested** sideband. Inspect the spectrum and aperture before interpreting phase. The starter detects carrier (-73, 14) bins and uses radius 12. Integer carrier estimation, finite-window effects and simple unwrapping limit quantitative interpretation. The map is an exploratory vacuum reconstruction; no repeated-frame confidence interval is inferred from it. Do not concatenate different exposures or detector groups and treat them as independent repeated acquisitions of one stationary experiment.

## Larger optional ER-C releases

- [YIG hologram stacks, Zenodo 15222400](https://zenodo.org/records/15222400), **CC BY 4.0**. Acquired on ER-C Titan HOLO in field-free Lorentz mode with double biprism and K2 counting. Acquisition grouping, reference structure and temperature matter: a temperature series cannot be treated as repetitions of an unchanged specimen.
- [Magnetite holography, Zenodo 21108532](https://zenodo.org/records/21108532), **CC BY 4.0**. Includes raw object/reference stacks for one magnetic state and processed results for two states. Raw data for both states are needed to propagate uncertainty through complete magnetic/electrostatic separation. Processed maps are reference reconstructions, not exact ground truth.

These additional datasets require custom importers. The supplied downloader handles the vacuum archive; the sequential scorer uses the synthetic scenes described above.

## Research and software context

- [HoloDenoiser](https://advanced.onlinelibrary.wiley.com/doi/10.1002/advs.77380?af=R): physics-informed denoising and weak-signal phase precision. Data rights do not automatically license accompanying code; check that repository's licence before reuse.
- [Noise correlation and phase resolution in electron holography](https://www.sciencedirect.com/science/article/pii/S0304399126001361): reconstruction-induced correlation and quantitative measurement uncertainty.
- [Live drift correction and automated hologram acquisition](https://www.sciencedirect.com/science/article/pii/S030439912500018X): relevant acquisition precedent.
- [LiberTEM-holo](https://github.com/LiberTEM/LiberTEM-holo), **GPLv3**, and its [reconstruction tutorial](https://libertem.github.io/LiberTEM-holo/usage/reconstruction.html). An optional mature reconstruction path. This starter is independently written and does not bundle its code.
