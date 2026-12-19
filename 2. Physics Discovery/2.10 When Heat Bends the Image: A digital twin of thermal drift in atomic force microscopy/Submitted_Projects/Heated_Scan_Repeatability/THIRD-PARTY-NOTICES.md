# Third-party sources and notices

[Challenge 2.10](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy) was proposed by Denis Alikin, University of Aveiro. This guide identifies source material and changes. It grants no rights, licenses or permission to redistribute the project, its dependencies or the source records. No endorsement by the original authors is implied.

## Recorded AFM data

The following source records are identified as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) in the accompanying provenance records. Keep the creators, source, license and modification notes with the relevant material.

- **Calibration approaches.** Janik Schaude and Tino Hausotte, [Dataset related to “Atomic Force Microscope with an Adjustable Probe Direction and Integrated Sensing and Actuation,” version 1](https://doi.org/10.5281/zenodo.7318734). The [calibration replay](calibration/README.md) includes unchanged compressed ZIP members from one recording. The [setup](calibration/data/setup.json) and [assessment](calibration/data/test.json) receipts describe the byte ranges. The analysis converts stage readings to nanometres, fits response crossings and compares sequential forecasts. The complete archive is absent. See the [measurement protocol](https://doi.org/10.1007/s41871-022-00143-9).
- **Repeated friction-force microscopy.** Muzaffar Maksumov, Anton Kaus, Karin Kleiner, Felix Gunkel, Rüdiger-A. Eichel and Florian Hausen, [replication data for in-operando friction force microscopy of epitaxial perovskites, Jülich DATA 1.0](https://doi.org/10.26165/JUELICH-DATA/PW9ZQQ). The [registration analysis](registration/README.md) uses derived heights, shifts, masks and support checks. For display, rows were line-corrected and clipped to ±8 nm. Removed-strip areas come from [the authors’ article, section 3.4](https://doi.org/10.1002/celc.202500426).

## Software and typefaces

The [thermal model](background/twin/replay/software/NOTICE.md) and [marker examples](marker-reader/SOURCES-14B.md) use synthetic measurements. The packages below are external dependencies. Their own distributions carry their full author credits, license text, exceptions and notices for bundled components.

| Component | Reference notice |
|---|---|
| CPython | [Python Software Foundation license and incorporated software](https://docs.python.org/3.12/license.html) |
| NumPy and SciPy | BSD-style notices and bundled-library terms in each installed distribution’s `LICENSE.txt` |
| Matplotlib | Matplotlib license in the distribution’s `LICENSE`. [DejaVu typeface notices](https://github.com/matplotlib/matplotlib/blob/v3.10.8/lib/matplotlib/mpl-data/fonts/ttf/LICENSE_DEJAVU) cover the plotting fonts. |
| Pillow | MIT-CMU and accompanying distribution notices |

The [full plotting environment](background/twin/replay/software/requirements.txt) also uses contourpy, cycler, kiwisolver, fonttools, pyparsing, python-dateutil, tzdata and packaging. Preserve the notices supplied with the actual distributions, including any bundled native libraries.

Some figures use locally available fonts. No system font license is granted here. TeX Live and Poppler are separate tools for rebuilding or checking documents. Optional preview generation uses Node.js and Sharp. Reading the supplied HTML or PDF files requires none of those build tools.
