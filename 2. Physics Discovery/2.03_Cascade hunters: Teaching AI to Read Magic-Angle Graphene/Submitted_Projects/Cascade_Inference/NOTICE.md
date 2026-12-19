# Attribution and reuse

## Project material

The Cascade Hunters team developed the four inference approaches, evaluation harness, analysis and release tools in this repository. The [research archive](notes/README.md) records contributions by method and phase. No repository-wide license for the team's original code, text or graphics has been granted here. The upstream license below covers upstream material only.

## Software

The [Cascade Hunters starter](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) supplies the data loader, forward model, reference matcher and scorer. Our indexed simulator adapts its pseudo-experiment recipe. We thank Andrey Ustyuzhanin, Tim Wehling, Alexander Lichtenstein and Lorenzo Crippa for the challenge. The [upstream notice](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/LICENSE) is reproduced below. Dependencies are installed separately from [the lockfile](uv.lock) under their respective terms.

## Data and figures

The [pinned dataset card](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/blob/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/README.md) and each source README govern their own inputs. The repository contains derived summaries and original graphics. It does not distribute the input files, a trained model or submission CSVs.

- **Simulation.** Omniscale AI's generated IPT library and pseudo-experiments are identified as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We simulated calibration changes and measurement distortions, extracted features, fit predictors and plotted aggregate errors. See [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt), [Călugăru et al.](https://arxiv.org/abs/2303.03429) and [Rai, Crippa et al.](https://doi.org/10.1103/PhysRevX.14.031045).
- **Reference theory.** Lorenzo Crippa, University of Hamburg, supplied the [CT-QMC spectra](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/blob/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/theory/qmc/README.md). Credit [Rai, Crippa et al.](https://doi.org/10.1103/PhysRevX.14.031045) and [Datta et al.](https://doi.org/10.1038/s41467-023-40754-4) for the eight-band comparison. We report derived peak statistics and correlations. Confirm rights separately before redistributing spectra.
- **STM.** The three source READMEs identify the following datasets as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The organizers converted and sorted the measurements, including conversion of bias to mV. We normalized, smoothed and compared spectral maps and plotted derived peak trajectories and fit statistics. [Processing details](notes/phase4/methods.md) · [Figure captions](figures/curated/phase4/README.md)
- **Other sources.** Xiao 2026 and Yu 2022 were shared specifically for the hackathon. We excluded these modalities from the fit. Do not redistribute their files without the authors' written permission. A full local challenge snapshot includes these files.

| STM source | Paper | Data |
| --- | --- | --- |
| Wong et al., Fig. 1c, two resolutions | [Nature 582, 198–202 (2020)](https://doi.org/10.1038/s41586-020-2339-0) | [Zenodo 3653524](https://doi.org/10.5281/zenodo.3653524) |
| Oh et al., Fig. 1c | [Nature 600, 240–245 (2021)](https://doi.org/10.1038/s41586-021-04121-x) | [Zenodo 5722484](https://doi.org/10.5281/zenodo.5722484) |
| Choi et al., Fig. 4a | [Nature Physics 17, 1375–1381 (2021)](https://doi.org/10.1038/s41567-021-01359-0) | [Zenodo 5173159](https://zenodo.org/records/5173159) |

## Cascade Hunters starter license

```text
MIT License

Copyright (c) 2026 Andrey Ustyuzhanin and the cascade-hunters contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The data (https://huggingface.co/datasets/omniscale-ai/cascade-hunters) are not covered by this licence;
each dataset keeps the licence of its source.
```
