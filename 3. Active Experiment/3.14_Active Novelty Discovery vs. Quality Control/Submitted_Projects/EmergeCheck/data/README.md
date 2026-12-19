# Data sources and access

## Challenge data · recorded PbTiO₃ (PTO)

Installing the pinned `mexpsimu==0.1.1` dependency supplies the three recordings below. The main notebook and benchmark load them by preset name, so the usual Python environment setup is sufficient. [MExpSimu 0.1.1](https://pypi.org/project/mexpsimu/0.1.1/) · [Challenge quickstart](https://github.com/yongtaoliu/notebooks/blob/main/mexpsimu_quickstart.ipynb)

| MExpSimu preset | Scan size | Spectroscopy grid | Voltage steps per spectrum |
| --- | ---: | ---: | ---: |
| `PTO_BEPS_1d3um` | 1.3 µm | 65 × 65 | 192 |
| `PTO_BEPS_1d7um` | 1.7 µm | 100 × 100 | 256 |
| `PTO_BEPS_3um` | 3.0 µm | 100 × 100 | 192 |

The policy reads the topography channel (`image`) and requests spectra at chosen pixels. The complete spectra cube and derived region masks are used by the evaluator. An explicitly marked ablation exposes `image2`, the mean spectral response per pixel. The manifest records the SHA-256 of each preset file under `preset_hashes`. [Simulator manifest](../results/full-revision/manifest.json)

**The `image` channel is probably not topography.** MExpSimu documents it as topography, and this project uses that name. The recordings suggest that it is the mean response amplitude of the same spectra. In all 24,225 pixels of the three maps, `image` is at least as large as the mean of `|spectra|`, and the two have a rank correlation of 1.000 on each map. This is what an amplitude average gives when `spectra` stores amplitude times the cosine of the phase. The origin of the channel is inferred from the data and has not been confirmed by its authors. If the inference holds, the channel carries information from pixels that the policy has not measured, and position is the only covariate free of it. Read every mention of topography in the code, reports and superpixel studies with this in mind.

Injected faults supply the artifact labels. Opening and switching-center masks derived from the recordings supply the reference regions. A recording without injection may still contain pre-existing artifacts. Replay normally returns the same spectrum at a given pixel, and repeat experiments model variability explicitly.

## Optional transfer data · PZT from Agar et al.

The independent public field is `Data.mat` (91.3 MB), record 1482091, version V0.2. The command below downloads the file and runs the transfer evaluation. The default cache is `data/external/pzt-1482091-Data.mat`, which is ignored by Git. You can use `--input PATH` in place of `--download` with an existing copy. The loader checks the published MD5 `fd5ef3a9c0dea46f2e40ff8e7cb2a90d` and records the SHA-256 in the transfer manifest. [Zenodo record](https://doi.org/10.5281/zenodo.1482091) · [Transfer manifest](../results/external/manifest.json)

```text
python -m micnovelty external --download --output results/reproduced/external
```

The `Loopdata_mixed` field has one 96-step cycle per pixel on a 60 × 60 grid. The replay exposes coordinates and requested curves. The corresponding voltage comes from `Voltagedata_mixed`. The `Acosarea_mixed` and `AcoscentV_mixed` maps supply the author-derived references. [External validation protocol](../docs/external-validation.md) · [Agar et al.](https://doi.org/10.1038/s41467-019-12750-0)
