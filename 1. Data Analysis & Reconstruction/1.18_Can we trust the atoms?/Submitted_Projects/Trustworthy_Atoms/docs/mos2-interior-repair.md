# Recovery of three weak interior peaks in MoS₂

**Modality note.** The visual crops from Zenodo 11065629 are HRTEM, as described in the [source paper](https://pubs.acs.org/doi/abs/10.1021/acs.nanolett.4c02391). Their results are separate from the STEM validation.

The three remaining visual marks in crop 2000-1000 are at (51,31), (38,54) and (65,55). A finer three-pixel local-maximum scan revealed weak maxima near all three positions. The previous narrow-scale detector still applied a column-spacing exclusion during candidate discovery. It missed weak maxima within the broader footprint of neighboring peaks. For (38,54), the estimated position also straddled the two-pixel scoring limit: the centroid was just over two pixels away, while a three-by-three quadratic fit located the maximum 1.88 pixels away.

The new experimental path separates local peak discovery from the physical-spacing check. It uses two narrow Gaussian scales (0.016 and 0.023 nm), a normalized intensity floor of 0.28 and one-to-one agreement within one pixel. Candidates must be supported by surrounding columns. Quadratic localization is used only when the fitted Hessian is negative definite and the offset stays within one pixel. A final spacing check guards against duplicates introduced during refinement. Existing coordinates are preserved.

## Frozen check

| Panel | Edge repair matches / unmatched | Interior repair matches / unmatched |
| --- | ---: | ---: |
| Two development crops | 49 / 0 | 52 / 0 |
| Two unseen crops | 47 / 0 | 48 / 0 |

The fresh crops are separate nonoverlapping fields of view from the same monolayer TIFF used in development. Their visual reference was transcribed by the assistant before running either detector and committed with the algorithm. It was never used to adjust the rule. The additional match is evidence for this small check only. The visual annotations have no human adjudication. [Image archive and author code](https://zenodo.org/records/11065629)

The search did not verify a suitable open dataset of new MoS₂ images with fully human-placed atomic column coordinates. The autonomous fabrication paper describes a small hand-labelled classification support set, and the 4D-STEM charge study describes identifying positions from ADF intensity. Neither supplies verified complete human localization labels for this check. [Fabrication annotation methods](https://www.nature.com/articles/s41524-026-02025-w) · [4D-STEM methods](https://www.nature.com/articles/s41467-023-39304-9)

```sh
PYTHONPATH=src python -m atoms_challenge.mos2_visual --interior-repair \
  --archive data/raw/mos2-author-source.zip \
  --annotations results/mos2-visual-crops-interior.json --out outputs/mos2-interior-fresh
```

On the 68 previously examined Dynamic STEM-EELS views, the new rule raised recall from 45.56% to 51.03% but increased unmatched predictions from 1,477 to 5,300. Precision dropped from 95.43% to 86.70%. The result fails the project requirement of maintaining precision across this cohort. Keep interior recovery as a selectable experiment. The existing detector remains the default.
