# LaminaScope

Automated segmentation and quantification of the alveolar basement membrane (BM) in lung electron
microscopy images, with features linked to the published literature through the Valency MCP.

**Research use only, not a diagnostic device.**

![LaminaScope measuring a basal lamina](docs/example_view.png)

## Why

The BM changes shape in many diseases, but quantifying it in EM still relies on slow, observer-dependent
manual stereology (Hsia et al., 2010), which does not scale to volume EM such as SBF-SEM. Collagen fibres,
cell membranes and preparation artefacts that resemble BM make automation hard (Chan et al., 1993).
LaminaScope segments the alveolar BM in human lung TEM and SBF-SEM images, measures its morphology, and
places the findings in the context of published pathology.

## What it measures

| Feature | Rule |
|---|---|
| Thickness | distance between the two traced lamina edges |
| Thickening / thinning | ≥ 1.5× / ≤ 0.6× the reference thickness over ≥ 150 nm |
| Continuity, gaps | intact length / (intact + gaps); gaps per 10 and 100 µm |
| Infolding | sharp turn or wavy course |
| Reduplication* | second dark line inside the band for ≥ 200 nm |
| Multilamination* | ≥ 3 parallel bands within 450 nm |
| Lamellation* | strands that split and rejoin within 3 µm |
| Electron-dense deposit* | compact dark mass at least half inside the band |

\*Experimental: not yet confirmed on real tissue for lack of training data.

## How it works

- **Detection:** a 2D U-Net (PyTorch, four levels, group normalisation) proposes where the basal lamina
  lies. Trained on nine annotated human lung TEM images at 6 nm/pixel with weighted BCE + Dice loss,
  down-weighting unannotated pixels. Four-fold cross-validation split by tissue region: 75 % of the
  annotated centre line recovered within 50 nm. The band is filtered by confidence and shape and can be
  corrected by hand.
- **Measurement:** grey-value profiles are sampled across the centre line on the original image, and
  dynamic programming traces both lamina edges, giving the segmentation mask, thickness, continuity, gaps
  and flags.
- **Literature (Valency MCP):** detected features become searches over PubMed and preprints. Results show
  DOI and the best-matching abstract sentences, and can be saved into the report. Only search text leaves
  the computer, and every citation comes straight from the index.

## Run

Python 3.11 with numpy, scipy, pandas, h5py, Pillow, networkx, scikit-learn and Tk (PyTorch for Detect).

```
python run_laminascope.py                       # empty window
python run_laminascope.py image.nxs             # .nxs, .tif or .png
python run_laminascope.py stack_folder          # SBF-SEM stack
```

Open → Detect or paint the band → Measure → review flags → export PDF / CSV / masks. The literature
side bar needs a free Valency account; the token is stored in `~/.laminascope/valency.json`.

Retrain the detector: `python train_detector.py <annotated_data_folder>`.
Tests: `python tests/test_synthetic.py`, `python tests/test_literature.py`, `python tests/test_pdf.py`.

## Limitations

- Thickness is stable against how the band is drawn (≤ 7 nm change), but has not been compared with expert
  measurements. Gap detection misses about 4 in 10 erased stretches.
- No flag has been confirmed by a pathologist. All data come from one lung specimen.
- In SBF-SEM, point-by-point thickness is not reproducible between slices; only the median is usable.

Details: `docs/validation.json`, `models/training_report.json`.

## References

- Basset et al., 1986; Fukuda et al., 1987: BM morphology in disease.
- Chan et al., 1993: preparation artefacts in EM.
- Chang & Chaudhuri, 2019: BM disruption in breast cancer invasion.
- Hsia et al., 2010: stereology in lung morphometry.
- Junqueira & Carneiro, 1986: BM ultrastructure.
- Vaccaro & Brody, 1981: the alveolar blood–air barrier.
