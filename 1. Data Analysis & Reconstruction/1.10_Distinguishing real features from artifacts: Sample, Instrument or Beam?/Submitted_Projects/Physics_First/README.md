# Sample, instrument or beam? Physics first, then a twin-trained change detector

**Microscopy Hackathon 3, challenge 1.10** (TEM-view kit challenge 05, *sample, instrument or beam?*).
Solo student entry by Sakibul Islam Sazzad, University of Central Florida, Department of Electrical and Computer Engineering.

Something changed in a 5-frame TEM series. Was it the specimen moving as the stage log says (**sample**), the
microscope or detector (**instrument**), or damage from the beam (**beam**)? This entry decides in two steps
that a microscopist would recognize:

1. **Beam damage from physics.** UiO-66 is radiation sensitive. Graphene at 200 kV is above the carbon
   knock-on threshold (about 86 kV), and at 80 kV below it. Apoferritin in ice at more than 1.2 e/Å²/s has
   received about 10 e/Å² or more by the last frame, which is in the range where radiolysis shows.
   Au, Si and SrTiO₃ are never beam-damaged here.
2. **Sample against instrument from the images.** Undo the logged stage move, then look for what does not
   follow it: a residual shift (unlogged drift), a change in the power spectrum, which a translation cannot cause
   (focus or astigmatism step), and outliers that stay fixed on the detector (hot pixels, a line of different
   gain, a dead spot). A random forest combines the 10 features. It is trained only on **300 synthetic series
   that I made with the TEM-view twin**, half with no change and half with one of six instrument faults at a
   random onset frame. Because the classes are balanced, within each specimen the more likely half is called
   *instrument*.

- 2-page summary: https://docs.google.com/document/d/1nriyy5ZMemxy3VyCsUmWPcfK3EO7li2-Kvj-SOe9gAk/edit?usp=sharing
- Video (about 1 minute): https://drive.google.com/file/d/1sZqYBVg_lIpE-R7f9ErBOUoTmYf0sEvF/view?usp=sharing (also in `video/`)

## Results

On the 30 labelled dev cases, which were never used for training (official scorer):

| Method | All | Graphene + apoferritin | Final |
|---|---|---|---|
| always `sample` | 16.7 | 14.8 | 15.7 |
| public baseline (`baseline.py`) | 50.0 | 52.4 | 51.2 |
| **this work** | **80.0** | **83.3** | **81.7** |

All 10 beam cases are right. 10 of 16 sample and instrument cases are right; the misses are on SrTiO₃ and
apoferritin (2 each) and gold (2).

![Dev score](figures/fig1_dev_score.png)

![Beam damage from physics](figures/fig2_beam_physics.png)

On the synthetic series (out-of-fold, 5-fold cross-validation):

- Sample against instrument: 85.3 % correct. Graphene and apoferritin 97 %; Au, Si and SrTiO₃ 77–78 %,
  because the periodic lattice makes stage registration ambiguous by one lattice spacing.
- Caught: focus steps 100 %, astigmatism steps 92 %, unlogged drift 80 %, hot pixels 76 %, gain lines and
  dead spots 84 %. Series with no change are called *sample* 85 % of the time.
- **Knowing when it is not sure:** for 54 % of series the forest is confident (probability below 0.25 or above
  0.75), and these are 96 % correct. The rest are 72 % correct. `results/predictions_detail.csv` gives the
  probability for every case.
- **How many frames:** 3 frames give 60 %, 4 give 70 % and 5 give 85 %, partly because a fault that starts at
  frame 4 or 5 is not in the shorter series.
- **Bonus, kind and onset:** a second forest names the kind of instrument fault (67 % on synthetic, chance
  17 %), and the step with the largest change gives the onset frame (54 %). `results/instrument_kind_test.csv`
  lists both for the test cases called *instrument*.

![Synthetic checks](figures/fig3_synthetic.png)

## Pipeline

| Script | What it does |
|---|---|
| `s00_make_synthetic.py` | 300 five-frame series from TEM-view (pinned commit `54f8bba1`) for Au, Si, SrTiO₃, graphene (80 kV) and apoferritin, with the challenge's pixel sizes, stage steps and counts. Instrument faults: focus step, astigmatism step, unlogged drift, hot pixels, a gain line, a dead spot |
| `s01_features.py` | 10 features per series: residual drift after the stage log, detector-frame outliers (pixels, spots, lines), how much one step stands out, power-spectrum and anisotropy changes |
| `s02_classify.py` | Beam from physics, then the forest and the balanced assignment; writes `predictions.csv` |
| `s03_extras.py` | Synthetic cross-validation, frames needed, confidence, kind and onset |
| `s04_figures.py` | The three figures and the dev scores |
| `notebook.ipynb` | The whole analysis with outputs |

```bash
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026
ln -s /path/to/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data data
pip install numpy scipy scikit-image scikit-learn matplotlib
python s00_make_synthetic.py            # needs the TEM-view kit (about 10 minutes)
python s01_features.py data results/features.csv
python s01_features.py synthetic results/features_synthetic.csv
python s01_features.py synthetic results/features_synthetic_3frames.csv 1 3
python s01_features.py synthetic results/features_synthetic_4frames.csv 1 4
python s02_classify.py
python s03_extras.py
python s04_figures.py
```

The challenge data are not redistributed; link them from the kit as shown. The synthetic series are not
committed; `s00_make_synthetic.py` regenerates them, and their truth table is in `synthetic/TRUTH.csv`.

## Limits and assumptions

- The beam rules use the specimen, kV and dose rate. They are physical thresholds, but the apoferritin
  threshold was placed between the dev cases, so it is an assumption about where radiolysis starts to show.
- The balanced assignment assumes each specimen has as many instrument as sample cases, as the dev set
  does. Without it, the forest calls too many apoferritin series *instrument*: the real apoferritin
  series change more from frame to frame than the twin series I made.
- The detector model for hot pixels, gain lines and dead spots is my guess at the organizers' one, since
  TEM-view has none. A score on twin data is not proof that the method works on a real microscope.

All work was done during the official hackathon window (December 15–17, 2026).
