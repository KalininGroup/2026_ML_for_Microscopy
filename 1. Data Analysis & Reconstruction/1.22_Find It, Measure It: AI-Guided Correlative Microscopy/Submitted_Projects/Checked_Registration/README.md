# michack3-correlative

An entry for challenge 1.22, **Find It, Measure It: AI-Guided Correlative Microscopy**, of the
[Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(15-17 December 2026). The challenge and its data are by Jeff Gardiner and Satyam Ladva
(Quantum Design USA), measured on a FusionScope (correlative SEM, EDS and AFM).

## The problem

Can machine learning combine SE images, four-quadrant backscatter (BSD) signals, EDS and AFM
to find features, tell composition contrast from surface relief, estimate surface geometry
from fast electron signals, and recommend where the slow measurements (AFM, EDS) are worth
making? Three samples: two-phase brass, a PS/LDPE polymer blend, and an Nb3Sn superconducting
wire.

## What it does

The workflow measures and corrects the registration of all channels on the three samples,
splits contrast into composition and relief, assigns material classes, answers feature requests
with per-channel evidence, and recommends where to measure next, judged against simple
baselines. The method, all results and the limits are in the report:
[report.pdf](report.pdf) ([report.docx](report.docx)).

![Brass: slope magnitude from the backscatter quadrants (left) and from the AFM map as the data package aligns it (middle) and after the shift found by the slope fit (right). The cross marks the same pixel in all panels.](docs/figures/fig1_registration_brass.png)

With the corrected placement the instrument's saved backscatter height agrees with AFM at
r = 0.93 (0.26 before); it is too tall by a factor of 1.4 to 2, depending on the feature:

![Brass: saved BSD height, AFM height, and one against the other.](docs/figures/fig2_bsd_height_vs_afm.png)

Material classes, named by the mean of the channel they were made from (EDS for brass and the
wire, FIRE stiffness for the polymer):

![SE image and material classes for brass, the wire and the polymer fine area.](docs/figures/fig3_class_maps.png)

Measurement plans from the fast channels alone, against the plain SE variance, a random plan
and the best possible plan:

![Capture curves of the measurement plans; the vertical line marks the 20 % budget.](docs/figures/fig4_measurement_plan.png)

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"      # Python 3.12
# the data set: see docs/DATA.md (not part of this repo)
.venv/bin/pytest                                               # smoke tests, no data
```

## Running it (needs the data set, see docs/DATA.md)

```bash
export PYTHONPATH=src
BRASS=data/raw/FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass

# registration: the shift between AFM and SEM from the backscatter quadrants
python scripts/brass_slope_fit.py $BRASS                         # brass: shift (-28, 84) SEM pixels
python scripts/register_fields.py data/raw                       # the same fit on brass and both polymer fields
python scripts/register_extra.py data/raw                        # wire, brass EDS, polymer scans
python scripts/register_similarity.py data/raw --jobs 12         # search over rotation and scale

# saved backscatter height against AFM on brass: r = 0.26 without the shift, 0.93 with it
python scripts/brass_height_check.py $BRASS
python scripts/brass_height_check.py $BRASS --shift -28 84 --out outputs/brass_height_check_shifted.json
python scripts/brass_height_check.py $BRASS --shift -28 84 --blocks 3 --out outputs/brass_height_scale_by_block.json

# everything after registration
python scripts/build_stacks.py data/raw          # registered channels per field -> data/derived/stacks
python scripts/explain_contrast.py               # composition against relief
python scripts/classify_phases.py data/raw       # material classes
python scripts/find_features.py                  # feature requests with per-channel evidence
python scripts/find_features.py --field wire20 --request "Cu-rich regions with notable relief"
python scripts/recommend_measurements.py         # measurement plans against baselines
python scripts/make_figures.py                   # figures, data/derived -> docs/figures
```

Each script prints its numbers and writes them as JSON to `outputs/`.

## Layout

```
src/corrscope/     register, contrast, phases, features, recommend, figures (+ config, provenance, cli)
scripts/           one analysis per script
tests/             smoke tests on synthetic arrays
config/            run parameters
docs/              DATA (the data set and what is in it), figures
report.pdf, .docx  the report of the entry
```

## License

My code: [MIT](LICENSE). The data set belongs to Quantum Design USA and is not included; get
it from the official download linked in `docs/DATA.md`. Figures and processed arrays derived
from it are shown with Quantum Design's permission.

**AI assistance:** I used Claude Code (Anthropic) to assist with code development and data analysis. I directed the work and reviewed the resulting code, analyses and conclusions. I take responsibility for the final submission.
