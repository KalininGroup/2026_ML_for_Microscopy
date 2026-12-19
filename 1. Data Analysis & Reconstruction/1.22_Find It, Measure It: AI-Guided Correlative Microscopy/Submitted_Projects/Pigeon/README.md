<img src="pigeon.png" width="160" align="left">

# Pigeon · Find It, Measure It

[![Documentation](https://readthedocs.org/projects/pigeon-correlative-microscopy/badge/?version=latest)](https://pigeon-correlative-microscopy.readthedocs.io/en/latest/)

## Why "Pigeon"?
 
Pigeons are very good at seeing and at identifying visual patterns. In a study published in PLOS ONE ([Levenson et al., 2015](https://doi.org/10.1371/journal.pone.0141357)), pigeons learned to tell benign from malignant breast tissue images. Now we want to train our own "pigeon" to learn such patterns in microscopy images: look at the fast images and point where is worth a closer look. 

Pigeon uses fast SEM signals (secondary electrons, the four backscatter quadrants and EDS chemistry) to find candidate regions on a Quantum Design FusionScope sample. It labels what causes each region's contrast (composition, surface relief or both) and recommends the next measurement: a finer AFM scan, a slower EDS acquisition, or skip. Every recommendation records its evidence and uncertainty. Pigeon issues no stage commands; a human still have the last call.

**Full documentation: [pigeon-correlative-microscopy.readthedocs.io](https://pigeon-correlative-microscopy.readthedocs.io/en/latest/)**

## What it does

1. **AFM correlative pipeline** (`src/run_afm.py`, `src/afmflow/`): levels the AFM scan, measures its noise floor,
   places it on the SEM grid and checks that placement against SE, BSD and EDS. It then detects features, labels every
   candidate as *shape*, *composition*, *mixed* or *flat* and ranks the next measurements. It runs unchanged on brass,
   two polymer fields, an Nb₃Sn wire field and a 700 µm wire survey.
2. **Height from BSD**: reconstructs surface height from the four BSD quadrants and validates it against AFM on
   spatially held-out halves.
3. **Measurement planning** (brass): turns a requests into a frozen
   plan of target and exploration ROIs, then reveals EDS and AFM evidence afterwards. Replay and a budget-matched
   benchmark against simpler strategies come with it.

## Install

Requires Python >3.10

```bash
git clone https://github.com/tipiorgup/Pigeon_project && cd Pigeon_project
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Try it without data

```bash
python examples/synthetic_demo.py
python -m pytest -q -m "not data"
```

## Run on the FusionScope data

The datasets are not included. Download the
[Hackathon 3 – Quantum Design Challenge](https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&e=2&dl=0)
packages, unzip them into one folder, then:

```bash
export PIGEON_DATA="/path/to/unpacked-packages"
python src/run_afm.py --check                    # verify the data is found
python src/run_afm.py --fields brass --fast      # quick run of one field
python src/run_afm.py --out afm_out_pipeline     # all fields → REPORT.md + figures
```

The brass end-to-end run, the request planner, replay, benchmark and the material planner are described in the
[running guide](https://pigeon-correlative-microscopy.readthedocs.io/en/latest/running.html).

## Repository layout

```
src/
  afmflow/          library: config, io, core, pipeline, report, eds_bridge, planners
  run_*.py          command-line tools (AFM pipeline, brass preview, planners, replay, benchmark)
EDS/                brass EDS processing used by run_brass_preview.py
examples/           synthetic demo, no data needed
tests/              unit and field tests
Figures/            figures used in the documentation
AFM_test/afm_out_pipeline/   example AFM output for all fields
docs/               Read the Docs source
```

## Limitations

Results come from one previously inspected specimen per material. Registration and EDS stage units are not
independently verified; EDS values are relative signals, not concentrations; BSD and FIRE channels are uncalibrated.
On brass, no target met the joint EDS + AFM criterion under both AFM placements, and savings in microscope time or dose
have not been demonstrated. See [Evidence and limits](docs/PIGEON_EVIDENCE.md).
