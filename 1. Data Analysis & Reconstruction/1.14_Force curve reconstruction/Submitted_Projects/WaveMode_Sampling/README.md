# Finding the contact point in WaveMode force curves

Entry for challenges 1.15 ([contact point detection, 2 pages](docs/1.15_summary.pdf)) and 1.14
([force curve reconstruction, 2 pages](docs/1.14_summary.pdf)) of the Machine Learning for
Microscopy Hackathon 3, using Nanosurf's polymer data.

In WaveMode the tip taps the surface thousands of times a second and keeps ringing between
taps. We remove the ringing by inverting the cantilever's equation of motion with the
stiffness, resonance and Q stored in each file, then a small network reads the contact point
from the cleaned curve. It is trained on a simulation of the tapping tip across many surface
types, where the true contact point is known, and curves it is unsure of are flagged.

![A real curve before and after removing the ringing](figures/ringing.png)

## Main results

| | SBS-PS | PS-LDPE |
|---|---|---|
| Real data, forward-backward gap: ours / plain threshold | 0.51 / 2.67 us | 0.63 / 9.67 us |
| Simulation, surfaces never trained on: ours / threshold after ringing removal | 2.9 / 5.2 nm | 3.8 / 17.3 nm |

All nine files in Nanosurf's folder run through the same code. The summaries give the full
tables, the flags and the limits. [docs/valency.md](docs/valency.md) lists the closest earlier
work, found with the Valency MCP.

## Run it

Python 3.12 and `curl`. No GPU. About 8 minutes per file on a laptop.

```bash
pip install -r requirements.txt
python -m contact.fetch sbs_ps 8          # reads only the lines it needs from Nanosurf's Drive
python -m contact.fetch ps_ldpe_106 8
python detect.py sbs_ps 30000             # train, test, predict and flag
python detect.py ps_ldpe_106 30000
python compress.py sbs_ps                 # challenge 1.14
python compress.py ps_ldpe_106
python materials.py sbs_ps ps_ldpe_106    # compare adhesion groups and files
python figures.py                         # needs the other files too, see below
python docs/build_pdf.py                  # needs Google Chrome
```

Your own file: `python -m contact.fetch path/to/file.nhf 8`, then `python detect.py file`.

The other files are listed in `contact/fetch.py` (`sbs_ps_b`, `ps_ldpe_95a`, `ps_ldpe_95b`,
`ps_ldpe_96`, `ps_ldpe_104`, `ps_ldpe_106b`, `ps_ldpe_106c`); fetch 2 lines of each and run
`detect.py` on them before `figures.py`. The data belong to Nanosurf and are not copied here.

| File | What it does |
|---|---|
| `contact/wavemode.py` | the tapping-tip simulator and the ringing removal |
| `detect.py` | training, baselines, tests, flags, real-data predictions |
| `compress.py` | rebuilding curves from fewer points |
| `materials.py` | comparison across adhesion groups and files |
| `results/` | the numbers quoted in the summaries |

## Limits

- Real curves have no true answer. We show that readings repeat, not that they are correct.
- Forces are relative: there is no free-swing recording to pin the baseline.
- Heights use the static sensitivity, without the photothermal position calibration.
- The surface model is an effective one and we report no moduli.
