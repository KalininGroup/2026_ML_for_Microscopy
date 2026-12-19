# michack3-tem-align

An entry for challenge 3.8, **Autonomous TEM/STEM Alignment**, of the
[Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(15-17 December 2026). The challenge and its digital twin,
[TEM-view](https://github.com/Advanced-EM/TEM-view), are by Roberto dos Reis.

## The problem

A microscope starts misaligned, and its knob readings no longer show the true optics. One
function, `align(tem, task)`, has to fix it from what the microscope shows:

| Task | Hidden | Budget | Score (0-100, from the true optics) |
|---|---|---|---|
| `tem-focus-stig` | defocus and two-fold astigmatism | 60 acquisitions, 2 min | phase error at the point resolution against Scherzer focus |
| `corrector-ronch` | C1, A1, B2, A2, C3, A3 of a probe corrector | 150 acquisitions, 5 min | largest phase error inside 30 mrad |

The leaderboard is the mean of the two, on secret seeds. The public baseline scores about 94
on the first task and 0 on the second.

## Result

On 50 hold-out seeds (1001-1050), scored once with the kit's own scorer on CPU:

| | TEM | Corrector | Leaderboard |
|---|---|---|---|
| Kit baseline | 93.8 | 0 | 46.9 |
| This entry (`submission/align.py`) | 100 | 100 | 100 |

![Hold-out scores](docs/figures/scores_holdout.png)

- **Corrector:** a small CNN reads the ten residual aberration values from five Ronchigrams
  at different defocus; a loop of acquire, predict, correct reaches a full score in three or
  four rounds (15 to 20 of 150 acquisitions).
- **TEM:** the microscope's CTF fit has a defocus error and reports astigmatism that is not
  there, both fixed functions of the true defocus; a lookup table removes them.
- **Limits:** the simulator is deterministic and noise-free, and the lookup table calibrates
  this simulator's fitter. Neither result is yet a statement about a real microscope.

![The Ronchigram of one episode at the start and after each correction](docs/figures/ronchigrams_by_round.png)

Report (2 pages): [report.pdf](report.pdf), also as [report.docx](report.docx). The submitted
file is [`submission/align.py`](submission/align.py): one self-contained file with the model
weights embedded.

Reproduce the table (CPU, needs torch and the upstream checkouts, see Quick start):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/temalign evaluate submission/align.py --seeds 1001-1050
CUDA_VISIBLE_DEVICES="" .venv/bin/temalign evaluate external/TEM-view-hackathon-2026/challenges/02-auto-alignment/baseline_submission.py --seeds 1001-1050
```

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"      # Python 3.12
# upstream checkouts at the pinned commits (not part of this repo): see docs/DATA.md
.venv/bin/pytest                                               # smoke tests, no simulator
.venv/bin/temalign info                                        # config, upstream commits, Node.js in use (needs 20+)

# the full pipeline (needs torch: pip install -e ".[dl]"; see docs/DATA.md for sizes and times)
.venv/bin/temalign datagen outputs/data/v1 --shards 160 --samples 250 --workers 64
.venv/bin/temalign train outputs/data/v1 runs/v1 --epochs 40 --val-shards 8
.venv/bin/python scripts/build_submission.py runs/v1/model.pt outputs/align.py
.venv/bin/temalign evaluate outputs/align.py --seeds 1-10
```

## Layout

```
src/tem_align/     aberrations, simulator access, datagen, model, train, controller (corrector loop),
                   temfocus (TEM routine), closedloop, config, provenance, cli
submission/        align.py: the submitted single file (weights embedded)
scripts/           data and training runs, the analyses behind the report, the submission builder
tests/             smoke tests (no simulator) and one simulator test
config/            run parameters
docs/              DATA (upstream commits, licences, generated data sets), figures
```

## License

My code: [MIT](LICENSE). TEM-view and the hackathon kit are not included here; they are
© Roberto dos Reis under the TEM-view hackathon license and the PolyForm Noncommercial
License 1.0.0.

**AI assistance:** I used Claude Code (Anthropic) to assist with code development and data analysis. I directed the work and reviewed the resulting code, analyses and conclusions. I take responsibility for the final submission.
