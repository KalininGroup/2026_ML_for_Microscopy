# TrustSEM: Is Another Image Worth Taking?

**Machine Learning for Microscopy Hackathon 3 · challenge 3.19 "Know when to stop"**

A scanning electron microscope can take a fast, noisy image or a slow, clean one. We measure the eutectic-carbide area fraction in high-chromium cast-iron SEM images and ask two things: does the slow image (≈25× the cost, 20–33× by field) improve the measurement enough to pay for it, and can a program tell when it does?

[2-page summary (PDF)](submission/TrustSEM-summary.pdf) · [notebook](submission/TrustSEM_notebook.ipynb) · [open the notebook in Colab](https://colab.research.google.com/github/IEQ369/TrustSEM/blob/main/submission/TrustSEM_notebook.ipynb) · [video (2 min)](https://youtu.be/18DIhEl3Omc) · [full research trail](RESEARCH.md) · [frozen numbers](submission/FROZEN_NUMBERS.md)

## The answer in four lines

1. **Delivered measurement.** A random-forest pixel classifier on the cheap (short-dwell) back-scattered-electron (BSE) image: **11.82 pp** held-out mean absolute error against 14.26 pp for a constant, the training mean (12 fields from 3 specimens, run once, *not independent*). `accept` is always true and `risk` is *not* validated as confidence.
2. **The second image is not worth it on average.** The expensive image lowers the mean error by 0.69 pp (it helps 6 fields and hurts 6). Even an oracle that always picked the better image would gain only 1.0–1.3 pp.
3. **We could not predict when to stop.** More than 50 candidate stop signals, a forest–N1 disagreement rule and a ±3 px interval were examined (some only as agent reports we did not reproduce, some never run); none was confirmed. We do not claim a stopping rule.
4. **Exploratory finding.** A two-mode grey-level threshold rule with no trained classifier (N1; it takes only the polarity and a fallback mean from the training specimens) has lower error than the forest on 277 images of the same 12 fields (9.80 vs 12.13 pp; 6.5 / 5.5 pp at 10 / 20 kV) and on 114 unseen tiles of those fields (7.79 vs 15.31 pp; AsCast 12.37). It fails at 5 kV (17.8 pp) and is not the delivered method.

| Claim | Number | Status |
|---|---|---|
| Training mean / forest (cheap) / forest (expensive), held-out | 14.26 / **11.82** / 11.13 pp | confirmatory, n = 3 specimens |
| Three-decision policy, official per-specimen mean | 13.46 pp, 75 % of accepted answers wrong | experimental; no edge over random in the pooled comparison (14.34 vs 13.77 pp, p = 0.67) |
| Ceiling for buying the second view (BSE low vs high dwell, forest and N1) | 1.03–1.33 pp | exploratory |
| N1 vs forest on 277 images of the same fields | 9.80 vs 12.13 pp (N1 fails at 5 kV: 17.8) | exploratory |
| Training mean / forest / N1 on 114 unseen tiles | 17.84 / 15.31 / 7.79 pp (N1 on AsCast: 12.37) | exploratory, same fields, run once |

Every published number is traced to a file in [`submission/FROZEN_NUMBERS.md`](submission/FROZEN_NUMBERS.md).

## Reproduce

The notebook (`submission/TrustSEM_notebook.ipynb`, saved with its outputs) rebuilds every table and figure from the saved results in `benchmark/results/`, including the exploratory checks of N1; nothing is trained. It runs in well under a minute.

```bash
git clone https://github.com/IEQ369/TrustSEM && cd TrustSEM
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r submission/requirements.txt
python -m pip install jupyterlab ipykernel
jupyter lab submission/TrustSEM_notebook.ipynb
```

- **Data:** `data/processed_data.zip` (48 images, 12 masks, CC BY 4.0).
- **Full pipeline and internal bench:** [`benchmark/README.md`](benchmark/README.md). It needs the challenge starter, <https://github.com/DL4EM/michack3-reliable-sem>.
- **PDF:** `submission/typst/trustsem.typ` (Typst source) and `submission/typst/fig_n1.py` (Figure 3, from saved CSVs).

## What is where

```
TrustSEM/
├── README.md                      this file
├── RESEARCH.md                    the whole trail: hypotheses, negative results, findings and audits
├── LICENSE                        MIT
│
├── submission/                    WHAT WE DELIVER
│   ├── TrustSEM-summary.pdf       the 2-page summary
│   ├── TrustSEM_notebook.ipynb    notebook that recomputes the published numbers (saved with its outputs)
│   ├── build_notebook.py          builds that notebook
│   ├── requirements.txt           numpy and matplotlib
│   ├── SUMMARY_EN.md              longer summary in Markdown
│   ├── FROZEN_NUMBERS.md          every published number, with its source file
│   ├── notebook_figures/          figures written by the notebook (PNG and SVG)
│   ├── typst/                     source of the PDF (trustsem.typ) and of its Figure 3 (fig_n1.py)
│   └── *.png                      figures used by the summaries
│
├── benchmark/                     THE CODE AND THE RESULTS
│   ├── README.md                  how to run it
│   ├── harness.py                 evaluation bench (always run it with --interno)
│   ├── candidates/                the methods: claude_code_r2.py (delivered forest), raiz_n1_fable.py (N1), ...
│   ├── results/                   saved outputs of every run (CSV, logs, figures)
│   ├── PROTOCOL-*.md              written protocols, each with its result
│   ├── FINDINGS.md, TREE.md, HELD-OUT-RESULTS.md, ...   working notes
│   └── *.py                       analyses: robustness*.py, confirmation*.py, diagnostic_*.py, physics*.py, ...
│
├── data/                          THE DATA
│   ├── processed_data.zip         48 images and 12 reference masks (CC BY 4.0)
│   └── kv_examples/               example fields at 5, 10 and 20 kV, with their masks
│
└── archive/                       HOW WE GOT THERE (working process, kept for traceability; mostly in Spanish)
    ├── agent-reports/             reports of the independent AI agents and our audits of them
    ├── ai-council/                the councils of AI advisers and their verdicts
    ├── contributions/             each team member's working files (earlier notebook, figures, image inspection)
    ├── team/                      task sheets and working files (start at README_equipo.md)
    ├── docs/                      learning notes: how the system works, the challenge, what was tried
    ├── notebook_16dec/            the first notebook, superseded by submission/TrustSEM_notebook.ipynb
    └── RESUMEN_ES.md              summary in Spanish (version of 16 December)
```

The team worked in Spanish. The working notes in `benchmark/` (written protocols, findings) are English translations of the originals, which remain in the git history; the identifiers of the code, the candidate file names and the names of the saved result folders are still in Spanish (script names and code comments are in English), and `archive/` is kept as it was written; everything a reviewer needs is in English in this file, the PDF, the notebook, `submission/SUMMARY_EN.md` and `RESEARCH.md`.

## Scope of the evidence

The held-out run was used **once** and not repeated. Everything else is exploratory, designed or inspected with the data in view. The 277 images and the 114 tiles come from the same 12 fields and are not independent samples. With 3 specimens, every difference is descriptive.

## Use of AI

Code, analyses and reviews were produced with AI assistants (Claude Code and Claude Fable; candidates and reviews from OpenAI, Xiaomi MiMo, DeepSeek, NVIDIA and Google models), under human direction and verification. Independent agents' claims were reproduced before being used, and those we did not reproduce are labelled as such in `RESEARCH.md`.

## Credits and licenses

- **Team:** Isai Espinoza ([IEQ369](https://github.com/IEQ369)), Saul Cordova ([SaulCr0c0](https://github.com/SaulCr0c0)) and Erika Chino ([ErikaCA99](https://github.com/ErikaCA99)); Universidad Mayor de San Simón (UMSS), Cochabamba, Bolivia.
- **Supervising researcher:** Willy Menacho (ICMAB-CSIC, Barcelona), who also reviewed the repository independently ([issue #1](https://github.com/IEQ369/TrustSEM/issues/1)).
- **Our code and documents:** MIT, see [`LICENSE`](LICENSE). The license covers what the team wrote; it does not cover third-party material (the dataset is CC BY 4.0 and the starter code has its own MIT license).
- **Data:** HCCI SEM dataset, Bachmann, Stiefel, Müller and Mücklich, Zenodo [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), **CC BY 4.0**.
- **Starter code:** MIT (DL4EM/michack3-reliable-sem).
- **Pre-trained MicroNet encoder (NASA):** MIT, downloaded separately and not redistributed here.
