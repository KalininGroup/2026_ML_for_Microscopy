# Corrector alignment to a perfect score that survives a real electron gun

**Authors:** Vadim Pascua - UW Chemistry, Raftery Lab · Batool Mutawe - UW Applied Mathematics

Microscopy Hackathon 3, challenge 3.8 (Autonomous TEM/STEM alignment, TEM-view). Two-page summary: [`summary.md`](summary.md), PDF [`deliverables/MicHackathon3_Challenge3.8_Pascua-Mutawe_Summary.pdf`](deliverables/MicHackathon3_Challenge3.8_Pascua-Mutawe_Summary.pdf). Video and PDF: [Google Drive](https://drive.google.com/drive/folders/1mf6FFPsgt0ehhW94Z7cMw6j5FZZoyLL4?usp=sharing).

**Disclosure:** before the Dec 15 start we built a tool kit, ran a practice dry run (Dec 12, `dryrun/`), reproduced the baseline and wrote a first Ronchigram fit (corrector 81.8, Dec 14); see the git history. Everything else was done Dec 15-17.

![Figure 1](packaging/fig_summary.png)

- **Corrector 100 on every seed, 38 of 150 images** (`align/submission_polish.py`), organizers' `evaluate.py`, CPU only: public seeds 1-10 and held-out seeds 1001-1100 all 100 (`align/results/eval_polish_official.txt`, `eval_polish_1001-1100.txt`); 300 of 300 held-out seeds at 100 in our runs (`align/results/exp49_*`). TEM task 97.0, **leaderboard 98.5** (`align/results/eval_polish_both.json`). Without the last step, the same tuner hits a wall at 96.7 (`align/submission.py`): more images or rounds do not move it, because the film's texture biases every fit.
- **The last step: a joint specimen and aberration fit** (`align/joint_polish.py`). Ronchigram fits treat the film as noise, so its texture biases them; fitting one film and the ten coefficients together to ten more images removes the bias. The film is learned from scratch in every episode, nothing carries between seeds, and on 36 random films in simulation it takes the median error from 1.65 to 0.23 (36 of 36 improved; `align/exp48_joint.py`).
- **The finding.** Ronchigram tuning breaks down once the gun has a real source size. In our fork of the twin with the source blur its own STEM images use, the Ronchigram tuner aligns 23 of 50 runs at 1 Å and 0 of 50 at 2 Å; with the joint fit, 40 of 40 at 1 Å, 9 of 10 at 1.5 Å, 3 of 20 at 2 Å.
- **The scan tuner.** Reading the whole 4D scan (parallax) scores 100 on every seed at 0.7, 1, 2 and 3 Å (10/10, 31/31, 30/30, 10/10), at 1 count/px (16/16), at the Ronchigram tuner's total dose (10/10 at 2 Å) and with 5 Å scan drift after one calibration scan (10/10).
- **An agent that picks its method.** Claude, not told the source size, chooses rings or the scan: 31 of 31 at 1 and 2 Å, 15 of 15 on held-out seeds; without the ring reading, 16 of 16 by the scan; an API failure hands over to the scripted rule (20 of 20 on its own).
- **Real data.** On a Weizmann Themis 4D-STEM scan with no Thon rings, parallax gives C1 66.0 nm and coma, astigmatism and three-fold under 1 nm; the joint fit on ten separate scan blocks of two independent recordings gives C1 65.5-66.7 nm (`align/exp50_wz_joint.py`).

The scored submission runs on the stock twin: organizers' `evaluate.py`, TEM-view unchanged apart from the kit's own patch. The source-size and scan results come from our fork, built to drop into the existing build: one `git apply` on the same TEM-view commit, adding the source blur (an incoherent average over 64 source positions for Ronchigrams, an exact Gaussian blur for scans) and a 4D scan mode, driven through the same Python `Microscope` interface (`align/twinfork/coherence-scan.patch`). Every number in Figure 1 is parsed from the result files by `align/fig_headline.py`. No real microscope was steered: the hackathon offers twins only.

## Reproduce

```
git clone https://github.com/pycroscopy/DTMicroscope.git vendor/DTMicroscope
git -C vendor/DTMicroscope checkout 17245ba
git clone https://github.com/Advanced-EM/TEM-view.git vendor/TEM-view
git -C vendor/TEM-view checkout 54f8bba          # Python client for the twin
uv sync
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git vendor/TEM-view-hackathon-2026
git -C vendor/TEM-view-hackathon-2026 checkout 8cc3755   # the commit we scored against
$env:PYTHONUTF8 = "1"
uv run python align/build_submission.py polish   # align/submission_polish.py (submitted); without "polish", align/submission.py (the 96.7 wall)
cd vendor/TEM-view-hackathon-2026/challenges/02-auto-alignment
uv run --project ../../../.. python evaluate.py ../../../../align/submission_polish.py --seeds 1-10
```

Twin head-to-head needs our fork (TEM-view plus `align/twinfork/coherence-scan.patch`) and Node.js:

```
git clone https://github.com/Advanced-EM/TEM-view.git vendor/TEM-view-coherence
git -C vendor/TEM-view-coherence checkout 54f8bba
git -C vendor/TEM-view-coherence apply ../../align/twinfork/coherence-scan.patch
$env:FINE = "24,5,2,10"; uv run python align/twinfork/run.py 1-10 0.7,1,2 ring,polish,scan   # standard fits, + joint fit, scan tuner
uv run python align/twinfork/run.py 1-10 3 scan                                           # 3 A
```

Results: `align/results/twinfork_final.txt`. Agent: `uv run python align/twinfork/agent.py SEEDS SRC plain` runs a scripted policy with no API; without `plain` it calls Claude (paid, about $0.09 per alignment).

## Where things are

| Path | What |
|---|---|
| `summary.md`, `packaging/` | Two-page summary (PDF in `packaging/summary.pdf`), abstract, figure |
| `STATUS.md`, `align/NOTEBOOK.md`, `align/LOG.md` | Current numbers; every experiment with idea, test, outcome, decision; full tables |
| `align/` | Simulator (`ronchsim_torch.py`), fine stages (`sawada.py`, Lupini), parallax, instrument layer with hard limits (`scope.py`) |
| `align/twinfork/` | TEM-view fork, head-to-head runner, Claude agent |
| `align/VALENCY.md`, `align/PRIOR_ART.md` | Literature found and what it changed, measured |
| `audit/`, `entries/1.9/`, `entries/3.7/` | Side entries: 3.9 twin audit, 1.9 Thon fit, 3.7 calibration |
| `video/` | Video renderer (`v6render.py`) and script (`v6.py`) |

## Relevance beyond the challenge

- **Agent-driven instruments:** Claude chooses ring tuning or the 4D scan without being told the source size,
  aligns 59 of 60 (30 of 30 on held-out seeds), and reports "NOT converged" on its miss; on real Themis data it rejects the rings and finds
  the foil's height step (`align/twinfork/agent.py`, `align/results/wz_agent_report.md`).
- **Detectors:** the fix needs a pixelated 4D-STEM detector, works at 5 counts/px, and is checked on a real
  4D-STEM recording.
- **Instrument makers:** automated corrector alignment that holds on a finite source, written against an
  instrument layer with hard limits (`align/scope.py`); the real data is from a Themis.
- **Literature search (Valency):** six searches led to the fine stages behind the 96.7 tuner; measured effect in
  `align/VALENCY.md`.

## References

- Akima, H. & Yoshida, T. Measurement of large low-order aberrations by using a series of through-focus Ronchigrams. *Microscopy* 63, 325-332 (2014). doi:10.1093/jmicro/dfu010. Our coarse stage.
- Sawada, H. et al. Measurement method of aberration from Ronchigram by autocorrelation function. *Ultramicroscopy* 108, 1467-1475 (2008). doi:10.1016/j.ultramic.2008.04.095. Our fine stage.
- Lupini, A. R. et al. Aberration measurement using the Ronchigram contrast transfer function. *Ultramicroscopy* 110, 891-898 (2010). doi:10.1016/j.ultramic.2010.04.006. Local-CTF stage, tested in simulation.
- Yu, Y. et al. Dose-efficient cryo-electron microscopy for thick samples using tilt-corrected scanning transmission electron microscopy. *Nature Methods* 22, 2138-2148 (2025). doi:10.1038/s41592-025-02834-9. Tilt-corrected bright field (parallax), the measurement behind the scan tuner.
- dos Reis, R. Seeing with Electrons (TEM-view): a physics-based transmission electron microscope simulator and digital twin. Zenodo (2026). doi:10.5281/zenodo.24124292. The twin; our fork patches it (PolyForm Noncommercial 1.0.0).
- Seifer, S., Houben, L. & Elbaum, M. 4D-STEM dataset of double carbon foil, defocused. Zenodo (2025). doi:10.5281/zenodo.17041454. CC BY 4.0. The real Themis data.

Further prior art and what each search changed: `align/PRIOR_ART.md`, `align/VALENCY.md`.

## License

BSD 3-Clause (`LICENSE`). TEM-view excerpts in `align/twinfork/` stay under TEM-view's PolyForm Noncommercial 1.0.0 (`align/twinfork/NOTICE.md`).

## Cite

Pascua, V. & Mutawe, B. Corrector alignment that survives a real electron gun. Microscopy Hackathon 3, challenge 3.8 (2026). https://github.com/pascuavg/mic-hackathon-3

## Before the challenge

The general toolkit (`mickit/`) and notes on the other twins are in [`docs/pre-challenge.md`](docs/pre-challenge.md).
