# Release notes

Rohitdutt Pujari · challenge 1.18. This note lists what changed after commit `c689765`. No archived benchmark file changed and no earlier result changed.

## New

- `studies/convergence-118/`: phonon convergence to 32 configurations and a defocus series at 3.1 nm, under a protocol hashed first.
- `studies/repeat-118/` and `studies/repeat-118/stress/`: label-free warnings scored against repeated-scan truth, then two stress tests.
- `studies/equivalence-118/`: the cutoff equivalence on 525 frames of the two repeated-scan series, under a protocol hashed first.
- `studies/ranking-118/`: the label-free score used to rank the spacings that stay measurable after smoothing, against the starter's confidence and the cutoff margin, under a protocol hashed first. The held-out blocks had been scored before for another outcome. `verify.py` runs its check.
- `studies/ranking-frames-118/`: the same ranking on the ten experimental frames, under a protocol hashed first. The registered rule was met, and a post hoc check shows the result is a border effect, so nothing is claimed from it. `verify.py` runs its check.
- `studies/method-118/`: a cutoff rule with no free parameter, the starter run at the smaller of 0.25 and the equivalent cutoff, tested once on 10,000 synthetic images that no earlier study had scored, under a protocol hashed first. It met its criterion against the starter as shipped. `verify.py` runs its check, the front page, the site, the notebook and the summary carry the result, and the folder adds about 80 MB of saved detections and reference coordinates.
- `studies/ensemble-118/`: an ensemble of five denoising networks with a vote between its members, and a reliability score that adds filter-bank spread to the evidence score, both tested once on the held-out repeated-scan blocks under a protocol hashed first. Both registered rules were met. The folder holds the weights, every scored row, a script that runs the detector on any image, and results on other cohorts run afterwards. `verify.py` runs its check without PyTorch. The folder adds about 25 MB.
- `studies/score-118/`: the new scores on the two cases where the evidence score had failed, under a protocol hashed first. Two rules on cutoff losses were missed and one on the interior spacings of the ten experimental frames was met.
- `studies/wide-118/`: the ensemble retrained over a wider range of column spacings and tested once on the Wei images, under a protocol hashed first. The rule against the first ensemble was met and the rule against the starter was missed. A second protocol tested it on the held-out repeated scans, where both rules were met.
- `studies/judge-118/`: the retrained ensemble used as a yes-or-no judge of spacings lost to a raised cutoff, under a protocol hashed after a pilot. The registered bar was met.
- `LICENSE`, `NOTICE.md`, `CITATION.cff` entries, `docs/hero.py` with its figure, `export.py`.
- `studies/app-118/requirements.txt` with pinned versions, `studies/app-118/test_app.py`, `studies/app-118/.streamlit/config.toml`.
- `studies/trust-118/validity.py` with its output, and `studies/trust-118/RELEASE.md`.

## Layout

The twenty study folders moved under `studies/` with their names and contents unchanged, so the root holds the front page, the licence files, `verify.py`, `check.py`, `docs/` and `studies/`. Paths in this note are the new ones. The first column gives the hash of the same file at its old path.

- `README.md` was shortened. Its earlier sections moved, with their text unchanged, to `docs/Findings.md`, `docs/Benchmark.md` and `docs/Verify.md`. The study table became `studies/README.md`.
- `verify.py` runs the offline checks in order. `requirements.txt` at the root pins the versions the checks were run with (NumPy 2.3.3, SciPy 1.17.1, Matplotlib 3.10.9, Pillow 11.3.0 on Python 3.14). With the app's newer pins (NumPy 2.5.5, SciPy 1.18.1) the byte-for-byte comparisons in `studies/evidence-118/verify.py` and `studies/convergence-118/verify.py` each failed in one of two runs, so the checks and the app need separate environments. The pinned list was then installed into a freshly built environment, where all the checks of `verify.py` passed on an exported copy.
- `check.py`, `docs/figure.py`, `docs/hero.py`, `docs/Reproduce.md` and `.gitignore` were edited only to point at the new paths.
- Two links in hash-locked files point outside the repository and do not resolve: one in `studies/physics-118/PREREGISTRATION_118_PHYSICS.md` and one in `studies/trust-118/PROTOCOL.md`. They did not resolve in a clean copy before the move either.

## Changed files

First 16 hex digits of the SHA-256 before and after.

| File | Before | After |
|---|---|---|
| `studies/trust-118/tool118.py` | `d7c2c6fac45845ea` | `359d81390dd0a537` |
| `studies/trust-118/app.py` | `f713e4693fca8fcb` | `b01f10c3e06d7b6b` |
| `studies/app-118/app.py` | `d839a89778d2262a` | `017920d888c174b7` |
| `studies/app-118/README.md` | `c9c4d057cf298e5d` | `98f4ca32ffa6bf9b` |
| `studies/evidence-118/README.md` | `177b14499df171e9` | `90cc0c1a313fff67` |
| `studies/smoothing-118/README.md` | `1ef3ab838a93eb52` | `f0575d6733626e00` |
| `README.md` | `dfdf2c428af4e607` | `a4c2213971cfc941` |
| `CITATION.cff` | `e79b994c9373cd61` | `ce7838fb4d7f7ebf` |
| `docs/Valency.md` | `9fbf054d282a3208` | `095e70ebe27a1c90` |
| `check.py` | `f4fe023b01b963f8` | `ac798b0a6edd0808` |
| `docs/Reproduce.md` | `797236035bbbc44c` | `155f8726289ed9fc` |
| `docs/figure.py` | `c7d4079d350951b2` | `a54fb903c28fe687` |
| `.gitignore` | `8cbab33945d80795` | `6de9c3288556b2d6` |
| `studies/rule-118/README.md` | `4a20a109cb012aaf` | `cc4ab32788da11bb` |
| `studies/physics-118/thermal/logs/null-118001-4.err` | `2c73fbf67fcf6712` | `73aefdb9f051ba63` |

`studies/trust-118/final.lock.json`, `studies/evidence-118/final.lock.json` and `studies/smoothing-118/final.lock.json` record the earlier hashes of the files above that they list, so those entries no longer match. The locks are left as written. The offline verifiers do not read them, and all of them pass.

## What the edits are

- `README.md`: rewritten front page. The archived benchmark text follows it unchanged except for three frame-number clarifications.
- `studies/app-118/app.py`: reads 3-D `.npy` uploads, shows the signed shift and says that the noise control is illustrative. Its bias bound now comes from `studies/trust-118/tool118.py`, so it refuses unknown oxygen, failed thickness planes and shifts wholly outside the simulated range, and it has a focus setting.
- `studies/trust-118/tool118.py`, `studies/trust-118/app.py`: guards on the bias bound, a focus setting and plainer labels. Details in [trust-118/RELEASE.md](studies/trust-118/RELEASE.md).
- `studies/evidence-118/README.md`, `studies/smoothing-118/README.md`: a personal name replaced by "the challenge lead".
- `docs/Valency.md`: one search that fed `repeat-118` is recorded.
- `docs/Reproduce.md`: a note that three folder checks need receipts the public copy leaves out.
- `README.md`: the check count corrected to ten, a link to the results notebook added and the link to the video subtitles removed.
- `docs/Summary.pdf` is new: the two-page summary submitted with the entry, linked from the top of `README.md`.
- `Results.ipynb` is new: an executed notebook that reads saved result files and asserts the headline numbers. It follows the challenge brief point by point and also reads tables of the archived benchmark. `docs/Verify.md` says how to run it.
- `README.md` was then shortened: the results table keeps five rows and links to `docs/Findings.md` for the rest, the notebook and the summary are named first, and the video and PDF in `studies/benchmark/` are labelled as carrying earlier numbers.
- `studies/app-118/README.md`, `studies/rule-118/README.md`: the word "Private" removed from the dated header.
- The front page now lists findings first and the missed rules after them, and adds the cutoff formula and the literature-search paragraph. Authoring notes and dated headings were removed from the front page, `docs/` and ten study READMEs. No result changed.
- `docs/index.html` is new: a one-page summary served at `rdpujari.github.io/same-sites`, with the text and numbers of the front page. `docs/.nojekyll` makes the site serve the folder as it is.
- `studies/physics-118/thermal/logs/null-118001-4.err`: the user folder in 13 local paths of a traceback replaced by `<user>`. The file is in no lock.
- `docs/Same-Sites.mp4` is new: a narrated video of 2:22 with the numbers of the summary and a recorded session of the audit app, with captions in `docs/Same-Sites.srt` and `docs/Same-Sites.vtt`. It is linked from the top of `README.md` and from the project page. The narration is a synthetic voice, credited on the end card. The same video is on YouTube as an unlisted upload, and the front page and the project page link to it there; the file stays in `docs/`.

## The public copy

The public copy is built by `export.py`. It is a snapshot without git history. The repository was private during development.

- Left out: `fallback/`, the `studies/pitch/` folder (video, transcript and an earlier report, which predate the later studies), the development timeline `docs/Timeline.md`, and six review receipts that record account details of the review runs: `Cross.json` and `Independent.json` in `studies/cells/reviews/`, `studies/identity/reviews/` and `studies/neighbours/reviews/`.
- Those six files are listed in the `Lock.json` of their three folders, with their hashes. The folder checks that read those locks (`studies/cells/check.py`, `studies/neighbours/check.py` and the scripts of `studies/identity/`) stop with a missing-file error in the public copy. `verify.py` does not run them.
- Several dated headers in hash-locked protocols and READMEs say "Private". That was true on the day they were written, and the files are left as written so that every lock still matches.
- A few hash-locked files show a local Windows path or name local wheel files: `studies/evidence-118/joint.py`, `studies/physics-118/NOTES.md`, `studies/physics-118/requirements.lock.txt` and `studies/physics-118/launch118.ps1`. They are left as written for the same reason.
- Two links in hash-locked protocols point outside the public copy and do not open: one in `studies/physics-118/PREREGISTRATION_118_PHYSICS.md` and one in `studies/trust-118/PROTOCOL.md`. Local paths remain in three hash-locked files: `studies/evidence-118/joint.py`, `studies/physics-118/NOTES.md` and `studies/physics-118/requirements.lock.txt`.

## Known gaps

- The displacement bound away from focus rests on one defocus series: 3.1 nm, 10 pm shifts, five settings from −4 to +4 nm. Other thicknesses get no bound unless the image is at zero defocus, and the opposed-oxygen case was never simulated off focus.
- The older verifiers compare regenerated files byte for byte. The result files are stored with CRLF line endings, so on Linux or macOS those comparisons can fail on line endings alone. The three newest verifiers ignore line endings.
- `studies/convergence-118/results.json` holds `NaN` for the −8 nm setting, where no readout was possible. Strict JSON readers reject it.
- Protocol locks list the files of their own study. They do not pin the shared code those files import, such as `studies/trust-118/trust118.py`, the starter finder or `studies/physics-118/analyze118.py`.
- `fallback/` is an unfinished draft from another line of work and is not part of this release.
