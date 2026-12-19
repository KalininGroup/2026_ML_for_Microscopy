# Ω-MICRO 2D · MicHack3 · Problem 1.9, Part A
Antonio Orozco Ávila · Independent researcher · Mexico City · Online

The frozen 2D estimator was run on the 60 public CTF images. It predicts mean defocus, two-fold astigmatism amplitude, and an axis modulo 180° when resolvable. Part B is not included. Blank axis values indicate that the fit did not estimate an axis. Weak fits are diagnostic flags, not calibrated uncertainties. The organizers hold reference labels; this repository does not report an official score.

## Reproduce
Use Python 3.12 and install `requirements.txt`. Obtain the contest inputs from the Advanced-EM TEM-view Hackathon kit, revision `8cc3755640e0c2b881a4c56113390a2a989ed2cc`, under `challenges/03-analysis-ground-truth/data`. The data are referenced rather than redistributed.
```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python predict.py /path/to/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth
```
Only the public manifest and 60 Part A image arrays are needed. No simulator runtime, trained model, private core, or truth labels are used. `predict.py` is competition packaging; `omega2d.py` is the unchanged sector-fit implementation used in the pilot.

## Boundaries
The mean-defocus grid spans −165 to −44.5 nm at 0.5 nm intervals. The challenge extends to −20 nm; the estimator cannot represent that whole interval. Do not interpret a value at the grid edge as a confident estimate. Four official images had no estimated axis. Three fits were flagged weak, including one without an axis; three hit the upper grid boundary. These are diagnostics, not accuracy counts.

## Attribution and disclosure
Challenge and simulated imagery: [Roberto dos Reis / Advanced-EM, TEM-view Hackathon 2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth). The established sector-fit prototype and separate pilot results are disclosed as prior work relative to this submission. The competition-specific wrapper, blind predictions, write-up and video were prepared for this entry. ChatGPT assisted with implementation, analysis and presentation. No model is claimed to have been evaluated on a physical microscope.

## License
The standalone Omega-Micro 2D Python code in this submission is MIT-licensed. This does not relicense TEM-view, its simulator or datasets, nor any external or private software.
