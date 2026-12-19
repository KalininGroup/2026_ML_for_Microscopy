# Submission — Team Tilcayos · Challenge 2.4 “Titan column, level 1”

ML in Microscopy Hackathon 3 · 18 hidden parameters of the projection system of a
Titan 300 TEM column · code: <https://github.com/fznumber/automatic_alignment>

**Team Tilcayos:** Diego Hernan Loza Fernandez, Félix Ugarte Cejas, José Omar Arzabe Maure,
José Luis Fernández Miranda, Laura Andrea Nina Peñaloza, Nancy Ninoska Tapias Pozo,
Oscar Contreras Carrasco, Sergio Cespedes Montaño.

| Deliverable | File |
|---|---|
| Two-page scientific document (A4 PDF) | [`document/tilcayos-titan-column-L1.pdf`](document/tilcayos-titan-column-L1.pdf) (source: `document/document.html`) |
| Video, 125 s, 1080p, English voice, soft subtitles | [`video/tilcayos-titan-column-L1.mp4`](video/tilcayos-titan-column-L1.mp4) |
| Subtitles and narration script | [`video/tilcayos-titan-column-L1.srt`](video/tilcayos-titan-column-L1.srt), [`video/script.md`](video/script.md) |
| Challenge submission JSON (practice seed 3) | [`submission_L1_seed3.json`](submission_L1_seed3.json) |
| Identifiability map | [`identifiability_L1.json`](identifiability_L1.json) |
| Multi-seed results (3 practice seeds) | [`results.json`](results.json) |
| Ensemble members and median of every seed | [`members/`](members/) |
| Figures | [`figures/`](figures/) |
| Integrity manifest | [`MANIFEST.sha256`](MANIFEST.sha256) |

## Results

The same frozen protocol on three practice seeds (official score = 0.6·accuracy + 0.4·interval):

| Practice seed | Nominal design | Median of 4 fits | **Submitted (median + shrinkage)** | Accuracy |
|---|---:|---:|---:|---:|
| 3 | 0.414 | 0.584 | **0.578** | 0.537 |
| 777 | 0.470 | 0.294 | 0.429 | 0.361 |
| 5 | 0.398 | 0.206 | 0.378 | 0.291 |
| **Mean** | 0.427 | 0.361 | **0.461** | 0.396 |

The official scorer confirms seed 3:

```text
$ python -m mlm3.column_oracle.score submissions/titan-l1/submission_L1_seed3.json
score 0.578  (accuracy 0.537, interval 0.639)
```

**Honest reading.** The mean is +0.034 above the nominal design, but the gain comes from
seed 3; on seeds 777 and 5 the protocol is below the nominal. With three seeds the gain is
not statistically significant. Without the shrinkage towards the prior the method is worse
than submitting the design (0.361 against 0.427).

## Identifiability map

The verdicts come from the Fisher information of our design and our measurements (37
settings × 5 extracted observables, official noise model; CRB/prior σ < 0.1 well, 0.1–1
coarse, > 1 not). The 12 lens parameters are **well** identified. Position and gain of
both image deflectors are **coarse**, because a deflector moves the beam by
*gain × lever arm to the detector*, so the two quantities are nearly degenerate when only the
beam centre is measured. With the organisers’ 12 idealised observables the same design
gives all 18 parameters as “well”, which matches the reference.

Identifiability is not the same as accuracy. Our realised errors, up to about 2σ_prior,
exceed the local CRB by one to two orders of magnitude. This points to multimodality
and/or mismatch between the public model and the hidden column, not to missing
information (see the document, Sec. 3 and 5).

## Scope

This submission covers **level L1 only**. Levels L2 (33 parameters) and L3 (52 parameters,
with hysteresis) were not attempted. The L1 protocol still beats the nominal design on only
one of three seeds, and a validated L2/L3 run would need several times more compute per
fit. The main [`README`](../../README.md#scope-l1-only-l2-and-l3-not-attempted) lists what
is missing and how the code would be extended.

## Reproduce

```bash
./scripts/setup.sh                      # pinned MLM3_Challenges + EDMORE, .venv
source activate.sh
./run_pipeline.sh L1 3                  # 37 acquisitions, ≈3 h; writes outputs/submission_L1_seed3.json
./run_pipeline.sh L1 <seed> server      # against the official evaluation server

# offline tables, figures and deliverables (practice seeds, reads truth() for scoring only)
python research/deliverable_results.py --json submissions/titan-l1/results.json
python submissions/titan-l1/make_figures.py      # needs outputs/run_L1_seed3 (acquire.py)
python submissions/titan-l1/video/build_video.py # needs network for the TTS voice
```

The production path (`acquire.py`, `measure.py`, `calibrate.py`, `fit.py`,
`ensemble_members.py`, `aggregate_candidates.py`, `submit.py`) never calls `truth()`.
`truth()` appears only in the offline scoring of practice seeds (`validate.py`,
`research/`). The compliance audit is in [`../../docs/AUDITORIA_REGLAS.md`](../../docs/AUDITORIA_REGLAS.md).
The full analysis log (in Spanish) is in
[`../../docs/INFORME_ANALISIS_Y_HALLAZGOS.md`](../../docs/INFORME_ANALISIS_Y_HALLAZGOS.md).

## References

1. C. Koch, M. Kumar, M. Zhao, *MLM3 Challenges: Titan column L1–L3*, ML in Microscopy Hackathon 3 (2026). <https://github.com/christophys/MLM3_Challenges>
2. M. Zhao et al., *EDMORE / emtwin* (2026). <https://github.com/ben-mengz/EDMORE>
3. W. Glaser, Strenge Berechnung magnetischer Linsen der Feldform H = H₀/(1+(z/a)²), *Z. Phys.* **117**, 285–315 (1941). [doi:10.1007/BF01676330](https://doi.org/10.1007/BF01676330) — the bell-shaped lens field used for every lens.
4. P. W. Hawkes, E. Kasper, *Principles of Electron Optics, Vol. 1: Basic Geometrical Optics*, 2nd ed., Academic Press (2018) — lens power, Larmor rotation, conjugate planes.
5. L. Reimer, H. Kohl, *Transmission Electron Microscopy: Physics of Image Formation*, 5th ed., Springer (2008) — TEM imaging and projector systems.
6. C. R. Rao, *Bull. Calcutta Math. Soc.* **37**, 81–91 (1945); H. L. Van Trees, *Detection, Estimation, and Modulation Theory, Part I*, Wiley (1968) — Cramér–Rao bound and its prior-regularised (Bayesian) form, used for the identifiability map.
7. J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer (2006) — Gauss–Newton fitting.
8. P. J. Huber, Robust estimation of a location parameter, *Ann. Math. Stat.* **35**, 73–101 (1964). [doi:10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732) — median aggregation and residual clipping.
9. W. James, C. Stein, Estimation with quadratic loss, *Proc. 4th Berkeley Symp.* **1**, 361–379 (1961); B. Efron, C. Morris, *J. Am. Stat. Assoc.* **68**, 117–130 (1973). [doi:10.1080/01621459.1973.10481350](https://doi.org/10.1080/01621459.1973.10481350) — shrinkage towards the prior.
10. R. N. Gutenkunst et al., Universally sloppy parameter sensitivities in systems biology models, *PLoS Comput. Biol.* **3**, e189 (2007). [doi:10.1371/journal.pcbi.0030189](https://doi.org/10.1371/journal.pcbi.0030189) — sharp local curvature next to long, poorly constrained valleys.
11. A. Raue et al., Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood, *Bioinformatics* **25**, 1923–1929 (2009). [doi:10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358) — local Fisher information vs. practical identifiability.
12. C. E. Shannon, Communication in the presence of noise, *Proc. IRE* **37**, 10–21 (1949). [doi:10.1109/JRPROC.1949.232969](https://doi.org/10.1109/JRPROC.1949.232969) — sampling and the Nyquist limit of the grating image.
13. T. Gneiting, A. E. Raftery, Strictly proper scoring rules, prediction, and estimation, *J. Am. Stat. Assoc.* **102**, 359–378 (2007). [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) — the interval score of the challenge metric.
14. M. Stone, Cross-validatory choice and assessment of statistical predictions, *J. R. Stat. Soc. B* **36**, 111–133 (1974). [doi:10.1111/j.2517-6161.1974.tb00994.x](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x) — leave-one-seed-out validation of every frozen choice.

## Attribution

Harness and scorer: [`christophys/MLM3_Challenges`](https://github.com/christophys/MLM3_Challenges).
Column model and twin: [`ben-mengz/EDMORE`](https://github.com/ben-mengz/EDMORE) (`emtwin`, Apache-2.0).
The video narration uses the Microsoft Edge neural voice `en-US-AndrewNeural` through `edge-tts`.
The physics wording was reviewed by the team’s TEM advisor. Statements marked “not verified”
in the document remain hypotheses.
