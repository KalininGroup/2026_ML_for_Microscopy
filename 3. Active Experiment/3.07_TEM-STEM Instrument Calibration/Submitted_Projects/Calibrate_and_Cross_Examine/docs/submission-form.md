# Answers for the submission form

**Project title**
Calibrate, then cross-examine: reading a microscope's profile from TEM-view data, and what the data cannot tell

**Problem number**
3.7 (TEM/STEM Instrument Calibration)

**Description** (487 characters; the limit is 500)
We fit every image pixel by pixel with TEM-view itself; the residual is pure counting noise. We predicted, then proved, that Cc and dE enter only through the focal spread, and found a trap: TEM-view's cache makes the same settings give different images after earlier ones. With a fresh twin, uncertainties match the errors on synthetic data, and a calibration certificate states them. Real graphene and our physics-repaired twin show what calibration gets wrong: coherence, not geometry.

**Modality / theme tags**
TEM/STEM, Digital Twin, Calibration, Uncertainty

**Keywords**
instrument calibration, digital twin, identifiability, simulation-based inference, Poisson likelihood, focal spread, chromatic
aberration, pre-registration, twin fidelity, uncertainty calibration, graphene, HAADF-STEM

**Number of team members**
1

**Public code link**
https://github.com/tammy357/microscopy-challenge-3.7 (link the final commit)

**Live page**
https://tammy357.github.io/microscopy-challenge-3.9/court/#calib (the calibration tab of the Referee Court)

**Track A answer**
mystery-A.profile.json in the repository

**Track B**
Real data: trackb-graphene.profile.json and the "Track B on real data" section of the README (the challenge 2.2 graphene video).
By simulation: the cross-examination section. Discrepancies drafted as TEM-view issues in docs/issue-draft.md.

**Notebook**
notebooks/calibrate_mystery_A.ipynb (opens in Colab)

**Video**
YouTube, unlisted

**Write-up**
docs/summary.pdf in the repository; the calibration certificate is docs/calibration-certificate.md

**How AI was used**
Built by one person with Claude (Anthropic, Opus 5.5) as an AI assistant. Claude wrote the code and text and ran the fits under my
direction. Valency MCP found and checked the literature, and the repository's own code calls Valency MCP Bond to check it again
(python -m calib37.sources). I chose the challenge and the approach, set the predictions to test, checked the results and decided what
to claim. Every number comes from code in the repository, run on the organisers' data with TEM-view, and scripts/claims.py checks the
numbers quoted in the README and summary.
