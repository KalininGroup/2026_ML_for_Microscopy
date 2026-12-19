# International submission / Claude reading pack

**Last update: 18 December 2026, Qatar.** Read this document before generating presentation material. ChromaGuard is Team Quantum Nexus's SDL camera-filter project. Keep it separate from REVEAL-EM and any other project. The AISCIA challenge is SDL Digital Twin / Camera Filter; no unverified Miro number is assigned here.

## Source map

1. [README](../README.md): complete overview, exact candidate labels and core claims.
2. [Development history](../results/DEVELOPMENT_HISTORY.md) and [full transcribed local result table](../results/local_benchmarks_transcribed.csv): development evidence, including rejected alternatives.
3. [Latest exact terminal transcription](../results/v12_seed877477.txt): v0.12 vs v0.4 and v0.11 on identical seed.
4. [Old illustrated two-page report](ChromaGuard_Illustrated_Technical_Report_v03.pdf), [original slide deck](ChromaGuard_Presentation.pptx): historical v0.3 material. Do not mislabel as v0.12.
5. [Actual prototype source](../demo/index.html), [demo README](../demo/README.md), [original QA](../demo/tests/QA_RESULTS.md), [logo](../demo/assets/chromaguard-logo.svg), [team logo](../demo/assets/quantum-nexus-logo.svg).
6. [Original local 114-second video](media/Quantum_Nexus_ChromaGuard_Local_114s.mp4) — reference material only; its data is historical v0.3, not a new international video. [Digital-twin screenshot](media/ChromaGuard_Web_POC_preview.png), [synthetic experiment screenshot](media/ChromaGuard_experiments_preview.png), [v0.3 measured evidence screenshot](media/ChromaGuard_evidence_preview.png).
7. [v0.12 source](../releases/v0.12/filter.py), [model package](../releases/v0.12/ChromaGuard_v12_Adaptive_Illumination.zip).

## Problem narrative

The competition's camera can misread the exact target paint recipe under changed light. The challenge narrative reports green 3.6, orange 5.0 and blue 3.5 ΔE00 mismatches between reference and the same recipe made later. These are challenge-reported examples, not our evaluation scores. Real settling and recipe differences should not be erased.

Authentic challenge image sources, subject to availability and attribution:
- https://challenge.aiscia.com/microscopy-hackathon-1/img/reference.jpg
- https://challenge.aiscia.com/microscopy-hackathon-1/img/production.jpg
- https://challenge.aiscia.com/microscopy-hackathon-1/img/anomaly.jpg
- https://challenge.aiscia.com/microscopy-hackathon-1/img/orange_start.jpg

Use actual imagery and label generated illustrations or the website digital twin as simulations. Do not represent a conceptual laboratory rendering as an experiment we performed.

## Headline results for the video

- v0.3 hard seed 17: starter 6.848 → learned 4.860, 29.03% lower, F1 0.99373. The colour correction is the starter's; the gain is attributable to learned anomaly detection. Dataset: 435 original photographs, 31,320 well examples, 1,333 positives.
- v0.12 hard seed 877477: v0.4 7.21 → v0.12 7.01, 2.77% lower using displayed scores. Match 4.98 → 4.82, Stable 4.44 → 4.36, Kept 105% → 105%, Flags 1.00 → 1.00 (rounded). v0.11 scored 7.21 on this same seed. There are 641 planted anomalies. The two result panels must remain separate; different seeds cannot be directly compared. One matched test is not proof of generalizable superiority.
- Internal validation gating: v0.12 predicts withheld bare-plastic anchor observations from a regularized log RGB field; it applies bounded gradients only when prediction error improves sufficiently. It is not a separate ML anomaly model.
- Synthetic test reported during v0.12 generation: well-region RGB MAE 5.355568 → 1.481310 on a constructed gradient (72.34% reduction); clean synthetic image and detector flags unchanged. This is an illustrative test only, separate from official benchmark measurements.
- Do not say "perfect anomaly detection", "live laboratory validated", "official champion" or claim an accuracy of 105%. F1 shown as 1.00 is rounded, and Kept is relative colour-difference retention.

## Visual and production direction

- Project title: ChromaGuard — Physics-guided colour correction and intelligent anomaly detection for self-driving laboratories.
- Team: Quantum Nexus. First author Mohamed Othman Ayari (Computer Engineering); Mohamed Othman Awsat Ayari (Computer Science); Ahmed Othman Ayari (Science). Confirm final name spelling with team before export. Use only approved portraits, with no fabricated face for Ahmed.
- Visual palette: #07111F dark navy; #00C8E8 cyan; #36D9A0 emerald; #9B7DFF violet; #F6B754 amber; #EDF5FC ice white.
- Use the actual project and team logos. Show authentic reference/production/anomaly photographs, a conceptual illumination-gradient diagram, the 66-feature/96-tree detector architecture, charts with exact scores, and a real demo screen recording (clearly simulation).
- 130-second target: 0–10 hook; 10–28 gap; 28–42 introduction; 42–63 technical method; 63–82 adaptive correction; 82–105 matched results; 105–116 digital twin; 116–130 attribution and team.
- Developed in Qatar; connect to knowledge-based research and autonomous scientific instrumentation without implying government endorsement.
- International instructions: https://kaliningroup.github.io/mic_hackathon_3/submissions/ ; official page requests ~2-minute video, 1–2-page summary, publicly accessible code and README. Submission form https://tally.so/r/rD64k2 . Confirm challenge number and all team fields before submitting.

## Scientific integrity

No hidden test images or recipe lookup. Retain historical failures and negative results. The original photo sets are reused across augmentation seeds; generalization to independent real images and physical robot performance is unverified. The plain OOF F1 was only 0.17391. Do not claim a final rank. The root v0.3 ZIP remains the established development package; v0.4 and v0.12 are separate available alternatives.

Source attribution: official kit https://github.com/souhilsid/SDL-Filter-Challenge . Existing README, training_v03.json, results_v03.json, tuning_v02.json, participant terminal transcripts and archived release bytes are the supporting evidence.
