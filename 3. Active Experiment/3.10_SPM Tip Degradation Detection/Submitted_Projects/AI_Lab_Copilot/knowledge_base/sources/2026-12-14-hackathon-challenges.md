# Microscopy Hackathon 3 challenges (Miro board)

Updated: 2026-12-14. Source: Miro board CSV export, 2026-12-14
([CSV](../raw/2026-12-14-miro-challenges.csv), [full text as Markdown](../raw/2026-12-14-miro-challenges.md)).
62 challenges in 3 tracks, plus a Claude API credits request link (one request per team).

Numbers are the board's. Some KalininGroup GitHub folders use other numbers (board 1.20 = folder `1.21_...`,
board 1.22 = folder `1.23_...`). Cite board numbers.

## Shortlist (user, 2026-12-14)

The shortlist is not ranked. Hardware: "no" means the challenge can be done from data or a simulator.

| # | Challenge (proposer) | Instrument | Input | Deliverable / scoring | Hardware |
|---|---|---|---|---|---|
| 1.12 | Data quality (Nanosurf) | AFM | Pre-acquired AFM images of silicon (SharePoint); optional real AFM | Image-quality score that separates surface detail from noise or artefacts. Use it as an optimisation reward and as a tip-degradation criterion | optional: Nanosurf offers AFM access, arranged by email |
| 1.20 | Interatomic distances in STEM of quintuple-layer materials (SKKU) | STEM | Simulated HAADF images with known column positions; SrTiO3 U-Net example | Subpixel column coordinates and in-plane, out-of-plane and vdW-gap distances (In2Se3). Compared with Atomap: matches within 0.5 Å, error mean and std in pm | no |
| 1.23 | AI displacement and strain as fast alternative to DIC (Saarland Univ.) | light/electron microscope images | Two reference/loaded image pairs | Displacement and strain maps; accuracy and time per image vs conventional DIC. Motions often sub-pixel | no |
| 2.10 | Digital twin of AFM thermal drift (Univ. Aveiro) | AFM (simulated) | Synthetic temperature programme, reference height map, timed raster; teams can generate their own | Runnable twin: X/Y/Z drift over time, up to 4 virtual temperature sensors, reference vs distorted height maps, second run with a different programme. Optional: sensor placement, drift estimation, scan correction | no |
| 3.1 | Optimising AC-mode imaging with a digital twin (Oxford Instruments Asylum Research) | AFM (remote twin) | Asylum twin at smartafm.com: cantilever, z feedback, electronics. Exposes min/max tip-sample force per pixel. One 1 Hz, 256-point line takes ~4 s | Control algorithm via the API, tested on twin samples with randomised step height, modulus and roughness. 5 sub-tasks: best image under max force; stable repulsive mode at lowest force; fastest attractive scan; self-tuning feedback; sample-independent tip estimation | no; needs a forum invite, then credentials by private message |
| 3.8 | Autonomous TEM/STEM alignment (Northwestern) | TEM/STEM (TEM-view twin) | TEM-view with random misalignments. Budget: 60 acquisitions per TEM episode, 150 per corrector episode | Focus and astigmatism correction plus Ronchigram probe-corrector tuning; scored on secret seeds against the optical ground truth | no |
| 3.10 | SPM tip degradation detection (Auburn Univ.) | AFM (Python emulator) | Line-by-line trace/retrace stream, optional 90° scan. 150 training images 1024x1024 (1.68 GB zip); 50 validation and 50 grading images withheld | Online onset detection, scored by mean and median lines after onset. Secondary: post-onset tip shape and type (blunting, fracture, adsorption, multi-tip). Env tested on Linux only, Windows untested | no |

### Notes on the shortlist (agent inference, not verified)
- Four of seven are AFM/SPM: 1.12, 2.10, 3.1, 3.10. 3.8 is TEM/STEM control; 1.20 (STEM) and 1.23 (DIC) are
  image analysis outside AFM.
- Overlaps: 1.12's quality score is also a tip-degradation signal (3.10) and a reward for 3.1-style optimisation.
  2.10 is a twin we build; 3.1 and 3.10 come with their own twins (Asylum smartafm.com, Auburn emulator). None of
  these is DTMicroscope ([digital twins 2026](../concepts/digital-twins-2026.md)).
- Have clear numeric scoring: 1.20, 3.8, 3.10, 3.1 (randomised test samples). 1.12, 1.23 and 2.10 are judged
  on the demonstration.
- Access steps that take time: 3.1 forum invite and credentials; 1.12 Nanosurf SharePoint link (may need
  sign-in); 3.10 1.68 GB download.

## All challenges
Short titles; proposers, inputs and links are in the [full text](../raw/2026-12-14-miro-challenges.md).
Shortlisted ones are in bold.

### 1. Data analysis and reconstruction
1.1 ED indexing ambiguity (aspirin) · 1.2 Probabilistic inpainting and scan prediction · 1.3 Decision-making
forensics (LLM strategy) · 1.4 Molecular structure from high-res SPM · 1.5 Sub-diffraction PL prediction ·
1.6 Multiscale registration of electron tomograms · 1.7 CryoSXT-CryoET registration · 1.8 Segmentation QA
without ground truth · 1.9 TEM defocus/astigmatism estimation · 1.10 Real features vs artefacts (TEM) ·
1.11 Basement membrane segmentation · **1.12 AFM data quality (Nanosurf)** · 1.13 Force-spectroscopy segmentation
(Nanosurf) · 1.14 Force curve reconstruction (Nanosurf) · 1.15 Contact point detection (Nanosurf) · 1.16 SPARE:
low-dose SEM recovery · 1.17 Grain segmentation in HfO2 (scanning dielectric microscopy) · 1.18 Can we trust the
atoms? · 1.19 TileBac bacterial envelope · **1.20 STEM interatomic distances** · 1.21 Agent-guided steel phase
segmentation · 1.22 Correlative SEM/BSD/EDS/AFM · **1.23 AI strain vs DIC** · 1.24 C-AFM defect states in MoS2 ·
1.25 Defect detection from sparse STEM · 1.26 Viral attachment fingerprinting

### 2. Physics discovery
2.1 Ferroelectric domain dynamics · 2.2 Graphene force-field discovery · 2.3 Magic-angle graphene cascades ·
2.4 Reverse-engineer a 300 keV column · 2.5 Fast TEM sample simulation · 2.6 Atomic/mesoscale descriptors ·
2.7 Physics-based AFM digital twin · 2.8 Atomic structure from STEM · 2.9 Laser heating vs pulse width in TEM ·
**2.10 AFM thermal-drift twin** · 2.11 Single-bond kinetics from diffusion

### 3. Active experiment
**3.1 AC-mode optimisation on Asylum twin** · 3.2 SEM defect-hunt agent · 3.3 SEM metrology agent ·
3.4 RAINBOT colour matching · 3.5 AFM chemical interaction mapping · 3.6 Autonomous TEM for CNTs ·
3.7 TEM/STEM calibration · **3.8 Autonomous TEM/STEM alignment** · 3.9 TEM-view physics audit ·
**3.10 SPM tip degradation** · 3.11 Nanoparticle search and zone-axis alignment · 3.12 GUI instrument-control
agent · 3.13 AI skill factory · 3.14 Novelty discovery vs QC · 3.15 WaveMode imaging optimisation (Nanosurf) ·
3.16 Real tip position (Nanosurf) · 3.17 Navigation in 3D (Nanosurf) · 3.18 RL for atomic fabrication ·
3.19 Know when to stop · 3.20 Trust the field · 3.21 TwinLitho e-beam lithography · 3.22 Browser-based TEM
operation · 3.23 SEM 3-D surfaces · 3.24 SEM resolution/sampling/dose · 3.25 SEM autofocus-autostigmation
