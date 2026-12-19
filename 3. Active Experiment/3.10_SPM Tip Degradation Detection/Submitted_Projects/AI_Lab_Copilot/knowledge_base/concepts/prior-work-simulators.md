# Prior work: AFM/SPM simulators and building blocks (scout, 2026-12-15, ~13:08-13:20)

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Scope: AFM image simulators with feedback, noise and scan artefacts; rough-surface generators for a "rough silicon"
class; published noise numbers. Excludes DTMicroscope, Auburn and open-SPM data (already in KB).
[V] = page/README/paper text read in this session; [U] = search snippet or memory only.
Effort = hours to get it into our Python 3.12 / Windows `microhack` env doing something useful.

## Bottom line

No open Python package combines tip dilation, a time-domain PID loop and scan artefacts. Our
`afm_loop.py`/`auburn_pid.py` plus Auburn dilation already cover more than any reusable tool found. The useful
reuse is recipes and parameter ranges (Gwyddion line-noise and spectral-synthesis definitions, SimuScan's
forward-model layer order, vendor noise floors), not code. Write the rough-silicon generator ourselves
(about 20 lines of numpy FFT synthesis); external generators are licence- or Windows-hostile.

## (a) AFM image simulators

| Item | What | URL / licence | Verdict | Effort | Src |
|---|---|---|---|---|---|
| Gwyddion synthetic modules (Spectral, Noise, Line Noise, PID) | GUI generators. Line Noise types: Steps (density per line, within-line fraction, cumulative), Scars (coverage, length px, length variance), Ridges, Tilt (offset dispersion), Hum (wavelength, spread, n sines/line). Spectral: PSD with rms, kmin/kmax, Gaussian/Lorentzian multiplier with correlation length, 1/k^p power; periodic, isotropic. PID module: simple feedback simulation | gwyddion.net, GPL-2+ | IDEA ONLY: copy the parameter sets into numpy. pygwy is Python 2.7 only; Gwyddion 3 gi bindings "fairly usable" but incomplete; not worth it | 2-3 h to reimplement steps/scars/hum/tilt | [V] user guide; [U] Gwyddion 3 FAQ |
| Necas & Klapetek, Synthetic data in quantitative SPM (review) | Recipe book: feedback via virtual PID on a force-distance model; tapping as damped oscillator; scars from line-noise tool; drift as displacement field v(r) ~ c*r; interference A sin(4 pi b/lambda); tip dilation; tip-convolution effect governed by one dimensionless group sigma*r/T^2 | mdpi.com/2079-4991/11/7/1746, CC-BY | IDEA ONLY: cite it as the methodological basis of our forward model | 0.5 h | [V] |
| SimuScan (Millan-Solsona et al., ORNL) | Synthetic labelled AFM images for segmentation. Forward model, in order: tip convolution (radius, cone angle, single/double tip) -> feedback effects (line drift, discontinuities, adhesion) -> electronic noise -> line-flattening errors; COCO masks. Generator is Python 3.10 but shipped as a closed standalone executable | Generator: zenodo.org/records/18134911; scripts github.com/Rmillansol/SimuScan-AFMtools (licence not checked); paper CC BY-NC-ND | IDEA ONLY: mirror its layer order and "flattening artefact" layer; maybe ADAPT the exe to generate an extra test set | 1 h (idea); 3-4 h to try the exe | [V] paper text; [U] repo |
| PyVAFM (Tracey et al., Aalto) | Modular virtual AFM: circuits (PLL, PI, scanner, cantilever) wired in Python, C core; reproduces scan-speed-dependent PLL delays at step edges | singroup.github.io/PyVAFM; CPC licence (non-free); Python 2.7, GCC, UNIX | SKIP code (Py2, nc-AFM focus); IDEA ONLY: block structure for our loop | - | [V] paper abstract/summary |
| afmize (Niina, Kyoto) | Pseudo-AFM image from PDB/xyz: rigid hemisphere-on-cone collision or "smooth" model; TOML config; `noise = "0.3nm"` in example | github.com/ToruNiina/afmize, MIT; C++14 + CMake, Unix-style build | SKIP for silicon; IDEA ONLY: hemisphere+cone tip = same as our dilation probe; 0.3 nm noise default | 3-5 h to build on Windows (not worth it) | [V] README |
| BioAFMviewer (Amyot & Flechsig, PLoS CB 2020) / Mat-SimAFM (Heath, MATLAB) | Interactive simulated scanning of biomolecules (tip shape, resolution); no noise/feedback found | PMC7710046; github.com/George-R-Heath/Mat-SimAFM | SKIP (biomolecules postponed per critique) | - | [U] |
| ppafm (Probe-Particle model) | Python/OpenCL high-res nc-AFM with CO tips; ML training-data workhorse | github.com/Probe-Particle/ppafm, pip | SKIP: atomic-scale, wrong regime | - | [U] |
| PID-tuning virtual TM-AFM (Sensors 2025, 25/14/4277) | SIMULINK virtual tapping-mode AFM used to build PID-gain lookup table vs phase lag | mdpi.com/1424-8220/25/14/4277 | IDEA ONLY: check if gain ranges match ours | 0.5 h | [U] |
| AFM-LLM-Defect-Guidance (Zhang et al. 2026) | Artefact classes (not tracking, tip contamination, streaks, spikes, drift/tilt/bow); synthetic ripple z + a|z| sin(2 pi f ...), a=0.40, f=0.01 px^-1 | arxiv.org/html/2602.04051; github.com/idealab-isu/AFM-LLM-Defect-Guidance | IDEA ONLY: artefact taxonomy for labels | 0.5 h | [V] |

## (b) Rough-surface generators ("rough silicon" class)

| Item | What | URL / licence | Verdict | Effort | Src |
|---|---|---|---|---|---|
| Own numpy spectral synthesis (Gwyddion "Spectral" recipe) | Random phases x sqrt(PSD), irfft2; PSD = self-affine C(q) ~ q^-(2+2H) between q_L and q_s cutoffs, optional Gaussian roll-off; rescale to target Sq | - | USE (write it): no dependency, seedable via our SeedSequence | 1 h incl. test that measured PSD slope = -(2+2H) | method [V] (Gwyddion guide) |
| SurfaceTopography (contact.engineering, Pastewka lab) | Topography I/O and analysis (PSD, ACF, rms height/slope); also a Fourier-synthesis generator (Generation module, Hurst, rms height or slope, short/long cutoffs) | github.com/ContactEngineering/SurfaceTopography, MIT | USE AS-IS for analysis/validation only if it pip-installs on Windows (compiled deps, muFFT; untested); generator API [U] | 1-2 h incl. install risk | [V] README (licence, pip name); [U] generator |
| Tamaas (EPFL) | C++ contact-mechanics lib with Python API; SurfaceGeneratorFilter / RandomPhase with isotropic PSD | tamaas.readthedocs.io; AGPL-3.0 | SKIP: AGPL, Linux-oriented wheels [U], overkill | - | [V] docs snippet |
| Pyrough (Amodeo) | 3D rough samples for atomistic/FE meshes; sum-of-trig real-space synthesis | github.com/jamodeo12/Pyrough; GPL-3.0 per mirror [U] | SKIP: mesh output, GPL | - | [U] |
| pySimFrac (LANL) | Rough fracture surface pairs (spectral, Gaussian) | github.com/lanl/pySimFrac | IDEA ONLY | - | [U] |

Silicon parameters to aim for [U, domain knowledge, verify on Naio data if any]: polished Si wafer Sq ~0.1-0.3 nm;
etched / "rough" Si Sq ~1-10 nm, H ~0.7-0.9, correlation length tens of nm. Tip dilation with R = 5-20 nm
will truncate the PSD tail: that is exactly the tip-limited-resolution signal the critique wants.

## (c) Noise numbers (vendor specs; bandwidths differ, not comparable 1:1)

| Instrument | Number | Src |
|---|---|---|
| Bruker Dimension Icon | vertical noise floor < 30 pm RMS (to 625 Hz); Z sensor 35 pm RMS imaging, 50 pm RMS 0.1-5 kHz | [U] KTH/Caltech manual snippets |
| Bruker FastScan | < 40 pm RMS height sensor; closed-loop Z sensor 30 pm RMS | [U] Boise State SOP |
| Asylum MFP-3D | noise floor < 30 pm; system noise < 60 pm (100 um lever) | [U] |
| Oxford Cypher ES | closed-loop Z < 50 pm; open-loop < 4 pm Adev (1 Hz-10 kHz); detector < 25 fm/sqrt(Hz) > 100 kHz | [U] |
| Nanosurf NaniteAFM (same vendor as Naio) | Z noise typ. 350 pm static mode (110 um head); ~30 pm dynamic (25 um head) | [U] Hannover Messe datasheet |
| afmize default | 0.3 nm Gaussian height noise | [V] |

Suggested sim ranges: white height noise 30-350 pm RMS (Naio-like static mode toward the high end); 50 Hz hum
from the Gwyddion "Hum" model; 1/f line offsets (Gwyddion "Steps"/"Tilt"); scars 0.1-1 % coverage, 5-50 px.

## Literature

- Necas D., Klapetek P., "Synthetic data in quantitative scanning probe microscopy", Nanomaterials 11, 1746 (2021). mdpi.com/2079-4991/11/7/1746. Review of every synthetic generator and instrument artefact model in Gwyddion; our forward-model citation. [V]
- Millan-Solsona R. et al., SimuScan, Nature Communications (2026), doi s41467-026-70421-3; eprints.whiterose.ac.uk/id/eprint/239265. Sim-to-real: YOLOv8/U-Net trained only on synthetic AFM with tip/feedback/noise/flattening layers reach F1 high, recall 0.98 (nanostructures) on real data; failure modes = tip wear, drift, out-of-distribution. Supports our "train on twin" claim and lists the gap we fill (tip-state change). [V]
- Tracey J. et al., "Flexible and modular virtual scanning probe microscope" (PyVAFM), Comput. Phys. Commun. 196, 429 (2015). Shows feedback/PLL delays at step edges grow with scan speed; analytic models miss this. Precedent for a time-domain loop. [V]
- Nony L. et al., nc-AFM simulator with PLL, arXiv physics/0701343. Older virtual nc-AFM with electronics. [U]
- Amyot R., Flechsig H., BioAFMviewer, PLoS Comput. Biol. (2020), PMC7710046. Simulated scanning of PDB structures. [U]
- Niina T. et al., J. Chem. Theory Comput. 16, 1349 (2020); afmize collision model. [U] (README [V])
- Zhang J. et al., "Artifact Removal and Image Restoration in AFM", arXiv 2602.04051 (2026). Artefact taxonomy and a synthetic ripple model with parameters. [V]
- Unnamed 2022 paper (PubMed 36599269): CNN trained purely on analytically simulated AFM distortions, training-set generator and real evaluation set released. Worth 15 min to find the repo; could provide a ready distortion generator. [U]
- Sensors 25, 4277 (2025): virtual TM-AFM in SIMULINK for PID gain scheduling. [U]
- arXiv 2506.23338 (2025): experimental confirmation that too-high integral gain adds topographic noise and feedback oscillation; useful as real-world anchor for our gain-sweep. [U]
- Jacobs, Junge, Pastewka, "Quantitative characterization of surface topography using spectral analysis", arXiv 1607.03040 (Surf. Topogr. 2017). PSD conventions, self-affine model, tip artefacts in PSD; basis for the rough-silicon generator and PSD noise-floor score. [U]

## Gaps / not checked

GSvit (Klapetek FDTD optics solver) is not an AFM simulator; not pursued. SPMsim, TopoGEN, PySPM not found
with AFM-sim functions in the time available. SimuScan-AFMtools licence and the 2022 CNN repo not opened.
SurfaceTopography Windows install not tested.
