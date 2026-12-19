# Microscopy Hackathon 2026-Project 1.13: data segmentation in force spectroscopy

Segmenting Nanosurf **WaveMode nanomechanical (WM-NMA)** maps of a **PS–LDPE polymer blend** into regions and estimating how many materials are present.

**Video:** [the open-model (Ergo running on NVIDIA H200 server) run of the analysis](https://drive.google.com/file/d/1497PdErA01zDesmK02UDhEZVR8AXSN0N/view?usp=drive_link)

**Team CNMS:** Jackson Bentley, Ralph Bulanadi, Asraful Haque, Apoorva Joshi.
The polymer electrolyte and zwitterion of the additional sample were synthesised by Michelle Lehmann; the film was prepared by Winnie Shi (CNMS, ORNL).
We thank Sumner Harris for access to the local model.

## Sample: PS-LDPE polymer blend
A blend of two immiscible polymers, so it phase-separates into domains of one polymer inside a matrix of the other.

| | polystyrene (PS) | low-density polyethylene (LDPE) |
|---|---|---|
| structure | amorphous, glassy | semicrystalline: crystalline lamellae in an amorphous matrix, branched chains |
| glass transition T_g | ≈ 100 °C | ≈ −120 to −100 °C |
| melting T_m | none | ≈ 105–115 °C |
| Young's modulus (room temperature) | ≈ 3 GPa | ≈ 0.1–0.3 GPa |
| expected in WaveMode maps | stiffer, less dissipative | softer, more dissipative; lamellae can appear as thin stiffer lines |

These are typical literature values, not measured here. The blend ratio and the polymer grades are not given in the dataset.

**In these scans:** the minority phase (droplets and larger domains, 8–34 % of the image) is stiffer than the matrix and is assigned to PS; the matrix to LDPE.
The thin fibres inside the matrix of the 95–96.5 °C scans are consistent with LDPE crystalline lamellae: they are stiffer and less dissipative than their surroundings
and almost disappear at 106 °C, inside the LDPE melting range. The file names give a value in "deg" (95.4–106) that is read as the sample temperature in °C during the measurement.

**Measurement:** Nanosurf WaveMode NMA in air at 4.9 kHz, MikroMasch SelfAdjust-Air probe (calibrated spring constant ≈ 0.31 N/m, resonance ≈ 78 kHz).
7 scans (three of 20 µm, four of 5 µm), each 512 × 512 pixels with one 612-sample force curve per pixel, each scanned forward and backward.

## Results (short)
* **Two phases** (droplets/domains vs matrix): GMM-silhouette gives k = 2 in all 14 maps (7 scans, forward and backward); 11 phase segmentation methods and 4 fibre detectors compared.
* **Needle network** (called fibres in the code) inside the matrix of the 5 µm, 95–96.5 °C scans: about 24–26 % of the matrix,
  almost absent at 106 °C (≤ 2 %). Chosen detector: threshold ridge on the topography; the label-free segment-level GMM finds the same
  24–25 %. Both are reproducible between scan directions.

## Contents
| path | content |
|---|---|
| `analysis/PS_LDPE_WaveMode_segmentation.ipynb` | main analysis notebook: force curves, features, phase segmentation, number of materials |
| `analysis/Segmentation_method_comparison.ipynb` | 11 phase methods, artifact fixes, consensus map, 4 fibre methods, three complete pipelines side by side |
| `analysis/segmentation_results/` | result figures and tables: one segmentation figure and class table per scan, `summary.csv`, method-comparison and fibre figures |
| `agent.md` | instructions for a local-model agent (text model + vision model) that interprets a new scan |
| `analysis/analyze_scan.py` | the agent's tool: analyses one `.nhf` scan of any size and writes `summary.json` and figures (`python analysis/analyze_scan.py <scan.nhf>`) |
| `analysis/compare_methods.py` | runs all 11 phase and 4 fibre methods on one `.nhf` scan and compares them (see below) |
| `analysis/methods.py` | the 15 methods, working on any scan size (used by `compare_methods.py`) |
| `analysis/pipeline.py` | force curves and per-pixel features shared by the comparison notebook |
| `analysis/external_methods.py` | the two complete pipelines in the comparison (slope k-means with lamella confidence, physical-feature GMM + MRF) |
| `analysis/nhf_reader.py` | reads `.nhf` (HDF5) files with pyfive, needed by the two tools above |
| `requirements.txt` | Python packages for the notebooks and tools |
| `data/README.md` | where to download the raw data |
| `wavemode_lamella_package/` | slope k-means phases and lamella detection calibrated on hand labels; used by the comparison notebook |
| `on_the_fly_analysis/` | analyses a scan while it is being measured: number of materials, fibre network, when the answer has settled (see its README) |

To rerun the notebooks, download the data (below) into `data/` and install `requirements.txt`; the notebooks are saved with all outputs, so they can also be read here directly.

## Data
The raw `.nhf` files are not in the repository (~690 MB each). Download them from the challenge dataset
([Google Drive](https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs?usp=drive_link));
[`data/README.md`](data/README.md) lists the files.
An additional scan (a different polymer material coated on a Si substrate) for testing the agent is on [Dropbox](https://www.dropbox.com/scl/fi/y5rot6dfoxrgd1u2g8p30/2026-12-16_22-55-11_Mode_Probe_Sample.nhf?rlkey=6jsbrgm3lrh591qmmci8d90m4&st=lwdazki1&dl=0).

## Comparing all methods on a new scan
```
pip install -r requirements.txt
python analysis/compare_methods.py data/<scan>.nhf            # forward + backward scan, all methods
python analysis/compare_methods.py data/<scan>.nhf --no-backward --k 3
```
Reads pixel count, samples per curve, tapping frequency and probe settings from the file, so it works on scans other than the
512 × 512 PS–LDPE ones. The force curves are processed once and cached, then all 15 methods run on them
(about 25 s for a 256 × 256 scan, about 75 s for 512 × 512 with both scan directions; a repeat run on the same file is faster).
It prints a table and writes to `agent_runs/<scan>/compare/`:
* `phase_methods.png` (+ `_backward`): topography and the 11 phase maps, each with its scores;
* `agreement.png`: how much each pair of methods agrees, and each method's forward/backward agreement;
* `consensus.png`: majority vote of the two-class methods and where they disagree;
* `fibre_methods.png`: the 4 fibre maps on the topography;
* `phase_comparison.csv`, `fibre_comparison.csv`, `summary.json`, `maps_*.npz`.

The main check is **forward vs backward agreement (ARI)**: the backward scan is an independent repeat of the same area, so a real
segmentation gives nearly the same map (ARI ≥ 0.8). On the PS–LDPE reference scan (95.4 °C, 11:41) the maps agree with the
notebook's (ARI 0.72–0.95 for the phase methods, Dice 0.79–0.94 for the fibre methods). The fibre methods were tuned on LDPE lamellae
in 5 µm scans; on other samples treat their maps as candidates.
