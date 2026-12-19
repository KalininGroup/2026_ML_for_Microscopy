# External sources

The MIT licence of this repository ([LICENSE](LICENSE)) covers the authors' own code and texts. The material listed here
comes from others. It is not covered by that licence and stays under its owners' terms.

## Challenge 3.10: starter package of the organisers

Simulator, scans, scoring code and baseline of challenge 3.10, SPM tip degradation detection, Microscopy Hackathon 3, by
Mohtadin Hashemi, Auburn University. The package itself is not included. Parts of it that are in this repository:

- `copilot/detect/segment_tip.py`: `combine_channels`, `level_image` and `isotonic_increasing`, from the baseline
  (`evaluation/baseline.py`).
- `copilot/contracts.py`: `_depth`, `_reach`, `render_tip`, `tip_reach_nm` and `tip_half_width_px`, from
  `simulator/tips.py`.
- `scripts/auburn_fast.py`: follows the structure of the package's simulator.
- Figures in `results/`, in `tour/index.html` and in the video that show the organisers' simulated scans.

Some of the organisers' scans are derived from Heath-AFM-Lab/afMLevel-data
(https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data, doi:10.57967/hf/11026), licence CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/); original AFM data: Pyne Lab, University of Sheffield (Pyne et al., Nat.
Commun. 12, 1053 (2021); Diggines et al., Phys. Chem. Chem. Phys. 26, 25798 (2024)). Changed by the organisers (cropped,
resampled, simulated acquisition and tip state) and by us (levelled, coloured, annotated). Other scans are based on
SimuScan (Millan-Solsona et al., 2025).

## Challenge 1.12: scans of Nanosurf

The 40 scans "Roughness silicon" of challenge 1.12, Microscopy Hackathon 3, by Héctor Corte-León and Hans Gunstheimer,
Nanosurf. The scan files are not included. All real AFM images and values in `results/track_q`, the quality page
pictures in `tour/index.html`, the report, and the pictures `video/anim/report_page_example.png`,
`video/anim/hector_screen_clara_b_3.png` and `video/sketches/hector_screen_clara_b_3.png` are made from them.

## MCP logo

Used in the overview figure, in the guide, in the report and in the video (`results/report_grill/pictograms/mcp.png`,
`video/sketches/mcp_logo.svg`): Model Context Protocol project, github.com/modelcontextprotocol/docs, `favicon.svg`, MIT
licence, via Wikimedia Commons `File:Model_Context_Protocol_logo.svg`; a trademark of its owner. The copyright notice
and the full licence text are in the LICENSE file of that repository.

## Methods we implemented from the literature

- Speed rule compared with our speed planner: Nguyen, Juma, Otieno, Nguyen, Lee, "A Preemptive Scan Speed Control
  Strategy Based on Topographic Data for Optimized Atomic Force Microscopy Imaging", Actuators 14(6):262 (2025). Our own
  implementation; no code of the authors is included.
- Blind tip estimation (`copilot/tip/`): J. S. Villarrubia, "Algorithms for Scanned Probe Microscope Image Simulation,
  Surface Reconstruction, and Tip Estimation", J. Res. Natl. Inst. Stand. Technol. 102, 425 (1997). Our own
  implementation.

## Dependency

- DTMicroscope (https://github.com/pycroscopy/DTMicroscope, MIT licence), installed by `environment.yml`; not included.
