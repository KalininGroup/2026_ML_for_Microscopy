# ChromaGuard Research Studio | Quantum Nexus

Interactive proof of concept for Hack the Microscope 2026, AISCIA Informatics, SDL Digital Twin Camera Filter Challenge. Developed in Qatar.

## Quick start (no installation)
Extract the ZIP and open `index.html` in Chrome or Edge. The entire browser simulation is contained in this file: no CDN, internet connection, API keys or dependencies are needed. If your browser policy blocks local HTML, run `python server.py` and open `http://127.0.0.1:8765` instead.

## Demonstrate in 60 seconds
1. Open Digital twin. The warm-light scenario has glare at B3 and an obstruction at D5.
2. Move the colour cast/exposure/gradient controls; raw and corrected images and metrics are recalculated from the generated pixels.
3. Choose Stress test; choose Spatial reference to compare a separate experimental spatial correction method. Select Wipe compare and drag its divider.
4. Select a well and inject an artifact. Toggle Ground truth; inspect detection and colour swatches. Lower the detection threshold for higher sensitivity.
5. Go to Experiments and run 12 scenarios, then replay any scenario and export CSV.
6. Show Research evidence for the separately reported actual benchmark (4.860 score and 99.37% hard F1).
7. Open System & team to show the architecture, Quantum Nexus authors and Qatar identity.

Export experiment creates a JSON record with PNG data URLs, settings, per-well results and metrics. PNG exports a presentation-ready comparison image. Presentation mode hides the main header/footer (Esc restores them). Guided demo runs a sequence of presets.

## Actual local v0.3 inference (optional)
The browser engine is an independent reference-pixel correction/heuristic detector, **not** the trained Extra Trees model. The real-model option runs the genuine local evaluated candidate; no weights are included in this ZIP because the trained weights remain on the author's laptop. The server checks the exact expected SHA-256 model and the successful seed-17 benchmark's filter/model hashes, then uses `variants_v03/learned.py` with its adjacent `detector_v03.npz`. Do not change those files or normalize their line endings.

In PowerShell, from the extracted folder:

```powershell
python .\server.py --project "$HOME\ChromaGuard-Qatar"
```

Open http://127.0.0.1:8765 and select **Model connection / real image → Check model connection**. This requires the existing NumPy/OpenCV installation and the local research project containing `results_v03.json` and the variant files. If the model does not load, browser simulation still works. The server binds only to loopback and accepts inference requests from its own browser origin. Do not expose it publicly; it is a demonstration server, not a hardened deployment.

To run the actual model on a supplied image, provide a photograph and a JSON object with its true well centres, radii and plastic reference RGB. See `example_geometry.json` for the **synthetic** geometry format (do not use it for unrelated photos). Image sizes up to 8 megapixels are supported by the adapter. Real-image mode reports flagged wells but no accuracy or colour error without ground truth. Reset returns to simulation.

## Scientific boundaries
- All live synthetic metrics are calculated from generated pixel values and known simulated labels. The browser detector uses only image pixels and geometry; ground truth is used for evaluation, not prediction. Its appearance score is a heuristic RGB statistic, not a calibrated probability.
- Browser MAE uses median well-centre RGB values, excludes injected artifacts from aggregate colour MAE, and is not the official matching/stability/composite score.
- Global and spatial browser normalization are independently implemented demonstration methods. Spatial correction is not the final learned v0.3 architecture.
- Reported actual local benchmark: seed 17, 435 public photos, hard score 4.860192839608576, F1 0.9937304075235109; matched baseline 6.848 (rounded). Improvement ~29.03%. Group-disjoint OOF hard F1 97.92%; plain OOF F1 17.39%. These are development results, not hidden leaderboard or live robot validation.
- The site is a research prototype and does not control a physical microscope or robot. No official endorsement or national impact claim is made.

## Repository and references
- https://github.com/othmanayari049-wq/ChromaGuard-Qatar (development commit `930733ee15e05bce15d8cd4452610287dffda0df`)
- https://github.com/souhilsid/SDL-Filter-Challenge
- https://challenge.aiscia.com/microscopy-hackathon-1
- https://kaliningroup.github.io/mic_hackathon_3
- https://www.npc.qa/en/qnv/pages/default.aspx

## Authors
Mohamed Othman Ayari (first author), Mohamed Othman Awsat Ayari, Ahmed Othman Ayari. Team Quantum Nexus. No author portraits are fabricated.
