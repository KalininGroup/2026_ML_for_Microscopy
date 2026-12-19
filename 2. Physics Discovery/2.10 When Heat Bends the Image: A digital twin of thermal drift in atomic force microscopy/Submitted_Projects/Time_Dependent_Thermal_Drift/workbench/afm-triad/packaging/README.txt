AFM TRIAD v1.0.0 - Integrated AFM Scientific Workbench (Windows x64 Portable)
==============================================================================
HOW TO USE
1. Extract this ZIP to any writable folder (paths with spaces are supported).
2. Double-click AFM-TRIAD.exe. The local workbench opens in your default web browser.
3. No Python, Node.js, browser extension, API key or internet connection is needed.
4. To close the application cleanly, open the "About & limitations" tab and click
   "Quit AFM TRIAD". Closing only the browser tab leaves the local server running.

WHAT IS INCLUDED
- SIMULATE (Challenge 2.10): thermal drift digital twin (synthetic input only).
- ASSESS (Challenge 1.12): interpretable AFM image quality score.
- RECONSTRUCT (Challenge 1.14): undersampled force-curve reconstruction.

IMPORTANT SCIENTIFIC AND DATA NOTES
- The bundled demo inputs are SYNTHETIC and generated analytically for software
  demonstration only. They are NOT experimental data and are not used as scientific evidence.
- The real scientific evaluations live in the three standalone projects and their reports,
  figures and posters. This application reuses the standalone scientific engines.
- SIMULATE uses illustrative assumed parameters, not a calibrated real AFM instrument.
- ASSESS has no verified real quality labels and is not a verified tip-degradation detector.
- RECONSTRUCT in this app is offline subsampling only; no instrument speed-up is claimed.
  Interactive uploaded-NHF mode uses a small training subset and is a demonstration output.
- You may load your own authorized Nanosurf NHF files for interactive ASSESS / RECONSTRUCT.
  Files stay on this computer; only 127.0.0.1 (loopback) is used.
- Raw NHF datasets are not redistributed in this package because redistribution permission
  from the dataset owners is not established.
- This is an internal research deliverable. No official competition submission was made.

TROUBLESHOOTING
- If the browser does not open automatically, wait a few seconds and open the address
  printed by the launcher. Windows may ask for confirmation for a newly downloaded app.
- Only one local session is needed per user. The server binds to 127.0.0.1 on a free port.

Version 1.0.0 - 17/18 December 2026 - dFRYX LAB / AFM TRIAD mission
