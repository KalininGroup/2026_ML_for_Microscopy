# Calibrate before you reacquire — browser demo

Extract this ZIP, then run: python3 -m http.server 8000 --directory dist
Open http://localhost:8000 for the game. Try /calibrate.html for the anomaly and budget lab, /judge.html for the 60-second mode, or /console.html for the full SEM console. The pitch and large supporting downloads are linked on the live project page.

Recorded microscopy crops and masks: Bachmann et al., HCCI v1, https://doi.org/10.5281/zenodo.21931379 (CC BY 4.0). Center cropped, resized and overlaid for display. Independent cropped images in judge mode: Shin et al., https://github.com/seoleuns/SEMdenoising (MIT; included in dist/assets/shin-MIT.txt). Three.js license included in dist/vendor. Challenge starter: https://github.com/DL4EM/michack3-reliable-sem. Code, editable report, and numerical analysis: https://sem-scan-console.stochasticcockatoo.chatgpt.site/project. No live microscope control.

The original authoring script build_game.py takes the original challenge starter checkout from HCCI_STARTER and uses the labeled 1024px crops. You don't need to run it to play.
