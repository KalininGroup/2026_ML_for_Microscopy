# Same Sites | Challenge 1.18

Can a frame that passes the detection test still lose a measurement? Yes. On experimental frame 03 the smoothed F1 was 0.899, yet seven reference spacings available on the raw image disappeared. These are lost matches, not evidence that the physical columns vanished.

## Earlier study and supplements

The original 1.18 findings remain below. [The supplement](Supplement.md) covers the pretrained detector and additional assignment check. [Compare detectors on Wei](study/Open.html). The original PDF and video cover the starter experiment. Rebuilds should use a working copy. See each supplement for its own reproducibility instructions.

## Start here

1. Open [Inspect.html](Inspect.html) in a browser. Frame 03 starts with the warnings visible. Reveal the references. Compare frames 04 and 06. Try the noise slider. This uses the ten experimental test frames, independently of any external website.
2. Read [the two-page summary](Scientific%20summary.pdf) or watch [the silent, captioned video](Project%20video.mp4). The transcript captures the explanatory captions.
3. See [the executed notebook](evidence/atoms/Same%20Sites.ipynb) or its [HTML export](evidence/atoms/Notebook%20export.html) for the frozen image-ranking experiment. The newer site analysis is in the top-level viewer, scripts and checks. All study outputs here come from prior work dated 14–15 December 2026 in Erlangen, before the event launch.

## Run locally

Unzip into a short writable path and work from this README's directory. The standard library check uses CPython 3.12.12. Use Python without optimization. verify.py checks the full file manifest, recomputes warnings for every evaluation image, validates the saved uncertainty calculations and checks the package again. No network access or GPU is needed. The numerical check also uses the pinned Python dependencies, reruns the experimental detector, recomputes flags and verifies the viewer. Use a disposable working copy because generated check files are rewritten.

```powershell
python -I -B verify.py
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r evidence/atoms/requirements.txt
& $py -I -B verify.py --full
```

[Full source-data instructions](evidence/atoms/README.md) give the two original input filenames, SHA checks and command-line workflow. Run those commands from evidence/atoms. Default notebook execution reads stored tables. Running evaluate.py on the original data repeats inference. Keep external downloads outside the archive. For your own two aligned predictions, use image_id,method,x,y columns. Give one row per detection. For an empty list supply a row with blank coordinates. Both detectors must use the same coordinate system.

```powershell
python -I -B review_peaks.py evidence/atoms/results/experimental/predictions.csv flagged.csv
```

Expected result is 32 rows. The script refuses to overwrite an existing output. It does not read ground truth. A raw detection farther than twice the scorer radius from every smoothed detection cannot share a valid match with a smoothed point. This does not certify that the raw peak is genuine. The spatial agreement image score and the later four-pixel site flag answer different questions.

## Evidence map

- [Fixed comparison](evidence/atoms/Confirmation.md) and [implementation](evidence/atoms/evaluate.py). Validation uses 96 base scenes. Testing uses 404 other scenes and all 12 variants per scene, plus ten separately reported experimental frames. No learned detector was trained.
- [Experimental predictions](evidence/atoms/results/experimental/predictions.csv) and [synthetic predictions, compressed](evidence/atoms/results/ladder/predictions.csv.gz). The official CSVs include raw, Gaussian and agreement. Agreement ranks the existing Gaussian predictions, without changing their positions.
- [Per-frame audit](checks/frames.csv), [warnings and controls](checks/flag_summary.csv) and [uncertainty check](checks/recalculation.json). The site-level question came after initial scoring and is exploratory. The count gap retains two more synthetic passes than agreement at 75% coverage. Two simpler disagreement controls flag the same sites on the ten frames.
- All reference-derived measurements use approximate annotations. Zero experimental smoothed frames failed the F1 threshold. No evidence of deployment benefit, strain accuracy or superiority across new materials follows.

## Sources and contribution record

Henrik Eliasson, [Model Weights and Data](https://doi.org/10.5281/zenodo.10887716), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study uses coordinate conversion, selected array copies, smoothing, derived measurements, overlays and summary graphics. Starter code by the [MIC Hackathon 3 challenge contributors](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/a7647e7f460058a2b97b1b902af93f073dd290aa), [MIT terms](evidence/atoms/upstream/LICENSE). Codex implemented and ran the analysis, checks, figures, viewer and reporting. Claude Fable 5.2 reviewed selected evidence and criticized the proposed comparisons. It did not rerun this package. The original study documents describe earlier stages of that review.
