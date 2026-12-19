# Rebuilding the scientific media

[Francisco Angulo de Lafuente](https://orcid.org/0009-0001-1634-7063) · Agnuxo1Lab · Challenge 1.18

The [films](../docs/pitch.md), [paper](../docs/summary.pdf) and [figures](../docs/figures/) are ready to use. These instructions are optional. The analysis and offline viewer work without fonts, speech models or Node.js. See the [storyboard](STORYBOARD.md), [timing](timing.json), [design](SPEC.md) and [technical review](REVIEW.md).

## Paper and illustrations

Run the following from the repository root in an environment with the [study dependencies](../requirements.txt). For the image panels use the three prepared data folders described in [reproduction](../docs/reproduction.md), including the supplement. Set `ATOM_STUDY_DATA` to that parent directory if it is outside `data/`, for instance `reproduction/full/data`. Use `$env:ATOM_STUDY_DATA="reproduction/full/data"` in PowerShell or `export ATOM_STUDY_DATA=reproduction/full/data` on POSIX. By default the figure code reads the published `results/` and `extra/` tables. To switch to a fresh run, point `ATOM_STUDY_RESULTS` and `ATOM_STUDY_EXTRA` at its `out/` and `extra/` folders.

```bash
python -m pip install fonttools==4.55.3 reportlab==4.2.5
python -X utf8 -m presentation.fonts
python -X utf8 -m presentation.art
python -X utf8 -m presentation.transfer
python -X utf8 -m presentation.animation
python -X utf8 -m presentation.noise
python -X utf8 -m presentation.summary --out Summary.pdf
```

The [font manifest](fonts.json) pins three families and their OFL texts to a specific Google Fonts revision. Downloads are verified before local font instancing. Source images and derived crops are written under `media/plates`. The presentation scripts scale raw arrays for display and draw symbols at recorded coordinates. Reference annotations are never inferred from the pictures. Plots go to `media/illustrations`. Figure fonts and compression can differ with library versions. The release illustrations used Pillow 10.4.0, NumPy 2.5.4 and SciPy 1.18.1 in a separate graphics environment. The study fit and audit used the versions in `requirements.txt`.

## Speech and film

The English and Spanish narration is synthetic. The [script](speech.json) provides pronunciation cues. The [storyboard](STORYBOARD.md) contains the plain-language transcript. The original speech environment used Python with NumPy 2.5.4, kokoro-onnx 0.6.1, ONNX Runtime 1.32.0 and soundfile 0.14.0 on CPU. Obtain `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [upstream release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) and put them in `models/`, or set `KOKORO_MODELS` to their folder. The script checks both digests. Use `python -X utf8 -m presentation.narration` in the speech environment. It builds the audio and caption tracks in `film/audio` and a timeline in `film/timing.json`. The British English voice uses 69% bm_george and 31% bm_lewis at speed 0.955. The Spanish voice uses 86% em_alex and 14% bm_george at 0.965. Both are original blends of the shipped Kokoro styles. No human voice sample was used.

Return to the study environment for the remaining Python commands. The viewer crops are drawn from the three screenshots in [viewer](viewer/). Screen 1 shows Wei image 0009, reference 342, zoomed with Gaussian enabled. Screens 2 and 3 show the held-out simulation set, PixelFlow ranking, at 50% and 75% retention. Screen 1 measures 663 × 702, screen 2 measures 1920 × 897 and screen 3 measures 1905 × 890. If the browser viewport changes, update the CSS windows in film.py. The figure builder checks the measurements from source and writes a [plate manifest](plates.json). The original instrumental track in [score.py](score.py) is synthesized locally from notes and a fixed seed. The mix favours speech, with no imported audio. The recorded render used Node.js 24, [Hyperframes](https://github.com/heygen-com/hyperframes) 0.10.46 and FFmpeg 7.1 with FFprobe, libass and x264. Obtain [GSAP](https://gsap.com/docs/v3/Installation/) 3.15.0 under its upstream license. One way to stage it in the local working copy is given below. The composition builder validates its SHA-256 digest.

```bash
npm install --ignore-scripts --no-save --package-lock=false gsap@3.15.0
python -c "from pathlib import Path; import shutil; p=Path('film/assets'); p.mkdir(exist_ok=True,parents=True); shutil.copyfile('node_modules/gsap/dist/gsap.min.js',p/'gsap.min.js')"
python -X utf8 -m presentation.documentary
python -X utf8 -m presentation.score
python -X utf8 -m presentation.film en
python -X utf8 -m presentation.film es
npx hyperframes@0.10.46 check artifacts/master-en --samples 33
npx hyperframes@0.10.46 check artifacts/master-es --samples 33
npx hyperframes@0.10.46 render artifacts/master-en --quality delivery --fps 30 --workers 2 --no-browser-gpu --output artifacts/master-en/main.mp4
npx hyperframes@0.10.46 render artifacts/master-es --quality delivery --fps 30 --workers 2 --no-browser-gpu --output artifacts/master-es/main.mp4
python -X utf8 -m presentation.finish caption video qa sheet
```

The assembly step re-encodes each language master with its own stereo mix and burnt-in captions. It also writes SRT, WebVTT and measurements under `artifacts/delivery/`. The master is an intermediate file. Compare the final two encodings with the [English](../docs/video/QA-en.json) and [Spanish](../docs/video/QA-es.json) reports. Browser rasterization, local speech synthesis and codec builds may change timings or bytes. The scientific audit compares numerical measurements directly. See [NOTICE](../NOTICE.txt) for data and software credits.
