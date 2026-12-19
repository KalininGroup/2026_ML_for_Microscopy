# CryoTrust · Discovery in Focus

Microscopy Hackathon 3 · Challenge 1.8 · Dataset 3

CryoTrust ranks four segmentation candidates for each cryo-FIB SEM image and highlights disagreements for human review. Eight scoring methods use the images and masks alone. The separate evaluation measures recovery of the proofread candidate on the released set.

## Run locally

1. Install Python 3.10+ with pip and venv. Obtain the [Dataset 3 release](https://zenodo.org/records/24786597). Place `data.csv` and the extracted `data/` directory in `dataset3/` under this folder. For example, the first TIFF should be reachable at the relative path listed in the first row of the CSV.
2. Run `python3 demo.py --research-bundle outputs/research`, then `python3 demo.py --bundle outputs/research` from this folder. Use `py demo.py` on Windows. The first launch installs NumPy, SciPy and Pillow and computes the scores. The key is unnecessary for the viewer.
3. Open [the viewer](http://127.0.0.1:8765/) for the guided tour or start directly with [independent review](http://127.0.0.1:8765/independent) before seeing rankings. See [DEMO.md](DEMO.md) and [INDEPENDENT.md](INDEPENDENT.md). Stop with Ctrl+C.

## Supervised selection

See [PROOFREAD-RANKING.md](PROOFREAD-RANKING.md) for four-candidate proofread
identification and three-candidate quality ranking. The offline dashboard
uses aggregate results only. [EVALUATION.md](EVALUATION.md) explains how to
replay grouped validation with Python 3.11, the extracted images and a
separately obtained training key. Keep the trained model and key local.

## Reproduce the report

After building the bundle above, use the complete dataset and a fresh destination.

```sh
python3 demo.py --bundle outputs/research --grouped --freeze outputs/grouped
python3 demo.py --bundle outputs/research --check-snapshot outputs/grouped
.venv-demo/bin/python evaluation_report.py outputs/grouped dataset3/key.csv outputs/grouped-report
```

Only the last command needs the reference. Open `outputs/grouped-report/dashboard.html`. The 118 development images select one of six weighting rules. The other 51 images provide a retrospective grouped check. Earlier work used the same dataset, so independent validation remains open. Follow [EVALUATION.md](EVALUATION.md) for the offline evaluator. Obtain the matching key separately and keep it outside the viewer. The experiment ID depends on source files and library versions. Compare methods on the same run. Selection agreement does not establish pixel accuracy.

Run `.venv-demo/bin/python -m unittest discover` for synthetic tests. For browser checks install `requirements-ci.txt` in the same environment, install Chromium with `python -m playwright install chromium` and run `python -m unittest viewer_smoke` with that interpreter.

## Credits

Discovery in Focus · Adesh Deshmukh, Chelsea Zhao, Aashritha Narala, Bryson Hedrick, Lilia Kukovska and Nuh Enes Sakallı.

Data by Berger & Darrow, [Dataset 3 v1](https://zenodo.org/records/24786597), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The viewer scales the grayscale display and adds crops, colored masks and disagreement overlays. This source package excludes the images, reference key and reviewer records.

See [code provenance](PROVENANCE.md) for the exact commits and the scope of this archive. The checksums for all archived files are in `source.json`.
