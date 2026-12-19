# Atomic-column identity and spacing reliability

[Read the findings](Report.md) · [Open the executed notebook](Identity.ipynb) · [Frozen choices](Protocol.md) · [Sources](Data.md)

The primary comparison asked whether raw pixel measurements improve a detector and geometry model at the same acceptance rate. On Wei the gain was +0.27 points. The prespecified threshold was +3. Results across the two detectors and five evaluation cohorts are included, even when eligibility checks failed.

## Reproduce the experiment

Run the following commands from this directory. The tested CPU environment used Python 3.12.12, NumPy 2.2.6 and SciPy 1.18.1. Use a fresh virtual environment. Allow a few minutes on a laptop. No pretraining downloads or GPU are needed.

```sh
python -m pip install -r requirements.txt
python -I -B check.py
python -I -B run.py ../scratch/identity-repeat
python -I -B compare.py ../scratch/identity-repeat
```

Choose an unused output path. The default outputs folder is already populated. The last command checks all 34 model, ranking, score and analysis files against the reference run. Other library builds may change floating-point rounding or compressed bytes. Keep the original line endings for hash checks.

To re-execute the notebook, install Jupyter, pandas 2.3.3 and Matplotlib 3.11.2. Run the cells with this directory as the working directory. The plotting cell regenerates Identity.png. The optional book.py builder also needs nbformat and nbclient.

## What the archive includes

- inputs/ separates images and detector observations from reference coordinates and assignments. The archived U-Net and starter have already processed both image versions. This study refits the pair rankers from development parents, then predicts and scores all evaluation groups. The earlier raw-image detector reconstruction has its own instructions in the benchmark study. The optional staging scripts prepare.py and historical.py document the original private tree. They are unnecessary for this replay.
- history/ holds the original challenge results. The methods do not edit the detector coordinates or replace the official image scorer.
- outputs/group-rates.csv gives each active group equal weight. outputs/curves.csv contains pooled counts and matched errors. The last three metadata records trained.json, predictions.json and scored.json record each stage. The column effect in group-rates.csv compares the pixel score to the best rival in that row. For the primary pixel-minus-geometry contrast, subtract the geometry column or use gain_by_rival_pp.geometry in metrics.json.
- Two design proposals ([first](reviews/Codex-design.md), [second](reviews/Claude-design.md)), two critiques ([first](reviews/Codex-response.md), [second](reviews/Claude-response.md)) and the [decision](reviews/Decision.md) record how the study changed. Earlier proposals include claims the final protocol rejected. No physical microscope or new reader took part.
