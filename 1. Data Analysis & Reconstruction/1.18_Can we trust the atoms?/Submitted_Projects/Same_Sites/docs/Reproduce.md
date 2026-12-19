# How to reproduce Same Sites

For an offline demonstration start with [Inspect.html](../studies/benchmark/Inspect.html). GitHub displays HTML as a file. Download the project, extract it, and open the file in a browser. The links below use paths from the repository root.

The public copy leaves out six review receipts that the locks of `studies/cells/`, `studies/identity/` and `studies/neighbours/` list. The `check.py` commands for those three folders stop with a missing-file error there. `python verify.py` does not depend on them.

## Pick the question

| Question | Input | Evidence to inspect |
|---|---|---|
| Did the image pass? | All ten experimental ParticleLocSeg fields, starter detector | [Frame scores](../studies/benchmark/evidence/atoms/results/experimental/frames.csv), [image reliability](../studies/benchmark/evidence/atoms/results/experimental/coverage.csv) |
| Could we still measure the same spacings? | Raw reference-neighbour pairs, independent two-pixel assignment after filtering | [Pair rows](../studies/benchmark/evidence/atoms/results/experimental/pairs.csv), [detection and spacing notebook](../studies/benchmark/evidence/atoms/Same%20Sites.ipynb) |
| Can a change in length tell us which estimate to trust? | Wei field 0279 for the demonstration, all eligible pairs for the analysis | [Examples](../studies/pairs/study/Inspect%20pairs.html), [comparison](../studies/pairs/study/Report.md) |
| Did the raw pixels add information? | 96 synthetic development parents. Evaluation on 404 other parent IDs and four separate experimental or stress cohorts. | [Protocol](../studies/identity/Protocol.md), [training code](../studies/identity/methods.py), [held-out ranks and summary](../studies/identity/outputs), [notebook](../studies/identity/Identity.ipynb) |

A report of a missing spacing means the fixed detector no longer supports both original endpoints under the scoring rule. The microscope acquired one image. Smoothing changes our estimate.

## Run the checks

Use a fresh clone and Python 3.12. The first command checks the archived starter experiment without installing packages. The second group fits both ranking models and runs all secondary checks. The final command replays the earlier pair review. Each output folder must be new.

```sh
python -I -B check.py

python -m pip install -r studies/identity/requirements.txt
python -I -B studies/identity/check.py
python -I -B studies/identity/run.py scratch/identity-repeat
python -I -B studies/identity/compare.py scratch/identity-repeat

python -I -B studies/pairs/restore.py scratch/pairs
```

The root check reconstructs the archived [prediction table](../studies/benchmark/evidence/atoms/results/ladder/predictions.csv.gz) in a temporary directory. If you want to run the historical benchmark instructions from its own directory, decompress this file to predictions.csv alongside the compressed copy first. Preserve the CSV bytes. The earlier synthetic label files are stored in [ladder.zip](../studies/pairs/ladder.zip). The restore script checks all 6,144 individual input hashes.

For the figure use Matplotlib, NumPy and SciPy and run `python docs/figure.py`. To start from upstream data and detector weights, see [the starter instructions](../studies/benchmark/evidence/atoms/README.md) and [the pretrained model instructions](../studies/benchmark/study/README.md). The repository includes prepared experimental material under the cited source terms. It excludes credentials, raw source archives, original model downloads and private correspondence.

## Read the numbers with their denominators

The frame task asks what fraction of all images can be retained successfully. The pair task asks what fraction of accepted proposals preserve the same reference neighbours and meet the error tolerance. For the latter task each repeated-label group contributes equally to the primary comparison. The pooled count of usable measurements answers a different question. An image without any measurable original spacing cannot provide a successful pair, even when it passes the image test.

## Audit the nearest-neighbour decisions

Run `python -I -B studies/neighbours/check.py` from the repository root. This checks the 17 numerical files and recalculates the grouped comparison. For an independent distance calculation, run `python -I -B studies/neighbours/direct_check.py` after installing the identity dependencies. The [full replay](../studies/neighbours/README.md) starts from archived detector outputs. Open [the case viewer](../studies/neighbours/Inspect.html) locally to compare raw detections and reference positions.

## Inspect a five-site displacement

Open [the viewer](../studies/cells/Inspect.html) locally to see raw intensities and the two detector readouts. Verify the scored selection and full-cell rates with `python -I -B studies/cells/check.py`. Check the separate post-scoring counts with `python -I -B studies/cells/transitions.py`. The [cell study](../studies/cells/README.md) includes the hypotheses, calibration checks, replay commands and source attribution.
