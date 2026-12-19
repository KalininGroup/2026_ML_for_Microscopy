# 1.8 · Rank candidate masks

The learned scorer picked the proofread mask on 159/169 SEM images, including 42/44 reserved images. The fixed rule picked 34 and 7 respectively. On the seven labeled volumes the revised rule won once, lost twice and tied four times against the learned rule.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.8 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.13 on CPU. Keep the two original archives named `CryoET_Synaptic_Vesicle.zip` and `dataset.zip` together. Allow 15 GB for the extracted volumes plus space for the feature cache. The SEM folder must contain `data.csv`, `key.csv` and the relative image and mask paths referenced in them. Leave batch names intact because they determine the split.

```sh
python3 -m pip install -r requirements.txt
export MASK_ARCHIVES=/absolute/path/to/volume-archives
export MASK_SEM=/absolute/path/to/dl_lamella
JOBS=1 bash run.sh
```

The pipeline extracts TIFFs, measures features, reads development and reserved references separately and fits randomized trees on development groups. The revision can fall back to the fixed ranking when two boundary tests agree. Inspect `ranking.csv` for 3,756 rows covering 1,252 masks and three methods across 236 cases. An empty reference means the organizer has withheld the answer. WL019 informed the revision. Its improvement is retrospective.

## Verification scope

Starting from the original archives and SEM files reproduced all 3,756 ranks. The pipeline extracted 650 TIFFs, recomputed features and reference scores, and wrote the same ranking table byte for byte as a refit on the archived features.
