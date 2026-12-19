# Which SEM mask should a scientist inspect first?

**Dataset 3 only.** We used 2D FIB-SEM. Neither placenta nor CryoET was used for training, tuning or evaluation of these results.

A reviewer has one SEM image and several masks. A missed crack and an unnecessary stop have different costs. The software recommends a candidate for inspection. It does not decide when to stop milling.

| Known candidate set | First choice | Development evidence |
|---|---|---|
| Four anonymous masks including one proofread | Highest learned preference for the proofread source | 156/169 correct (92.31%), 20 grouped folds |
| Three anonymous model outputs without a proofread candidate | Highest predicted mean intersection over union (mIoU) | 108/169 best (63.91%), 161/169 within one percentage point, 10 grouped folds |

**The caller supplies the appropriate set.** The program uses the number of masks to choose the scorer. It cannot detect whether an arbitrary set contains a proofread candidate. Quality order and source identity are different targets.

[Visual guide to all four algorithms and the final experiment](experiments/top_two/README.md)

## Run the final model

Use Python 3.11, extracted Dataset 3 TIFFs, data.csv and the released training key. [Source code](sem_select.py) separates training and inference. Training both models from scratch processes each training frame twice. Load only trusted locally trained joblib files.

```sh
python -m pip install -r requirements-selector.txt
python sem_select.py train dataset3 sem.joblib
# From the repository root, using the released img_0001 paths
base=dataset3/data/hackathon/batch_01/adaptive_polish
image="$base/sem-A/img_0001.tif"
python sem_select.py rank sem.joblib "$image" "$base/sem-A_labels/img_0001.tif" "$base/sem-B_labels/img_0001.tif" "$base/sem-C_labels/img_0001.tif" "$base/sem-D_labels/img_0001.tif"
# Model-only demonstration using a preselected subset of this training example
python sem_select.py rank sem.joblib "$image" "$base/sem-A_labels/img_0001.tif" "$base/sem-C_labels/img_0001.tif" "$base/sem-D_labels/img_0001.tif"
```

Use a 1024 × 1536 grayscale TIFF with Dataset 3 pixel spacing metadata and matching integer masks (classes 0–4). The two example commands represent different candidate sets. In the second, supply all three model masks. Each output line gives a file, rank and score. Inspect every rank-1 row. Identical masks and equal scores share rank (1, 1, 3), with tied=true and identity=null. File order only stabilizes display. A tied winner leaves the entire source assignment unresolved. For a unique winner, ambiguous remaining assignments also return null. This training example tests the interface only. A four-candidate preference score is relative, not a probability. Three-candidate scores estimate mIoU. Identity is omitted via a null value in that mode.

The training key identifies sources and provides the reference for computing training targets. The rank command reads no key, manifest or reference path. We smoke-tested both commands in a folder without those files. The fitted deployment model uses all released training frames. The tables below use held-out predictions from frozen features, not predictions on the training set.

## Three model masks only

We removed the human candidate before calculating peer agreement, ranges and other relative features. A 96-tree Extra Trees regressor learns to predict mIoU from image contrast, vacuum uniformity, mask geometry, coating, defects and candidate agreement. We average IoU over classes present in either mask including background. Held-out references supply evaluation targets only. We excluded related groups from training in each fold.

| Measure | Grouped result |
|---|---:|
| Selected the highest-mIoU mask | 108/169 |
| Entire order correct | 99/169 |
| Selected within 1 percentage point of best | 161/169 |
| Mean IoU of selected masks | 97.06% |
| Mean IoU of best available masks using hindsight | 97.44% |
| Mean IoU always choosing M1 / M2 / M3 | 94.03% / 95.70% / 92.28% |

## Four anonymous masks

In 20-fold grouped cross-validation on 169 SEM frames, ranking all four candidates by pairwise preference recovered **156 human masks (92.31%)**. The existing joint assignment recovered 140 (82.84%). This measures source identification. Segmentation accuracy requires a separate evaluation.

## Where the current method places the human

For each candidate, take the highest total assignment score among the six permutations that designate it as human. Rank those four scores.

| Human rank | Frames | Cumulative coverage |
|---|---:|---:|
| First | 140 | 82.84% |
| Second | 17 | 92.90% |
| Third | 10 | 98.82% |
| Fourth | 2 | 100.00% |

## What changed

| Method | First | Second | Third | Fourth | Top two |
|---|---:|---:|---:|---:|---:|
| Current joint assignment | 140 | 17 | 10 | 2 | 157 |
| Binary classifier | 129 | 30 | 6 | 4 | 159 |
| Binary shortlist then pairwise ranking | 152 | 7 | 6 | 4 | 159 |
| Pairwise ranking across all four | **156** | 13 | 0 | 0 | **169** |

The binary Extra Trees classifier (200 trees, seed 29) scores each candidate independently. The second stage compares the two finalists using logistic regression trained on human versus model feature differences in both orders (C = 0.03, no intercept). Ten misses occurred before the final comparison because the human was outside the shortlist. Seven occurred in the final comparison. The two-stage method corrected 20 original misses and introduced eight.

Applying the same linear preference weights to all four candidates removes the shortlist restriction. This corrected 23 original misses and introduced seven. All 13 remaining misses placed the human second.

## Which measurements helped?

Features are standardized across the four candidates within each frame. At pixels where labels disagree, measure boundary counts and mean absolute SEM intensity differences across short and wider spans in four directions, separately for all boundaries, GIS contacts and defect contacts. Scale intensity by the frame standard deviation.

| All-candidate ranker | 20-fold first | 10-fold first |
|---|---:|---:|
| Existing 85 features | 140 | 137 |
| Add five class transition counts | 141 | 140 |
| Add local boundary counts and SEM contrast together | 156 | 156 |

The last comparison tests the combined measurements. It does not isolate intensity from boundary counts.

## Validation limits

All 67 similarity groups stayed intact within each split. The 10-fold rerun on the same frames gave 139 current, 152 two-stage and 156 all-candidate first choices. Top-two coverage for the all-candidate ranker was 168/169 in that rerun. These are exploratory development results. Test on independent acquisitions before assuming the same performance or guaranteed top-two coverage.

## Secondary source assignment

Fix the highest preference as human, then maximize the original ridge assignment score over the six remaining permutations. Exact four-source recovery increased from 117/169 (69.23%) to 128/169 (75.74%). Correct individual assignments rose from 547/676 to 582/676. Rows are true sources and columns are predictions.

| Source | Human | M1 | M2 | M3 |
|---|---:|---:|---:|---:|
| Human | 156 | 6 | 4 | 3 |
| M1 | 1 | 141 | 9 | 18 |
| M2 | 4 | 4 | 149 | 12 |
| M3 | 8 | 18 | 7 | 136 |

## Scientific review

Inspect raw SEM contrast at disputed boundaries, including lamella contacts, small cracks and local GIS thickness. Geometry, edge roughness and local intensity variation give complementary evidence. The defect columns had lower median contiguous GIS thickness than other supported columns on 24 of 30 marked frames. This is a spatial association in snapshots. It cannot establish whether thinning occurred before cracking. Shared omissions may leave no disagreement signal. A model differing from a proofread annotation needs expert review before drawing conclusions about label quality.
