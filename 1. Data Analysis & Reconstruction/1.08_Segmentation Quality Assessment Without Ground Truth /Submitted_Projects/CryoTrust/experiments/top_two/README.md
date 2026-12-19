# Final stretch · Should we switch to the runner-up?

**Final result — 156/169 (92.31%).** We kept the original four-mask selector. One extra correct pick on the 20-fold split disappeared when we changed the split.

| Grouped validation | Original | With correction | Recovered | Lost |
| --- | ---: | ---: | ---: | ---: |
| 20 folds | 156/169 | 157/169 | 1 | 0 |
| 10 folds | 156/169 | 156/169 | 0 | 0 |

Only frame 0162 changed from wrong to right on the 20-fold split. We had already inspected failures on these images, so this is an exploratory sensitivity check on the same 169 frames. It provides no independent test of generalization.

## Four algorithms on frame 0012

![Aligned crops A through D and results for logistic regression, ridge regression, Extra Trees and the experimental top-two correction](algorithms.png)

1. **Logistic regression** ranked D above the human edit C. Compare the break in the red trace above the orange coating with the continuous trace in C.
2. **Ridge regression** scored source assignments subject to the first choice. Swapping C and D made the entire assignment incorrect. All four sources matched on 128/169 frames.
3. **Extra Trees** ranked the three model masks after removing C. A had the highest predicted and measured mean IoU. The selector picked the best on 108/169 frames and came within one percentage point on 161/169.
4. **Experimental correction** kept D on this frame. It compared the two leading masks only where they disagreed.

The first three counts measure different tasks. Only the table above directly compares the original and experimental selectors.

## How we tested the correction

For each outer fold we excluded every group represented in the test set. Inner grouped folds generated first and second choices for training. Where the pair contained the human edit, we fitted a regularized logistic correction to the original score gap using boundary counts, SEM contrast at three distances, straight boundary runs and class composition. We switched only when the adjusted gap fell below −ln(2). These fitted odds are uncalibrated.

## Replay for team reviewers

Install the [selector dependencies](../../requirements-selector.txt). Run from the repository root with extracted Dataset 3 files and the private frozen cache. The script prints aggregate counts and leaves the [production selector](../../sem_select.py) unchanged.

~~~sh
python experiments/top_two/replay.py dataset3 /path/to/frozen-156-private
~~~

The cache requires development-private.npz (features, identity, groups, ids, fold10 and fold20), local-stage.npy and assign20.csv. The repository omits these private inputs. See [ranking instructions](../../PROOFREAD-RANKING.md) for the standard workflow.

Aligned crops adapted from [Berger & Darrow, Dataset 3](https://zenodo.org/records/24786597) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
