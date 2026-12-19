# Submission audit

- Original ZIP integrity check: passed; 52 archived files (36 results and 16 figures).
- Original notebook: 74 cells; no saved error outputs. This establishes the saved execution record, not a fresh independent rerun.
- Segmentation scores: 52 nonmissing Dice and IoU observations per method; precision means use 50 defined observations per method (two predictions were empty). Recall uses 52. Report missing precision rather than implying it was averaged over all 52.
- Verified from CSV: test arc-projection F1 0.980402, mean absolute length error 2.299561 px; distance baseline F1 0.872698, mean error 15.273561 px.
- Original notebook includes duplicate mount, visualization and spatial-analysis cells. Cleaned notebook removes redundant cells while preserving the original analysis and retains the original executed copy separately. No end-to-end rerun of the cleaned notebook was performed.
- PowerPoint uses figures and numbers from the original archive. All seven slides rendered; slide overflow check passed.
- No new inference, biological experiments or literature-wide novelty check was conducted as part of packaging.
