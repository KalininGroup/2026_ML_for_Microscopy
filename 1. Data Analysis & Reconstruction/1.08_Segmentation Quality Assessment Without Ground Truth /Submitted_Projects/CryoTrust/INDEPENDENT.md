# Independent review for CryoTrust

Use this workflow to collect a first impression before viewing any model recommendations. Human agreement measures consistency. It cannot establish which mask is correct.

## Set up a review

1. Use the same full archive or the same four-image demo, Python version, dependencies and scoring configuration for both reviewers. Use a prepared run for the input fingerprint. Verify files first. A sample and a full run cannot be compared.
2. Start `python3 demo.py` locally on each computer. Share the path **/independent** with the instructions. Each person opens [the local review page](http://127.0.0.1:8765/independent) on their own machine. Adjust the port if needed. No external service is involved.
3. Agree on a fixed list of images before seeing scores or reference labels. Use different pseudonyms, separate browser profiles and one active tab per session. Avoid using the ranked viewer or discussion between reviewers until both have finished. Reviewers who already saw the rankings should disclose this in the review notes.
4. The ordinary viewer displays rankings immediately. The independent page skips its catalog and orders IDs alphabetically. This is a presentation workflow. It does not enforce access controls, prove identity or prevent deliberate inspection of other local endpoints.

## Record a case

| Step | What to do | Saved evidence |
| --- | --- | --- |
| Observe | Inspect the SEM. Zoom and click or enter a row and column. Record a visible cue and any competing explanation. If nothing stands out, say so. | Up to 12 points, observation, confidence and timestamp |
| Compare | Save the observation to unlock the four overlays. Use the same crop and opacity for all four. Choose a mask or defer, optionally noting why. | First decision, rationale and timestamp |
| Finish | Export reviews. After all cases are complete, optionally reveal the leading slots and score gap by method. A tie preserves every leader. The 16-bit reliability note appears only on reveal. | The two original stages stay locked. Rankings are excluded from the review file. |

### Interpret visible evidence

Before revealing the masks, record framing, apparent damage and GIS visibility separately. A partial view can also show possible damage. Leave each field **Unassessed** if the image is inconclusive. The observation and confidence remain required. The first save locks all three choices alongside the original observation.

| Raw observation | How to compare masks |
| --- | --- |
| Fully visible, no apparent damage | Check visible boundaries and continuity. Symmetry and centering provide supporting evidence only. |
| Partial view | Restrict comparisons to visible edges. Cropping can interrupt the outline. |
| Possible damage | Check the mark's location relative to the lamella and the exposed edge. Consider other explanations for a break in continuity. |
| Coating unclear | Avoid penalizing missing coverage where the SEM does not show the band clearly. |

After the first save, choose any marked point to revisit the same location under all four masks. **Mask profiles** compares class counts per column and jumps to disputed pixels. A white ring marks the temporary inspection point. Use **SEM** to clear it. The original points remain unchanged. These prompts guide the reviewer and never change scores.

After saving the observation, **Cracks & holes** shows connected regions where masks disagree on class 3. Use the arrows or dropdown to compare separate regions. The pink crop highlights one disagreement. The white ring marks the selected pixel. Inspect its upper and lower extremes and the ends of its widest horizontal run against the SEM. These are locations in a disagreement, and a region may cover only part of a visible feature. Browsing does not add points to the review or reveal ranks.

**Vacuum** also unlocks after the first save. Use **Next split** to align the four previews, then select a mask to check the marked point on the SEM. Purple indicates shared vacuum and amber indicates disputed vacuum in that mask. The mean and standard deviation describe the full mask even when zoomed. Use the [vacuum comparison guide](VIEWER.md#compare-vacuum-consistency) to interpret them. This inspection leaves saved points unchanged and keeps ranks and measurement exports hidden.

**Review protocol 2** includes a `context` object with `framing`, `damage` and `coating`. The header and exported files identify the protocol. All three observations may be unassessed. Compare only exports from the same kit. The viewer rejects missing or different protocol versions before calculating agreement. If a reviewer has already started with an older kit, finish and compare both reviews in that original kit. Keep the original exports unchanged.

Coordinates are zero-based. The UI shows (row, column). JSON points store [column, row] in source pixels. The 16-bit display scales the 1st to 99th percentile for viewing. Scoring retains the original values. Confidence is self-reported for the observation.

Locked stages resume under the same reviewer ID, protocol, experiment, input fingerprint and browser origin, including the port. IDs are case-insensitive. Changing the case before saving can discard in-progress inputs. Only completed records are exported. Export before clearing browser storage. Browser storage and JSON are editable, so keep original exports unchanged and private.

## Compare and adjudicate

1. After both reviews, choose **Compare reviews**. Load two independent JSON exports from the same run. Invalid or repeated IDs, mismatched experiments and incompatible files are rejected. Comparison files cannot substitute for a reviewer export.
2. Compare the intersection of case IDs. Agreement is the count of equal mask choices divided by cases where both selected A–D. If either person deferred, the case counts as deferred. With zero eligible cases the ratio is unavailable. Unpaired cases appear only in the count and original records.
3. Inspect conflicts and deferrals first. Blue and amber rings correspond to the two reviewers in order. A third reviewer can choose any mask or defer again, giving an ID and a reason. Resolutions are separate from original agreement. The recorded resolution count includes explicit deferrals.
4. Download **Export comparison**. It includes both complete input records, counts and the adjudicator’s decisions. Reopening the same pair in the same browser restores saved resolutions. Do not place these files in a public submission or use them to tune scoring.

## Rehearse privately

Use two synthetic aliases in separate browser profiles on the four-image sample. Choose different masks for one image, defer a second, and agree on a third. Expect one agreement among two eligible cases, one conflict and one deferral. Keep rehearsal records separate from real expert reviews.
