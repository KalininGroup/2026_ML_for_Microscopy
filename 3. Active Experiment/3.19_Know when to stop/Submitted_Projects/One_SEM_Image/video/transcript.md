# Know when to stop

Camilo Andrés Martínez Martínez · Microscopy Hackathon 3.19

[Watch the film](know-when-to-stop.mp4) · [Notebook](../notebooks/Start_here.ipynb)

## 00:00  The research question

When is one SEM image enough?

## 00:02  The first scan

We're measuring how much of this field of cast iron is eutectic carbide. One short scan suggests almost 59%. We could report it, or scan again.

## 00:12  Testing the decision

We tested each specimen with models trained on the other two. For each field, we could replay a short or long scan from either detector. We added up the scan time per pixel. Errors over five percentage points counted as misses.

## 00:27  Two readings of one scan

First, we read the same backscattered electron image at two resolutions. We rescan if the readings differ too much or the finer estimate falls out of range. Here, it's above the range we learned from the two training specimens.

## 00:41  Checking the result

So we requested a secondary electron image, then revealed the reference mask. The error fell slightly. Either estimate would have passed.

## 00:49  What did a second scan buy us?

In fact, one short scan on the fine grid passed on all twelve fields. Combining both detectors on a coarser grid doubled exposure and raised the mean error. Our two rescans beat the average for two chosen at random. Both helped, but neither was needed.

## 01:05  Repeating the requests at full resolution

What happens at full resolution? We retrained at both resolutions, keeping the same two requests. At 512, both errors fell. At 1,024, both increased.

## 01:17  Why better overlap can mean worse measurement

Look again at our first field, now at full resolution. The second mask fits better. But in the first mask, extra pixels offset missed ones. Removing most of the excess more than doubled the area error.

## 01:30  How uncertain is the estimate?

How sure can we be? We held out each training specimen in turn. The largest of eight errors set our margin. Our intervals covered eleven of twelve reference values. Rejecting wide intervals would discard four correct results.

## 01:44  When both readings agree and both are wrong

We tried a new warning on the same fields under eleven other microscope settings. In this example, chosen after scoring, both models read zero. They missed all the carbide. That zero triggered a change of detector, bringing the estimate within tolerance. Overall, we fixed fourteen misses and caused one. Of 120 reports, 15 were still wrong.

## 02:06  When to stop

So, when is one SEM image enough? In our main test, one short scan met the target on all twelve fields. But we can get the area right and still be wrong about where the carbide is. In the full report, see how a longer scan cut pixel errors by nearly ninety percent, yet turned a pass into a miss.

Thank you for listening.

[Supplementary Material 1 · Full report](../reports/supplementary-material-1-full-report.pdf) · Figure 4e–h on page 8

Images and reference masks from the [HCCI dataset by Bachmann et al.](https://doi.org/10.5281/zenodo.21931379) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We cropped the images and overlaid reference and predicted masks.

[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) · Synthetic narration
