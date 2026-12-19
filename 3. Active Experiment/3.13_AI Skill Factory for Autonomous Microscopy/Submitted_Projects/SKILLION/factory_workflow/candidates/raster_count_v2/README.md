# raster_count v2 — validated (17 Dec 00:42)

`kit_autofocus` (validated C2 -> eucentric -> autofocus), ONE 4096 px frame at 8300x (1.75 nm/px covers the 2 um
region), focus - 3 um, dark-core detector tuned offline against the true count on saved frames (432 settings):
smoothing 2.5 nm, core 3 sigma, seed 4 sigma (decisive: 3 sigma gives +130 %), no closing, minimum area 10 nm^2
(the Au particles are tiny: median 7.6 nm). No stage x/y tiling, so the twin's hidden per-move stage error does not
matter. No LLM, no network, no `twin.*`.

| Seeds | Success | Mean time | Score |
|---|---|---|---|
| 1000–1009 (chain start) | **9/10** | 112.8 s | 0.654 |

Count errors 2.6–8.1 % on the 9 passes; seed 1005 over-counts by 19 % (249 vs 209). About 95 s of the time is the
autofocus prerequisite. The previous factory version scored 5/10 on the chained bench (seeds 2000–2009).
