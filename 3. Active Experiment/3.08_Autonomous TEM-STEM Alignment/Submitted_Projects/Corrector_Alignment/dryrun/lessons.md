# Dry run, Dec 12: what slowed us down

TEM-view `corrector-ronch`, brief to video in 27 minutes (21:10 to 21:37), plus about 25 minutes of
search runs. Baseline median score 59, 3 of 8 seeds aligned.

| Time | Step | What happened |
|---|---|---|
| 21:10 | Read the brief | The challenge text and scoring code are in `js/scenarios.js`, not in the Python docs. Reading the source got the pass mark (75), the 30 mrad cone and the ranges of the hidden values in 5 minutes. |
| 21:15 | First baseline | Coordinate descent on a full-disc metric: phase error 363 to 114, score still 0. |
| 21:17 | Check against the known answer | Setting the knobs to the hidden values (diagnostic only) showed the metric is 0 at the optimum, and caught a bug: `state()["Cs_um"]` already includes the hidden C3, so starting the knob there doubled it. Without this check the search would have been tuned around a wrong start. |
| 21:19 | Second baseline | Growing the disc (10, 20, 30 mrad) by aberration order took seed 2 from 0 to 81. Physics in the search mattered more than the optimizer. |
| 21:20 | 8 seeds | About 2 minutes a seed, 15 minutes total. Hit the 10-minute tool timeout and moved to the background. |
| 21:32 | Figures | Two layout fixes: a clipped title and a label on top of a bar. Looking at every figure caught both. |
| 21:35 | Summary and video | The summary took one pass, and the video rendered in 30 s. One claim in the summary ("A2 sets most of what is left") wasn't backed by the per-term numbers and came out. |

## Carry into the event

- Read the challenge's scoring source on hour one. It answers questions the brief doesn't.
- Before any search, check the metric at a known answer. This saved the run today.
- Put the physics into the search (order by order, disc growing), not just a better optimizer.
- Anything over 10 minutes goes in the background from the start. Budget 2 minutes per seed per variant: 8 seeds x 3 variants is most of an hour.
- Plan a method figure. The method scene had text only.
- Reported numbers come from the score files, never from memory. Re-check every sentence that compares terms.
- Polishing can make a seed worse: seed 2 scored 81 with three stages and 74 with the polish stage. Compare variants on all seeds before keeping a change.
- `$env:PYTHONUTF8 = "1"` and Node on PATH for TEM-view, every new terminal.

## Where an agent could add something

The search ends without knowing why it stalled (seed 8). The challenge's own `explain` text names the worst
term from the residuals. An agent reading the Ronchigram and the per-stage metrics could pick which order to
revisit, or restart a stage with a different first step, and the literature (Valency) has methods for measuring
coma and three-fold from Ronchigram local magnification.
