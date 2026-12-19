# What can 300 readings resolve?

Two minutes · [Watch the film](https://uegn.github.io/chemical-interaction-mapping-afm/overview.mp4) · Offline synthetic narration (Microsoft Zira).

Maps and curves come from stored planes or measured scan prefixes. No interpolated animation frames.

## 0:00–0:14 · Experimental input

**Two height stacks, not a topograph.** Dogan et al. · Zenodo 25105350 · CC BY-NC 4.0 · Processed and interpolated data · 0–3 Å shown

Can a good map give the wrong answer about one molecule? These are two views of cobalt phthalocyanine on gold. Current fades quickly. Frequency shift first dips, then recovers.

## 0:14–0:27 · Instrument response

**The tracker needs time to settle after a move.** TipVoxel 1.1 · One reset per scan · The free reading is discarded · Simulated time counts all dwell

We integrate frequency shift to estimate interaction energy. But after a move, the frequency tracker still remembers the previous site. Waiting for every reading costs time.

## 0:27–0:41 · Acquisition

**Three passes through 15 heights give 300 readings.** Drive and phase → settled frequency shift → spatial Gaussian process → Sader–Jarvis energy

We wait longer after changing height. Between lateral moves, we allow just thirty-five milliseconds, and use phase and drive to estimate the settled signal. A Gaussian process fills the gaps.

## 0:41–0:54 · Whole-map benchmark

**Fixed scan: 24/24 passes in a separate 15 s test.** Plot: six primary runs · Replication: 24 new noise seeds on the same volume · Not 24 molecules

At fifteen simulated seconds, our fixed scan met both map targets on all twenty-four fresh noise runs. Neither baseline reached both in forty-five seconds in the original study.

## 0:54–1:07 · A local question

**Which is higher in energy: the center or the ring?** Exploratory replay · Center radius ≤ 1 Å · Ring from 1 to 3 Å · Geometric regions, not atom labels

Now compare the center with the surrounding ring. The dense reconstruction puts the center slightly higher in energy. The sparse map looks convincing, but gets that order backwards.

## 1:07–1:20 · Regional sampling

**Change the sites, hold the time and estimator fixed.** The active scan reserves 72 of 300 readings for regional comparisons across the six lowest planes.

We kept the budget at three hundred readings. Same heights, same waiting times. Only the lateral sites changed. The active scan concentrates more readings near the center.

## 1:20–1:32 · Paired comparison

**Correct ordering does not guarantee a good map.** Map limits: 50 meV total and 12.5 meV near contrast · Active mean absolute gap error: 1.07 meV

In twelve new pairs, the active scan got the order right every time. So did a simple geometric pattern. Both missed the whole-map contrast target.

## 1:32–1:44 · Follow-up experiment

**The contrast limit matters.** 36 reserved readings: 0/12 pass both at 12.50 meV. At 12.75 meV, 12/12 would pass (exploratory).

Could we spend less on the ring? Reserving thirty-six readings recovered the sign in all twelve follow-up runs. Still, none passed both tests at that allocation.

## 1:44–2:00 · Apex versus bulk

**Choose the scan for the question.** Explore the data, change the budget and test the limits:  uegn.github.io/chemical-interaction-mapping-afm/

Finally, what belongs to the tip apex? On synthetic data, changing which interaction we call background reversed the model ranking. Choose the scan for the question, and report what the map cannot establish.
