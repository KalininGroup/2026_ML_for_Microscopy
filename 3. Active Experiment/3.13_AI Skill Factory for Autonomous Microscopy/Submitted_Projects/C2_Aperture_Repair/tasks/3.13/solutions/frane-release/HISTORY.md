# Where each skill came from

Sources: the factory's logs (`factory/logs/`) and saved step files, file comparisons, git history and work notes of 16-17 December 2026. "Step" = one call to the model.

**The factory** is a fixed loop around Claude Opus 5.5 (no tools). It gets the task text, API notes and its own earlier results, and returns a measurement script or a whole skill. The loop runs that on the simulator (seeds 101-104) and keeps the best-scoring skill. In total 34 calls, 648,960 input and 354,200 output tokens, 61 minutes of model time.

| skill | what the AI loop produced | what an agent changed later, and why |
|---|---|---|
| tem_autofocus | Started from an earlier AI-written autofocus (3/4 passes). 1 step: image triples that cancel drift, response checked; 4/4. | Nothing. Identical to the factory's step 1. |
| center_c2_aperture | Started from a teammate's skill (0/4 here). 1 measurement, 1 new skill based on how the beam walks with intensity; 4/4. | Nothing. Identical to step 2. |
| eucentric_height | From nothing. 2 measurements, 1 skill; 4/4. | Only the label line and the name. |
| find_particles | From nothing. 14 steps: 10 measurements, 4 skills (0/4, 0/4, 0/4, 4/4). Unseen seeds 201-210: 9/10. | Label line. Then about 60 lines: broken outlines of large cubes are closed and counted once, and needle size comes from volume. Reason: all requests for 40-120 nm compact particles failed. Unseen seeds 401-420: 12/20 before, 20/20 after. |
| raster_count | From nothing. 14 steps: 8 measurements, 6 skills (0/4, 4/4, 3/4, 3/4, 4/4, 4/4). The loop kept step 8, the best score. Unseen seeds 201-210: 9/10. | Label line. Then **rewritten**: particles are outlined with the factory's own find_particles code instead of matched to one spot size, and the region is placed with the turned, mirrored image axes. Reason: only ~8 nm gold was counted correctly, and the counted square was off by 40-830 nm. Unseen seeds 401-428: gold 8 nm 19/20 before, 20/20 after; other specimens 0/16 before, 16/16 after. Last change: angle and mirroring are measured in every run, because a reviewer found them stored as constants. |

The agent in the last column was also Claude, working as a coding agent outside the factory loop. On its development seeds (301-324) it could see the true particle positions; the factory saw only counts and scores. Two size factors and one contrast limit were fitted that way.

<!-- RERUN: this paragraph and the last column of the table above may change -->
**How much came from the automatic factory?** Three of five skills entirely, apart from labels. The outlining method that both other skills use is also the factory's. The factory's five skills alone scored 0.905 (seeds 1-3) and 0.934 (201-210) on a laptop. On seeds 401-420, with both versions run on the same busy computer, the first round of later changes raised raster_count from 0.80 to 0.91 and find_particles from 0.50 to 0.83. That is about +0.09 on the five-skill total. This probably overstates the usual gain: those seeds drew the failing request type unusually often.

**What people decided**, as far as the files show
- The team notes record a team member taking on this challenge with the plan "Claude as skill factory, all five skills", and leading the comparison with the teammate's version.
- The work orders for the later agent set the seeds, the single frozen final test, "adopt only if better" and the rebuild of raster_count. They came through a coordinating AI session. **The files do not show which of these points a person decided.**
- Reusing the outlining, closing outlines and taking size from volume were proposed in an AI test agent's report, not by a person. Measuring the axes was proposed in an independent AI review.

**Can't tell:** who typed the label lines (the notes only say "by hand"), who wrote the factory script and task texts, and the full cost of the later agent work (partly counted, see `README.md`).
