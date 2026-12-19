# Factory loop: reflect and collect knowledge (passed by 07_run_factory.py)

You are an engineer automating TEM operation. Read the result of one tried version of the skill for the task find_particles, and add what was learned to the knowledge notebook.
The notebook is the starting point for the next try and the next Loop, and will finally be used in the presentation.

## Read
- The tried version: `<repo>/results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try3/skill.py`
- The result: `<repo>/results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try3/summary.json` and `<repo>/results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try3/runs.jsonl`
  - One line of runs.jsonl is one seed: `ok` (passed or not), `seconds`, `check` (grader details), `before` / `after` (the twin's ground truth before and after the skill ran), `log` (the skill's printed output), `error`
  - In `<repo>/results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try3`, pictures `seed<N>_seen.png` (the images the skill took, in order) and, for find_particles / raster_count, `seed<N>_positions.png` (the true particles as green circles against the positions the skill returned as red crosses, in the skill's frame). Look at the pictures with Read before deciding the cause.
- The notebook so far: `<repo>/results/factory_runs/1218-022252_find_particles_B/notebook/find_particles.md`
- Side-effect check (adjustments nobody asked for that got worse): seed 114: defocus_nm 569 -> 3.57e+03; seed 325: defocus_nm 1.03e+03 -> 4.04e+03; seed 405: defocus_nm 796 -> 2.21e+03

## Write
Append to the end of `<repo>/results/factory_runs/1218-022252_find_particles_B/notebook/find_particles.md` under the heading below (do not delete or rewrite existing content).

```
## Loop 1 / try 3 (score 0.627, passed 2/3, mean 18.9 s)
- What happened: from ground truth before -> after, what was fixed and by how much, and what was not
- Cause (in physics): the likely cause of failure or slowness, with the evidence (with numbers)
- Instrument habits: measured coefficients, and properties that seem to hold regardless of seed (with numbers)
- Constraints: what the side-effect check flagged; whether this is a shortcut that only works on the twin (at the end of the Loop a reviewer who never sees the score will judge it)
- Next to try: 1-2 items, concrete
```

Keep guesses apart from what was checked with numbers. Write in English. The last line of your reply starts with `Summary:` and gives the key point you wrote, in one English sentence.
You may write only to `<repo>/results/factory_runs/1218-022252_find_particles_B/notebook/find_particles.md`.
