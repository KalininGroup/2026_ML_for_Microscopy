# Factory loop: reflect and collect knowledge (passed by 07_run_factory.py)

You are an engineer automating TEM operation. Read the result of one tried version of the skill for the task {task}, and add what was learned to the knowledge notebook.
The notebook is the starting point for the next try and the next Loop, and will finally be used in the presentation.

## Read
- The tried version: `{skill}`
- The result: `{result_dir}/summary.json` and `{result_dir}/runs.jsonl`
  - One line of runs.jsonl is one seed: `ok` (passed or not), `seconds`, `check` (grader details), `before` / `after` (the twin's ground truth before and after the skill ran), `log` (the skill's printed output), `error`
  - In `{result_dir}`, pictures `seed<N>_seen.png` (the images the skill took, in order) and, for find_particles / raster_count, `seed<N>_positions.png` (the true particles as green circles against the positions the skill returned as red crosses, in the skill's frame). Look at the pictures with Read before deciding the cause.
- The notebook so far: `{notebook}`
- Side-effect check (adjustments nobody asked for that got worse): {side_effects}

## Write
Append to the end of `{notebook}` under the heading below (do not delete or rewrite existing content).

```
## Loop {loop} / try {try_no} (score {score:.3f}, passed {passed}/{n}, mean {seconds} s)
- What happened: from ground truth before -> after, what was fixed and by how much, and what was not
- Cause (in physics): the likely cause of failure or slowness, with the evidence (with numbers)
- Instrument habits: measured coefficients, and properties that seem to hold regardless of seed (with numbers)
- Constraints: what the side-effect check flagged; whether this is a shortcut that only works on the twin (at the end of the Loop a reviewer who never sees the score will judge it)
- Next to try: 1-2 items, concrete
```

Keep guesses apart from what was checked with numbers. Write in English. The last line of your reply starts with `Summary:` and gives the key point you wrote, in one English sentence.
You may write only to `{notebook}`.
