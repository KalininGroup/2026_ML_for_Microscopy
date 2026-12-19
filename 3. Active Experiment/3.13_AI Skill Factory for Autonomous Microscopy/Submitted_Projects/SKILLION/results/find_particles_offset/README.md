# find_particles works; its result can only be scored correctly outside the skill

> **Previous challenge version (14 December).** The organisers' 17 December update made stage moves exact in
> find_particles and raster_count, which removed this hidden offset. On the current version, find_particles v4 passes
> 4/5 unseen seeds with no correction (main README).

![find_particles evidence](figure.png)

**Left**: for seed 1000, the 2-D histogram of *true position − found position* over every pair closer than 3 µm.
- If the skill were finding the wrong things, or placing them inaccurately, this histogram would be flat or blurred.
- It shows **one sharp peak of 73 pairs**: almost every particle the skill found sits at the same vector,
  (+787, +462) nm, from a true particle.
- The particles are found and measured correctly. They are all shifted by one common offset.

**Right**: F1 per seed on the chained bench, seeds 1000-1009.

| Metric | Passes (F1 ≥ 0.6) |
|---|---|
| Raw, as the official check computes it | **0/10** (F1 0.000-0.022) |
| Same positions, minus that seed's offset | **8/10** (0.55-0.75) |
| Same, restricted to the area the skill actually imaged | **10/10** (0.73-0.93) |

The third metric is needed because the skill's window moved with the offset, so part of the check window was never
imaged. Full numbers are in [`table.md`](table.md).

## Where the offset comes from

On the EDMORE twin, every x/y stage move reaches the specimen with a hidden scale error. That error accumulates from
move to move, and the stage readback never reports it. By the time `find_particles` runs, after its prerequisites
(C2 → eucentric height → autofocus) and the previous seeds, the real field of view is about 1 µm away from where
the readback says it is.

The offset grows along the chained bench, from (+787, +462) nm on seed 1000 to (+1102, +572) nm on seed 1003. That
is the signature of an accumulating stage error, not of a detection error: a detection error would not be the same
vector for every particle of a seed.

## Why the correction cannot be inside the skill

- A delivered skill sees only camera images and the stage **readback**. It may not read the twin's ground truth
  (`twin.*` calls are forbidden, and our static check rejects them).
- Images are relative. The specimen is a random powder with no landmark whose absolute position the skill could
  know.
- Measuring the offset therefore needs the **true particle map**, which is exactly the ground truth.
- So no skill, however good, can return positions in the check's frame. Its positions are right in the frame of the
  readback.
- The correction (the peak of the histogram above) has to be computed **on the evaluation side**, from the ground
  truth. That is what `reproduce.py` does. The skill itself is unchanged: `skills/find_particles.py` contains no
  correction and no ground truth.

We report both numbers (raw 0/10, offset-corrected 10/10 on the imaged area) and have asked the organisers how this
case should be scored.

## Reproduce

No twin and no LLM are needed: the ground-truth particle map is rebuilt from the sample definition.

```sh
cd factory_workflow   # with MLM3_Challenges + EDMORE cloned next to the repo
python ../results/find_particles_offset/reproduce.py candidates/find_particles_v3/bench_1000-1009.json
```

The script prints the table and writes `table.md` and `figure.png`. The bench file holds what the skill returned on
each seed (positions in readback coordinates) and the bench parameters (sizes, aspect, start position).
