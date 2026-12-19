---
name: write-experiment
description: How to write an EXPERIMENT (probe mode of the skill factory): a short Python file that measures how the TEM twin behaves, may read the ground truth, and is run by the factory before or while you write a skill. Load before writing an experiment.
---

# Writing an experiment (probe mode)

An experiment is NOT a skill. Its only job is to **measure facts** you need to write a skill that works: how noisy a
measurement is, which settings give a usable signal, which way and how much something moves. It may read the
twin's ground truth, so you can check whether a measurement tells the truth. It is never delivered.

## The file

```python
import numpy as np

def experiment(microscope, truth, params):
    """truth() -> dict of the twin's hidden state NOW, e.g. {"defocus_nm": ..., "eucentricZ_um": ...,
    "c2Aperture": ..., "beamShift": ...}. params = the task's parameters (as a skill would get them)."""
    m = microscope
    print("start truth", truth())
    ...
```

- The factory sets the twin up exactly as for a skill run of this task (same start state, one seed), runs
  `experiment`, and gives you **everything it printed** (shortened if very long), then resets the twin.
- Use the same AutoScript calls as a skill (load `autoscript-api`). The same rules on network/LLM libraries apply.
- Time limit: a few minutes. Keep each experiment under ~3 minutes of microscope time (fewer, smaller images).

## How to design a good experiment (these found the hard problems in earlier tasks)

1. **Measure the noise first.** Take the same measurement 3 times without changing anything. If the spread is as
   big as the effect you want to see, the measurement is useless in that setting.
2. **Check that the image shows what you think.** Print image mean and std/mean. A near-dark image (mean of a few
   counts) is mostly noise; a beam spot instead of the specimen gives a very different picture.
3. **Change one thing at a time** and print a compact table: setting -> measurement -> truth.
4. **Use the truth to check the signal.** E.g. set the TRUE value to a few known offsets (via truth()) and see
   whether your measurement finds its minimum / zero at the true value, and how steep it is near it.
5. **Try a few settings** that could matter (magnification, intensity, exposure, defocus, tilt), and report which
   one gives the clearest signal for the least time.
6. **Restore** what you changed at the end (the factory also resets the main settings).
7. **Print numbers, not prose.** Short lines, 3-4 significant digits. The printout is all you get back.

## After the results

Write what you learned as lines starting with `FACT: ` (one fact per line, with its numbers), then either a further
experiment (if you still miss a fact and have experiments left) or the skill. Facts must be general (how the twin
behaves), not answers for one seed: the skill never sees the truth and must work on unseen seeds.
