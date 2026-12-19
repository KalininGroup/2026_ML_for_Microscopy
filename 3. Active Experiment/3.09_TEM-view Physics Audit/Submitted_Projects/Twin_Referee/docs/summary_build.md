# Twin Referee

## An AI agent drives a digital twin of an electron microscope. Plain code decides whether the laws of physics hold.

**Challenge 3.9, TEM-view Physics Audit. Machine Learning for Microscopy Hackathon 3.**\
Code and logs: <https://github.com/tammy357/microscopy-challenge-3.9>

### Why

Challenge 2 of this hackathon scores autofocus routines on TEM-view, and twins like it are where agents for real microscopes get trained
and tested. A twin with the wrong physics teaches the wrong physics, and nobody finds out until a real instrument. So we wrote the physics
down before testing, and let code rather than judgement apply it.

### What we found

TEM-view breaks 7 of our 14 laws, through six causes. The one that matters most for agents is noise: scripts receive noise-free images
at every dose, so the organisers' own autofocus example succeeds ten times out of ten at 0.5 e/Å². With TEM-view's own noise model
switched on, it fails up to 2 e/Å² and needs about 10. Six small patches fix all seven broken laws, and TEM-view's own test suite still
passes (25 passed, 1 skipped, both ways). Over 20 repeat audits, six of the seven break every time and damage-versus-voltage in 12; the
repaired twin is never accused (279 of 280 verdicts hold, one is undecided).

### How it works

Fourteen laws of electron microscopy, each with an allowed range fixed before testing and backed by published work or a full calculation
(abTEM multislice, McKinley-Feshbach cross-sections). An agent reads a law, proposes an experiment with a reason, runs it on the twin
through MCP, and files one report. Plain code does everything that decides anything: it measures the result, compares it with the range,
and gives the verdict. The agent cannot test a law where the law does not apply, and cannot accuse a law until two different experiments
have broken it. Every proposal is logged before it is measured, in a hash-chained log, and a report the log does not support is rejected.

| Finding | TEM-view | Physics |
| --- | --- | --- |
| 1. Heated atoms gain weight | Heating 2 nm of SrTiO3 brightens its inner diffraction spots by 19 % | They should dim by about 12 % |
| 2. No shot noise for scripts | Images identical at 0.5 and 20,000 electrons per square angstrom | Noise falls as one over the square root of the dose |
| 3. Damage stops outside imaging | Graphene loses no atoms in diffraction, CBED, EDS, EELS, Ronchigram or holography | The same beam does the same damage |
| 4. The probe stays sharp | Dark-field images unchanged when the lens and gun get much worse | The lattice should lose 79 % of its contrast at 80 kV |
| 5. Thickness vanishes | 5 nm and 80 nm of crystal give the same dark-field signal | 80 nm should be about 11 times brighter |
| 6. Damage rises too fast | 2.4 to 2.9 times faster at 300 kV than at 200 kV | 1.13 times, from the knock-on cross-sections |
| 7. Images remember (outside the laws) | In one session, magCal 0.96885 right after 0.96876 returns the 0.96876 image | The same settings give the same image |

![Every standard experiment on both twins, each scaled so that its law's allowed range runs from 0 to 1.](verdicts.png){width=84%}

Finding 1 also puts X-ray composition out by 33 to 40 % in a 3 nm field. Findings 1 and 2 contradict TEM-view's own README; 3 and 4 are
partly documented, and the findings say so. The other seven laws hold, several well: focus rings and the information limit within 2.5 %,
lattice spacings within 0.1 %, thickness from energy loss within 4 %.

### What it costs an agent

We ran the organisers' autofocus example, unchanged, on ten misaligned microscopes per dose, scored by their own `evaluate.py`. On the twin
as supplied it returns the same ten scores at 0.5 as at 20,000 e/Å², and the scorer logs a dose of 0 every time. We then asked Claude
Sonnet 5.5 for the lowest dose at which this autofocus works nine times in ten, in a test pre-registered before the first run. On the twin
as supplied it chose 0.5 in 5 of 5 runs, a dose that fails ten times in ten once TEM-view's own noise is on. Given the referee's trust
report, it tested on the repaired twin instead and chose 20 in 5 of 5 runs, which works. The 15 runs cost $0.12. Opus 5.5 and Haiku
5.5 (exploratory) chose the same doses. Any tuning loop, script or model, does this on a twin without noise.

### How good is the referee?

We planted 25 deliberate mistakes, one at a time, in the repaired twin, from a list written before any was run. The referee named the
right law in 18; in 3 it reported "broken once" and accused nothing; it missed the 4 the list had marked as too small or outside every law.
It never accused a law wrongly.

Then the computer sabotaged the microscope in secret: eight sealed rounds, each with a random fault or none, each answer recorded as a
fingerprint before the first round, and a budget of 16 experiments instead of the 37 of a full audit. The agent found all five faults a
law can see, with the right cause, cleared both clean twins, and missed the one fault outside the laws. This is a demonstration, not a blind test: the agent was Claude in the same chat that wrote the code, the answers sat on the same machine,
and it had written the fault list. The fixed 37-experiment audit reaches the same verdicts on the same eight twins, so what the agent adds
is a lower cost (88 experiments against 296) and a named cause, not detection.

Could a language model referee instead? Given the same logs, Claude Haiku 5.5 named exactly the laws the code calls broken in all 36
answers, but wrote "holds" in 17 of 18 answers where one experiment had broken a law, dropping the only warning of three real faults.
Sonnet 5.5 and Opus 5.5 (exploratory) also missed nothing but handled single breaks inconsistently: Sonnet dropped 5 of 6 warnings,
Opus dropped 4 and convicted on 2. Only code applies the rule the same way every time.

### What we got wrong

Our first heating law was too broad: multislice showed spots can brighten on heating in thick crystals, so it now stops at 3 nm. The
referee accused the focus rings because our code ignored the twin's reply that it had limited the defocus knob. No allowed range has moved, but after the first audit we raised the doses of the damage experiments, which is what
confirmed the damage-versus-voltage break; `scripts/check_limits.py` lists every such change from the git history.

### Limits

The referee only sees what its laws look at. The repaired twin is not a correct microscope: diffraction is still single scattering, and
4D-STEM, CBED and Ronchigrams still have no noise. The patches are suggestions for TEM-view's author and have not been reviewed by him. Git and log times come from our own machine, so
the order of laws and runs can be checked in the history but not proved to an outsider.

### Reproduce

`sh scripts/get_twin.sh && python -m twin_referee audit --twin original` runs the audit in about a minute; a Colab notebook runs
everything, and a team member repeated the first six checks there. The Referee Court,
<https://tammy357.github.io/microscopy-challenge-3.9/court/>, replays the sessions and re-verifies every fingerprint in your browser. Claude (Opus 5.5) wrote the code and was the agent; code, not Claude, gives the verdicts. Valency MCP
found every law's paper, and the referee re-checks all 16 live through MCP Bond.

