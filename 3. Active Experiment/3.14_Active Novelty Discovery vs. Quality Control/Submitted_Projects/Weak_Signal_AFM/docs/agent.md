# An AI agent at the simulated microscope

**1. An AI agent that reads every curve caught 41 of 42 artifacts of five kinds our rules were not written for. Our fixed rules caught 18 of 35 on
the same scans.
2. It threw away none of 808 real readings. Our rules threw away 73 of 780, all of them in the batch they drop when they notice a weak tip.
3. The map is not clearly better, and both noticed every weak tip.**

Our four checks follow fixed rules, and their weak spot is an artifact nobody planned for ([38% caught](regions-and-new-kinds.md)). So we asked: does
it help when an AI decides during the scan? The agent chooses where to measure, what to measure again, what to throw away and when to stop.

## An example (scan 29)

1. Reading 4 has a normal value, and our shape check says "ok". But there are waves in the curve: the simulation had added a mains hum. The agent
   measures the point again and throws the first reading away.
2. Readings 18, 19 and 20 are low, at three places far from each other. Is it the sample or the tip? The agent goes back to two of its first points.
   Both now give about a tenth of their first current.
3. It stops after 22 measurements and says: weak from reading 18 on. That is right.

## How we tested it

- **The microscope:** the same recorded sample as in the README, behind [one command](../scripts/agent_microscope.py) with five actions: start, measure,
  map, label and finish. After each measurement the agent sees the value, what the model expected, the result of our shape check and all 128 points of the
  curve. It is never told what was added.
- **The faults:** 10% of the readings get an artifact, one of nine kinds: the four our shape check was written for and the five of
  [regions-and-new-kinds.md](regions-and-new-kinds.md). In exactly one of every two scans the tip also loses 90% of its signal, from a random reading
  between 11 and 36 on.
- **The agent:** Claude Sonnet 5.5 in Claude Code, a new agent without memory for every scan, with [these instructions](agent-instructions.md). They
  say that single bad readings and a weak tip can both happen, but not when.
- **Our fixed rules:** the four checks with the adaptive visits and spread sampling, on the same scans: same faults, same first ten points, same 50
  measurements. The two go to different places after that and meet different artifacts, so the totals differ.
- **Two rounds.** In scans 1-12 the agents missed 11 of 32 artifacts of the other kinds, 8 of them in three scans where the agent had cut the curve out
  of the output. We added one line to the instructions (read the whole output, do not shorten it), decided on 24 new scans and
  ran them once. No scan was dropped or repeated.
- **What we counted** was fixed before the first scan. Two checks came later, when we wrote this page: the line "only before the tip became weak" and the
  count of artifacts that our shape check calls ok.

## Result

The 24 new scans. "Caught" means left out of the map, for any reason:

| Scans 13-36 | AI agent | Our fixed rules |
|---|---|---|
| Artifacts caught, the four kinds our shape check was written for | 42 of 42 | 34 of 35 |
| **Artifacts caught, five other kinds** | **41 of 42** | **18 of 35** |
| The same, only before the tip became weak | 34 of 35 | 17 of 34 |
| Real readings thrown away, before the tip became weak | 0 of 808 | 73 of 780 |
| Readings of the weak tip left in the map | 0 of 133 | 0 of 27 |
| Weak tip noticed | 12 of 12 | 12 of 12 |
| False alarm with a healthy tip | 0 of 12 | 0 of 12 |
| Map error, healthy tip | 0.841 | 0.869 |
| Map error, weak tip | 1.011 | 1.037 |
| Regions with a novelty call, of 72 | 24 | 12 |
| Novelty calls elsewhere | 36 | 11 |
| Measurements used per scan | 43 | 39 |

Agent minus rules, with 95% ranges from drawing whole scans again: five other kinds +28 to +65 percentage points, real readings thrown away -17 to -4
points, map error -0.08 to +0.03 (healthy tip) and -0.10 to +0.04 (weak tip). So the first two differences are clear and the map error is not.

- **Why it catches more:** our shape check called 22 of the 42 artifacts of the other kinds "ok". The agent threw away 21 of these.
- **Why our rules lose real readings:** all 73 were lost after a weak-tip alarm, when the rules drop everything since the last good visit. The agent
  goes back to old points and looks for the first weak reading. It named the right one in 11 of 12 scans and was off by one in the other.
- **24 scans are typical for our rules:** in 200 more scans they caught 203 of 411 of the other kinds (49%) and lost 845 of 6,291 real readings (13%).
  That is more than the 38% of the other page because dropping a batch also removes the artifacts in it. In the 100 of these scans with a healthy tip
  they caught 106 of 273 (39%).
- **The agent also calls more points elsewhere new** (36 against 11). Nobody has labelled the sample, so we cannot say how many are right.

| Kind | AI agent | Our fixed rules |
|---|---|---|
| Spike | 10 of 10 | 9 of 10 |
| Flat top | 16 of 16 | 12 of 12 |
| Lost contact | 6 of 6 | 6 of 6 |
| Noise burst | 10 of 10 | 7 of 7 |
| Contact lost midway | 14 of 14 | 11 of 13 |
| Gain step | 9 of 9 | 1 of 8 |
| Telegraph | 3 of 3 | 1 of 3 |
| Hum | 10 of 10 | 4 of 8 |
| Leak | 5 of 6 | 1 of 3 |

### The first 12 scans

| Scans 1-12 | AI agent | Our fixed rules |
|---|---|---|
| Artifacts caught, the four kinds our shape check was written for | 15 of 15 | 11 of 11 |
| **Artifacts caught, five other kinds** | **21 of 32** | **11 of 27** |
| The same, only before the tip became weak | 16 of 27 | 10 of 26 |
| Real readings thrown away, before the tip became weak | 0 of 402 | 53 of 385 |
| Readings of the weak tip left in the map | 1 of 83 | 0 of 21 |
| Weak tip noticed | 6 of 6 | 6 of 6 |
| False alarm with a healthy tip | 0 of 6 | 0 of 6 |
| Map error, healthy tip | 0.812 | 0.833 |
| Map error, weak tip | 1.012 | 0.965 |
| Regions with a novelty call, of 36 | 12 | 6 |
| Novelty calls elsewhere | 23 | 11 |
| Measurements used per scan | 44 | 40 |

## Limits

- One recorded sample, a simulator and one AI model. We have not tried a real microscope or another model.
- The agent knew that both kinds of fault are possible. On a real microscope the faults may be others.
- We did not test single bad readings with a normal shape here. They are the hardest case for our rules too ([robustness.md](robustness.md)).
- All maps are still rough: an error of 1.0 is what a flat guess gives.
- The agents ran on a computer that also held the program, so one could have opened it and read the answer. We went through every command they ran:
  none opened a file. The files in `results/agent/` hold the microscope commands, not these logs.
- The same scan with a new agent can end differently. The saved scans can be counted again exactly, but not produced again exactly.

## Reproduce

From the repository root, with the package versions in [threshold.md](threshold.md). No AI is needed to count the saved scans (under a minute):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/agent_report.py --workers 8
python scripts/agent_report.py --report
```

[Numbers of every scan](../results/agent.csv) · [The 36 saved scans](../results/agent): every site, label and command of the agent. For a new scan, see
[the instructions](agent-instructions.md).
