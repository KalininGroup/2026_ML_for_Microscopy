# Field Notes 1.22 | When the right site still fails

A local reproducibility supplement for Microscopy Hackathon 3, challenge 1.22. This folder recreates two historical **synthetic brass** studies and contains an optional, separate method for users who already have the three authorized experimental exports. It includes no supplier images, instrument sessions, personal journals or model weights. The [official challenge](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.22_Find%20It%2C%20Measure%20It%3A%20AI-Guided%20Correlative%20Microscopy) describes the experimental context. The three-visit budget and thresholds are local research choices.

## Start with one field

Use 64-bit CPython 3.12.6, NumPy 2.1.1 and SciPy 1.14.1. The optional export reader also uses Pillow 13.0.0. Run commands in the extracted folder with a Python interpreter that has these packages installed. No server, new agent call or credentials are needed.

```text
python -I -B check.py
python -I -B review.py --survey
python -I -B review.py --masks
python -I -B review.py --batch route --field F013
python -I -B review.py --batch route --field F006
python -I -B review.py --all
```

The first command checks the file inventory, two positive examples and eleven invalid inputs. Check the inventory alone with `python -I -B check.py --inventory`. Preserve the original folder and place any output outside it. The strict comparison uses full numerical records. Different libraries, floating point implementations or platform builds can cause a mismatch. A mismatch stops the comparison. Do not replace a stored digest to force a pass.

**Try the decision before reading the result.** The second command prints the F012 survey. The [brief](prompts/brief.en.md) defines the seven observations after the site ID. The [three principles](prompts/scientist.en.md) guide judgment. The [citation format](prompts/record.en.md) requires a site-level observation. Think about which material property you want, which image signal might mislead you and what another visit would resolve.

The third command shows the three recorded proposals and the common area in the two returns. Each character represents one pixel. The result also shows all successful alternatives after the reference is revealed. Only the simulated surface and measurements are regenerated. Human or model reasoning is not being rerun.

## What counts as success

A 96 × 96 field has 36 possible windows, each 1.6 µm square. At least 80% of its survey pixels must be usable for a window to enter the selection table. We set a three-visit budget for this exercise.

1. The simulated material must have mean copper fraction at least 0.60 and plane-levelled reference RMS roughness of at least 65 nm.
2. Each pass must be within 150 nm of the commanded location. The two passes must have at least 205 shared pixels after alignment on the 16 × 16 window.
3. The maximum pairwise difference between the reference and two roughness measurements must be within the larger of 10 nm and 20% of reference roughness.

A visit has one primary failure label in a fixed order. A location failure takes precedence over lost coverage, fit failure, roughness disagreement and off-target material. The target and common area are also kept as separate quantities. In F012 all three guided choices satisfied the material criteria. Only 193, 162 and 118 pixels were common. After reveal, sites 15 and 17 passed with 214 and 215 pixels. The mask display includes site 4, chosen only by the multiscale control. It is outside the agent’s three visits. Sites 15 and 17 were revealed only at review. No hindsight replacement was made.

## The comparisons

The fixed study contains 32 fields in each of four regimes. The relation between chemistry and topography is varied and one regime forces a registration failure. The language agent saw observations in survey order, without a quality ranking. The comparison algorithm ranks the same eligible windows using chemistry, change in slope, inferred height spread and a detector-consistency penalty. These methods have the same three visits. Decision time and model cost were not benchmarked.

| Fixed study | Fields reached after one / two / three visits | Confirmations |
|---|---|---|
| Three principles | 25 / 32 / 32 | 60 / 384 |
| Task only | 24 / 29 / 31 | 54 / 384 |
| Multiscale | 23 / 29 / 32 | 60 / 384 |

The guided and multiscale methods ultimately reached the same 32 fields. Only 38 of 128 had an eligible site that could pass every check. Of the remaining 90 fields, 24 had no eligible material target and 66 had only blocked targets. The guided choices missed six reachable fields. For four of those, all three choices met both material criteria. For the other two, none did. These controlled trials do not measure real targeting accuracy or a competition score.

The separate **route** exercise used 32 different fields and [readbacks](prompts/walk.en.md) from already spent visits. The original plan, the proposal after the first readback and the final plan have identical prefixes up to the visits already spent. Intermediate plans are prospective alternatives. Only the last proposal records the final route. The number of fields reached went from 11 to 12. Total confirmations remained 24 of 96. F013 gained one and F006 lost one. Field IDs restart between studies.

## Inspect the calculation

* The inputs contain per-field pseudorandom generator initializers, fixed site choices and reference digests. The first six streams reconstruct the material, texture, instrument signal, geometry and both passes. The seventh supports a historical comparison. The original batch master stays outside this supplement.
* The code regenerates the survey, checks the table and eligibility, recomputes the multiscale choices, and evaluates the recorded choices on the corresponding hidden surface. The route check regenerates 64 paired observations and refuses a changed prefix. Full checks include eligibility, feasible sets, selected site sequences, primary failure labels, reference chemistry, offsets, shared coverage and roughness values.
* A digest is an integrity check against these records. The folder is deliberately inspectable. It cannot enforce blinding or prove that an earlier selector was isolated. The agent proposals were recorded in the earlier experiment, with separate sessions and one retained choice per field and arm. No reinforcement learning was performed.
* **Experimental exports** are a separate analysis. [Run the retained method with your own local data](exports/README.md). It compares copper coverage, polymer slope reconstruction against AFM and other controls, and the stability of a wire region across perturbations. It does not recreate the historical agent's measured-sample choices. Do not apply the synthetic copper or roughness targets to the polymer or wire.

## Timing, sources and contributions

Before the event, Lu considered a correlative microscopy study on polymers and membranes and reviewed the challenge and access options. The present comparison builds on earlier local work on synthetic fields, ranking and scoring. This edition reuses those routines and compares recorded decisions made with different instructions. Its synthetic trials are development examples.

Quantum Design USA supplied the challenge and the separately authorized experimental exports. The experimental reader expects these files from the user. The PDF and film show synthetic observations and illustrative diagrams. They do not reproduce supplier images or measured-sample results. All quoted simulation results can be checked without acquiring the experimental data.

Lu selected the research questions, proposed the decision and retrieval approach, directed the comparisons and requested counterexamples. OpenAI Codex wrote the implementation, executed tests, assisted with interpretation, and prepared documentation, figures and the film. Language agents supplied recorded site choices. Earlier GPT-4.1 mini assistance contributed ideas for synthetic counterexamples. The English film uses a Microsoft Zira Desktop voice. No external model is called during replay.

Python, NumPy and SciPy provide the runtime. The optional export reader uses Pillow. Their respective licenses apply. This archive includes no external packages, pretrained weights or supplier data. This documentation confers no rights over separately supplied experimental data.
