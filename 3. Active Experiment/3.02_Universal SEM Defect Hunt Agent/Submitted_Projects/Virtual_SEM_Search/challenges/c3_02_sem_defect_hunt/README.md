# 3.2 Finding defects with a virtual SEM, without an operator

> **In one sentence:** can one program start from a badly set SEM and find a microscopic defect alone? In the official scored run it gave **9 right answers out of 9, 7892 of 9000 points**. That is not the best result: other operators score higher, up to 8965. Before it, on new practice samples graded by the same server, 59 of 61 answers were right.

| | |
|---|---|
| Status | all nine tasks solved in the scored run of one operator; a faster and more precise version is possible |
| Data | simulated: the organisers' virtual SEM, a new random sample at each run |
| Please check first | the pillar wall angle: the glow of the top edge is corrected with a line fitted to this simulator (see the limits). A microscopist of the team would measure it on a real SEM with the sample tilted or in cross-section, so this task is solved for the simulator only |
| Already checked | the beam energy: 1.5 kV is also typical for a real chip or sensor (confirmed by a microscopist of the team) |

## The problem
Searching a large sample for a rare defect takes an operator's time. Here the microscope starts with the sample tilted, rotated and off centre, the column misaligned and the image out of focus. The program receives a task, must find or measure the defect, and gives one answer.

There are nine tasks on four specimens: a chip, a MEMS sensor, a metalens (a flat lens made of tiny pillars) and a photonic chip. A scored run allows one answer, 600 seconds of real time and 150 actions. Each operator can do it once per task.

## What we did
1. **Align the column from three read-outs on the panel** (transmitted current, image swing when the focus wobbles, image shift when the stigmator is modulated). Five known trial settings give the centre of source, aperture and stigmator; setting it is the sixth action.
2. **Use a 1.5 kV beam.** At 5 kV insulators charge up and the image drifts; at a lower energy, near the point where the sample emits as many electrons as it receives, it charges little (Postek and Vladár 2015). On the photonic chip we measured, after 8 images, 270 nm of drift at 5 kV and 4 nm at 1.5 kV. A microscopist of the team confirms that this energy is typical for a real chip or sensor.
3. **Focus on a place with edges in two directions.** On parallel lines a focus error and an astigmatism error look the same. On the chip we use the alignment cross. Seven images per round (focus and both stigmators, up and down) show how detail fades in each direction; all rounds, from low to high magnification, are fitted together.
4. **Take one overview at 100×,** then recognise the target:

| Task | How the target is recognised |
|---|---|
| Loose particle: position, diameter | brightest round body with a darker ring; circle through its steepest edge |
| Crack in a gold pad | every pad is seen whole; thin, dark, connected line inside the gold |
| Broken track | subtract the typical track; in a break the whole width of one track is as dark as the trench |
| Short between tracks | the same, bright; the disc that best fills the dark space |
| Patch on the lens: etched, not etched | darkest or brightest square after removing the ring pattern |
| Particle between comb fingers | bright spot on the dark floor, after subtracting each image row |
| Angle of the pillar wall | from above: distance between top edge and foot, divided by the height (0.6 µm) |

There is no training. We did not use a language model to drive the microscope: what matters here is recognising the target. The price is that each defect needs its own hand-written rule.

## Results
### Scored run
One operator, one attempt per task. Points = 1000 · q · exp(-t / 900 s): q is 1 for an exact answer and 0.5 at the limit of the allowed error, t is the time counted by the server.

| Task | Allowed error | Answer | Counted time | q | Points |
|---|---|---|---|---|---|
| Etched patch, position | 3 µm | right | 26 s | 0.99 | 964 |
| Crack in a pad | 1.5 µm | right | 46 s | 1.00 | 948 |
| Particle, position | 2 µm | right | 44 s | 0.98 | 936 |
| Particle between fingers | 0.45 µm | right | 58 s | 0.99 | 928 |
| Broken track | 0.6 µm | right | 60 s | 0.99 | 926 |
| Short between tracks | 0.6 µm | right | 86 s | 0.95 | 867 |
| Pillar wall angle | 10 % | right | 65 s | 0.87 | 807 |
| Unetched patch, side | 3 % | right | 29 s | 0.79 | 762 |
| Particle, diameter | 4 % | right | 43 s | 0.79 | 755 |
| **Sum** | | **9 of 9** | | | **7892 of 9000** |

The points are lost in two ways. The three measured values are less precise than the positions: q corresponds to an error of 1.7 % on the particle diameter, 1.3 % on the patch and 2.7 % on the angle (we work it out from the points; the server does not say the true value). And every second costs about 0.1 %: the best operators answer each task within a few seconds. The table is saved in `scored_results.csv`.

### Practice runs
The server checks each answer. Only samples opened after the last correction of that task are counted. "Points" is what a right answer is worth with the server's rule, 1000 · q · exp(-t / 900 s), where q goes from 0.5 (at the limit of the allowed error) to 1 (exact).

| Task | Allowed error | Right answers | Time on the server's clock | Points if right |
|---|---|---|---|---|
| Etched patch, position | 3 µm | 4 of 4 | 36 s | 481-961 |
| Unetched patch, side | 3 % | 4 of 4 | 33 s | 482-963 |
| Particle, position | 2 µm | 5 of 5 | 48 s | 474-948 |
| Particle, diameter | 4 % | 5 of 5 | 48 s | 474-948 |
| Crack in a pad | 1.5 µm | 6 of 6 | 56 s | 470-939 |
| Particle between fingers | 0.45 µm | 5 of 5 | 84 s | 455-911 |
| Broken track | 0.6 µm | 5 of 5 | 77 s | 459-918 |
| Short between tracks | 0.6 µm | 5 of 5 | 103 s | 446-892 |
| Pillar wall angle | 10 % | 20 of 22 | 78 s | 459-917 |

Doing nothing gives 0 points. Answering the typical value of the other samples, without a microscope, is worth about 80 points for the pillar angle (allowed error 10 %) and 0 for the particle diameter, the patch side and the positions (`estimate.py`).

![Last image of one run per task](result.png)

*The last image of one practice run per task, with the centre of the image marked: for position tasks it is the answer.*

## Why we believe it
- **Graded by the server, not by us,** on samples never seen by the code.
- **Samples used to write or correct the code are not counted.** Earlier versions failed on the broken track (0 of 7), the pad crack and the pillar angle; we counted again from zero after each correction.
- **The answers are not only just inside the limit.** In 24 more runs of eight tasks we moved the answer on purpose by 60 % of the allowed error, in a random direction: all 24 were still accepted. (Moved by 150 %, it was refused.) These runs also used the final version of the shared focusing code, which changed slightly after some of the runs in the table.
- **But the practice samples are few.** 5 of 5 is still compatible with a true success rate of 55 %.

## Limits and open doubts
- **Pillar angle.** The glow of the top edge makes steep walls look wider than they are. We corrected it with a straight line fitted to 25 graded practice answers. On 22 later samples, none used for the fit, all 20 measured angles were accepted (0.055 to 0.25 rad); in the other two no wall was found, or the beam was lost. It is a calibration of this simulator, not a law: on a real SEM, a microscopist of the team says, the angle should be measured with the sample tilted or in cross-section, not from above. The height is taken as 0.6 µm, as given in the task.
- **Lost beam.** In two practice runs the images suddenly turned into noise; in the second we saw that only 2 % of the beam arrived, although we had not touched the column. We do not know why. The program now notices it and starts again inside the same run. Of seven runs started again on purpose, six were right; one gave a wrong place for the short between tracks.
- **Known layouts only.** The places of the pads, the window and the cross are those of these specimens. On another layout the program would fail.
- **Charging.** 1.5 kV works in this simulator and is typical for real chips and sensors (confirmed by a microscopist of the team). The exact neutral energy still depends on material, coating and contamination (Postek and Vladár 2015).
- **Marks and dose.** Repeated scans leave visible rectangles. We did not check whether they can hide a faint defect.

**Next step:** find why the three measured values are off by 1-3 % and where the time goes.

## How to run it
You need Python 3.10 or newer, a personal key from the organisers and their client (the file `semtwin-0.3.0-py3-none-any.whl` in the `client` folder of their starter kit).

```
pip install client/semtwin-0.3.0-py3-none-any.whl httpx numpy scipy pillow matplotlib
cd challenges/c3_02_sem_defect_hunt
python run.py hunt-particle-find --n 5 --tag mytest    # five new practice samples, 1-3 minutes each
python estimate.py                                     # success rates and expected points, from the saved results
python figure.py                                       # the picture, from the saved images
python test_guard.py                                   # offline test of the protection of the scored run
```

The key goes in `~/.config/mic_hackathon/semtwin_32.json`, with the content `{"key": "..."}`. Images and answers go to `outputs/3.2/`, which is not in the repository.

**Scored run:** only through `scored_run.py TASK`. Without other options it checks the rules and starts nothing. `--rehearse` does the same steps on a practice sample. The option that uses the only attempt asks for the task name again and saves every call. If the measurement fails it tries once more inside the same run, then stops without an answer. Do not use it without the team's agreement.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Virtual SEM, client and tasks: D. Aguiam, J. Santos (INL); the client is under the CeCILL-B licence.
- Choosing the beam energy at which an insulator does not charge: Postek, Vladár 2015, [PMC5486231](https://pmc.ncbi.nlm.nih.gov/articles/PMC5486231) (passage on charge balance read).
- Comparison of a chip image with a clean reference, the idea behind our track rules: Ofir et al. 2023, [arXiv 2303.11971](https://arxiv.org/abs/2303.11971) (abstract read only).
- Evidence that recognising the target matters more than a clever path: Polat et al. 2026, STEMGym, [arXiv 2606.29592](https://arxiv.org/abs/2606.29592) (main sections read).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
