# 3.3 Measuring sixteen sizes with a virtual SEM, without an operator

> **In one sentence:** can one program measure sixteen different sizes on four samples, starting from a badly set SEM? **In the scored runs, one attempt per task, 15 of 16 answers were right, for 14,070 of 16,000 points**; the one wrong answer is the cladding ratio, the task we had already marked as not reliable.

| | |
|---|---|
| Status | scored: 15 of 16 right, 14,070 points (`results/scored_runs.json`); cladding ratio wrong |
| Data | simulated: the organisers' virtual SEM |
| Please check first | the edge rule. We place the edge where brightness changes fastest. Is it good enough for an allowed error of 3 nm per edge (first doubt below)? |
| Checked by a microscopist of the team | the yellow lines in the figure are in reasonable places. This is a judgement by eye, not a check of the width in nm |

## The problem
The width of a line or a pillar decides whether a device works. In an SEM image an edge is a bright band, not a sharp step, so the result depends on where in the band the edge is placed.

The program gets one request, for example "the width of an M1 track", and a microscope that is tilted, misaligned and out of focus. A scored run allows one answer per task, 600 seconds and 180 actions. The allowed error is 1-4 %. The task texts do not say which point of the bright band is the edge.

## What we did
Alignment, 1.5 kV beam and focusing are those of [challenge 3.2](../c3_02_sem_defect_hunt/README.md). Then each quantity has its own rule (`metro.py`). Ours is one program with shared alignment, focus and edge finding, but not one single rule.

In short: a survey and a close-up for the MEMS sizes, an average profile across periodic structures (tracks, gratings), a circle through the rim for the metalens, tilted views for heights, and backscattered electrons at 15 kV to see metal or waveguides under a cover layer. The full table, quantity by quantity, is in [NOTES.md](NOTES.md).

## Results
**Scored runs (Dec 17), one attempt per task**, graded by the organisers' server. Points: 1000 times a quality that falls with the error, times a factor for the counted time; 0 for an answer outside the allowed error.

| Task | Answer | Points | Counted time |
|---|---|---|---|
| Metalens period | right | 957 | 11.4 s |
| ASIC M4 track width | right | 934 | 6.8 s |
| Metalens diameter | right | 978 | 8.1 s |
| MEMS finger width | right | 964 | 9.0 s |
| MEMS pitch | right | 962 | 7.5 s |
| ASIC M3 track width | right | 928 | 7.0 s |
| Grating pitch | right | 985 | 6.8 s |
| ASIC pad | right | 934 | 6.4 s |
| MEMS narrow gap | right | 956 | 7.6 s |
| ASIC M2 track width | right | 925 | 6.4 s |
| ASIC M1 track width | right | 932 | 7.3 s |
| Grating duty cycle | right | 950 | 7.6 s |
| Spiral pitch | right | 736 | 6.3 s |
| Metalens pillar diameter | right | 968 | 8.6 s |
| MEMS finger height | right | 959 | 13.1 s |
| Cladding ratio | **wrong** | 0 | 16.4 s |
| **Sum** | **15 of 16** | **14,070** | |

The wrong answer was 2.73. For the waveguide block, the height from the edges was 519 nm and from the slices (the fine ripple of the tilted wall, used as a ruler) 498.7 nm; for the oxide the slices could not be read and the edges gave 1359 nm. The server does not say which height was wrong.

Expected before the runs, written down on Dec 16: about 14,000, with the cladding ratio wrong in about one run in six. When the expectation was written, the best total on the public board was 6,968. The code of these runs is the frozen copy in [`scored_version/`](scored_version/) (checksums in `FROZEN.sha256`); it is later than `metro.py` in this folder.

**Before the scored runs**, on practice specimens:
Six new specimens; two random starts are compared on one of them (for the finger height on four). A small difference is good, but it only says that the method is **stable**. A wrong edge rule repeats perfectly. The smallest and largest values found are in [NOTES.md](NOTES.md).

| Task | Allowed error | Difference between two starts |
|---|---|---|
| MEMS finger width | 2 % | 0.35 % |
| MEMS narrow gap | 3 % | 0.60 % |
| MEMS pitch | 1 % | < 0.01 % |
| MEMS finger height | 3 % | 0.36-0.88 % |
| Pad side | 1.5 % | < 0.01 % |
| M1 width | 4 % | 0.09 % |
| M2 width | 4 % | 0.06 % |
| M3 width | 2.5 % | 0.52 % |
| M4 width | 2 % | 0.09 % |
| Lens diameter | 1 % | 0.01 % |
| Lens row spacing | 1.5 % | < 0.01 % |
| Pillar top diameter | 3 % | 0.06 % |
| Grating pitch | 1 % | < 0.01 % |
| Grating, tooth / pitch | 3 % | 0.03 % |
| Spiral pitch | 2 % | < 0.01 % |
| **Cladding ratio** | 4 % | 3.36 % |

One measurement takes 45 to 160 seconds of real time. The baseline, answering the typical value of the other specimens, falls inside the allowed error in only 3 of the 16 tasks, by chance for some specimens: sizes change too much between specimens.

![Where the edges are placed](result.png)

*Yellow: the edges found by the program, drawn again on saved images of one new specimen. In the pillar, the full circle is the edge we use and the dashed one the inner start of the bright rim.*

## Why we believe it, and how far
- **Repeatability,** as above.
- **A second signal gives almost the same width** (1-3 % smaller). On one specimen we measured the same tracks with secondary and with backscattered electrons, which form the edge in a different way: 162 and 158 nm (M1), 305 and 302 nm (M2), 707 and 695 nm (M4).
- **Focus and magnification matter less now:** ±2 µm focus or a factor 3 in magnification moves the M1, M2 and M4 widths by at most about 4, 2 and 1 %. For M1 that is the whole allowed error.
- **Mistakes found by the new specimens are corrected** (half a period taken for a period; wrong lower edge of a finger). The specimens that showed them were measured again, so for those tasks they are not fully new. One correction moved a finger height by 4 %, more than the allowed error.

## Limits and open doubts
- **The true values are never shown.** The practice sandbox is ungraded; the scored runs accepted 15 of 16 answers within the allowed error, so in this simulator the edge rule is close enough to the organisers' truth, but the server does not say by how much. A NIST study says that the bright band leaves "tens of nanometers of ambiguity" in the edge, and that usual rules may err by several nanometres. Our limit is 3 nm for each edge of M1, 4-6 nm for M2-M4, but 26 nm on a 2.6 µm MEMS finger. So the narrow tracks are at risk, the large sizes and the pitches much less.
- **Pillar top diameter: the rule matters by 6 %.** The bright rim is about 10 nm wide and we use a point near its outer side. In its own model NIST puts the true edge about 1 nm outside the brightest point (between 3 nm inside and 5 nm outside, for a tall vertical edge at 1 keV). This supports the outer side, but is not precise enough for 3 %, that is 2.7 nm for each edge of the smallest pillar. The six pillars of the fourth specimen go from 168 nm (the one in the figure) to 182 nm; we give the median, 177 nm. In the scored run this answer was accepted (968 points).
- **Cladding ratio.** The lower wall is only about 0.5 µm high, and the simulator draws tilted surfaces with a fine ripple that hides its edges. Single values scatter by 10 %; we use the jump of the ripple between the two surfaces to choose among possible heights. A wrong choice costs 10 % (allowed: 4 %).
- **Grating, tooth / pitch.** Here the two signals disagree: backscattered electrons give a tooth 7 % narrower. Their image has almost no contrast between tooth and groove, so we keep the secondary electrons. Is that right?
- **Finger height.** We take the first lower edge as the base, though some specimens have a second, deeper wall. Three of the last four specimens had fingers only 1.7-3 µm high, where the ripple hides the lower edge: the two combs of one sample gave 1.55 and 1.77 µm. One showed a 14 % error, now corrected. The task is reliable only for tall fingers.
- **Four fixed layouts:** the positions of the structures are those of these specimens.

## How to run it
Client, key and packages as in [challenge 3.2](../c3_02_sem_defect_hunt/README.md#how-to-run-it); the key file is `~/.config/mic_hackathon/semtwin_33.json`.

```
cd challenges/c3_03_sem_metrology
python run.py um-asic-m1-width --seeds 501 --starts 1 2     # sandbox: prints values, no grade, 1-2 minutes each
python check.py --seeds 501 502 --tag mytest                # all the tasks on new specimens, 25 minutes for each visit
python check.py --table mytest                              # summary
python figure.py                                            # the picture, from the saved images
```

Values and images go to `outputs/3.3/`, which is not in the repository. `check.py` was run again from a clean copy on the last two specimens; the picture and the older specimens were not repeated.

**Scored run:** only through `scored_run.py` of [challenge 3.2](../c3_02_sem_defect_hunt/README.md#how-to-run-it), which checks the rules first and starts nothing unless told to. Do not use it without the team's agreement.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Virtual SEM, client and tasks: D. Aguiam, J. Santos (INL); the client is under the CeCILL-B licence.
- Where the true edge lies in the bright band: Villarrubia, Vladár, Postek 2004, [NIST IR 7089](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7089.pdf).
- Edge rules compared on silicon lines: Tanaka, Villarrubia, Vladár 2005, [NIST](https://www.nist.gov/node/744076) (abstract only).
- Fitting simulated edge profiles: Villarrubia, Vladár, Postek 2005, [10.1002/sia.2087](https://doi.org/10.1002/sia.2087) (abstract only).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
