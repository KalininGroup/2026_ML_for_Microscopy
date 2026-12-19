# 2.10 A digital twin of thermal drift in an atomic force microscope

> **In one sentence:** how does heat bend an AFM image? Our simulation gives the temperatures, four sensor readings, the drift in x, y, z and the distorted scan; we found no measured drift of a heated stage to test its sizes. 10 min after heating by 35 K, a 17 min scan shifts by up to 67 nm sideways and its height runs away by 699 nm, so in the image as recorded pads 20 nm high almost vanish (along each line they still stand 20 nm high). After one hour the last pads are still wrong by 9 nm in our example, by 15 nm in the median of 200 simulated instruments. Our simulated drift probably lasts several times too long: half of our instruments need about 40 min sideways and 1.6 h in height, while a microscopist of the team waits 10 to 30 minutes on a heated stage. In size it is of the same order as a published compensated stage: after the 35 K step our height moves by about 2.1 µm, about 60 nm/K (median), against less than 42 nm/K published, which may be defined differently.

| | |
|---|---|
| Status | all the requested outputs are there; their size is not tested on a heated stage |
| Checked by a microscopist of the team | on a heated stage 10 to 30 minutes of waiting is typically enough, so our waiting times are probably several times too long (our reading) |
| Data | heated stage: **our simulation**. Room changes: one published 60 h record of a real AFM, read from a figure |
| Please check first | dimensions and clamping point of a real heating stage (`params.csv`, rows "assumed") |

![Images as recorded and levelled](scans.png)
*One simulated scan for each of our four heating programmes, always the same nominal instrument. **Top: height as recorded**; the numbers are the heights read on the pads (true: 20, centre 40). Bottom: the same scans with each line levelled, as is often done: the pads are back, the shift and the lean stay. The last panel is calmer than typical: 9 nm of error on the last pads, the median instrument has 15.*

## The problem
When the stage is heated, or the room changes, each part of the microscope expands at its own pace. The tip creeps over the sample for hours. The kit gives no dimensions, constants or data.

## What we did
1. **Heat:** 22 bodies (heater, sample, stand-off, chuck, base, bridge, head, piezo tube, tip holder), each with one temperature, exchange heat by contact and with the air.
2. **Motion:** drift is the sum of the expansions around the loop from sample to tip, plus the bending of the coated cantilever.
3. **Scan:** every pixel has its time; it reads the surface where the tip really is, minus the height drift.
4. **Numbers** (`params.csv`): of 36, 11 are **published** material values, 3 are scaled from a patent drawing, 22 are **assumed** (walls, joints, gaps, clamping points). Figures show the nominal instrument; ranges come from 200-300 drawn at random. The temperature programme is a separate list.

## Results
![Temperatures, sensors, drift](twin.png)
*Another programme, 25-45-75-30 °C: temperatures, four simulated sensors, drift in x, y, z. Dashed: the extra below.*

**Heating rate and waiting** (first figure; drift at the end of the scan, nm):

| Heating to 60 °C, then wait | x | y | z | recorded height on the 20 nm pads, first to last row |
|---|---|---|---|---|
| 20 K/min, 0 min | -143 | -288 | -2994 | 2369, 2847, last row out of view |
| 2 K/min, 0 min | -46 | -95 | -1034 | 463, 822, 1026 |
| 20 K/min, 10 min | -32 | -67 | -699 | 234, 522, 688 |
| 20 K/min, 60 min | -2 | -6 | 12 | 19, 16, 11 |

**Is this instrument typical?** Size of the height error on the three pad rows (nm), same 20 K/min programme, 200 simulated instruments:

| Wait | Shown instrument | Median | One in twenty is worse than |
|---|---|---|---|
| 10 min | 196, 473, 642 | 169, 405, 552 | 260, 648, 914 |
| 60 min | 1, 4, 9 | **3, 9, 15** | 20, 53, 80 |

After an hour the shown one is calm because its height drift is just turning back.

- **Height:** along one line the pads still stand 20 nm above their surroundings; from line to line the zero moves. Levelling brings them back to 19.2-21.5 nm, but it would also erase a real slope along the slow axis, and it fails in the first lines right after a fast ramp (bright band).
- **Heating rate** matters little after one hour (1-2 nm in y in a 4 min scan, for 1 to 20 K/min). **Hold:** 10 min after cooling back, a 4 min scan drifts 168 nm in z after a 10 min hold and 220 after 60 min.
- **What moves:** first the hot sample holder; after 10 min the chuck (sideways) and the tip holder warmed by the sample (height); after hours the bridge (height).

**How long to wait.** For 1 nm/min (17 nm in a 17 min scan), about **2.5 h before a sideways and 6 h before a height measurement**. This covers 95 % of the simulated instruments; half are ready after 40 min and 1.6 h. A microscopist of the team finds 10 to 30 minutes typically enough on a heated stage, so in our reading real stages settle several times faster than our simulated ones (their criterion of "stable" is not known to us).

| Event (simulation, median [5-95 %]) | y below 1 nm/min after | z below 1 nm/min after |
|---|---|---|
| Stage 25 to 60 °C | 37 min [2-136] | 98 min [43-363] |
| Room +1 K in 10 min | 2.7 h [1.1-7.1] | 9 h [7-12] |
| Switch-on | 2.2 h [1.2-4.2] | 1.8 h [0.9-6.3] |

For comparison, another AFM took about 2 h after switch-on.

## Extra: can a thermometer correct the drift?
Drift = sum of delayed temperatures, fitted on one programme, tested on another. **On the real AFM**, y, 30 min scans, rms error in nm (low is good):

| | Nothing | Straight line | Temperature log | Log + last measured rate |
|---|---|---|---|---|
| Room dip on day 3 (one event) | 69 | 44 | **26** | **22** |
| Rest of day 3 | 25 | **6** | 14 | 7 |
| Days 1-2, log fitted on day 3 | 35 | 10.1 | 14.6 | **9.4** |

Only partly: even in the dip the log wins for 10 of 27 start times; on the rest of the day the straight line is better ([figure](measured.png)).

**In simulation** (30 instruments, 17 min scans, sideways) the log leaves 12 nm against 29 for the line, 10-70 min after a ramp; in quiet periods the line wins. In the [one scan shown](correction.png) it cuts the height drift at the end from 838 to 52 nm, still more than a pad: they read 31, 5 and -30 nm.

## Why we believe it
- **Solver:** exact solutions within 2e-6 K; piezo tube within 3.3 %; heat balance within 0.004 %.
- **Figure reading** checked by overlay. With reading errors added the log leaves 20-37 nm in the dip and the line 43-48.
- **One fitted time constant** (days 1-2: 1150 nm/K, 0.9 h) gives the y rate of day 3 within 1.3 nm/min on a signal of 3.5.

## Limits and open doubts
1. **Size of the height drift:** after the 35 K step ours moves by about 2.1 µm in height (median of the 200 simulated instruments, 1.4 to 3.2 µm for 90 % of them; range of the height from the end of the 3.5 min ramp to the end of the hold, so the movement during the ramp is not counted; `results/scenarios.json`, "total"), about 60 nm/K, from assumed dimensions; a published compensated stage has less than 42 nm/K (less than 60 sideways; we read only its abstract and do not know whether it is measured the same way). So the size is of the same order, ours about 1.5 times larger; the 10 to 30 minutes of waiting of a microscopist of the team suggest rather that our drift lasts too long (our reading). Check: one 10 K step with the position read every minute.
2. **The twin is weakly tested.** Its author had seen the real curve before setting the ranges and chose the sign of y. Unfitted, it is wrong by 1.6 nm/min (300 instruments: 1.1-2.7) on a signal of 3.5; only 52 % of the measured points fall in the 5-95 % band. A simple rule (5 cm of aluminium, guessed delay of 1 h) does better (1.2).
3. **x is not predicted** on the real record (fitted log: error 1.2 on a signal of 1.4 nm/min; twin: 2.0).
4. **Hours 31-34 are not in the test:** the room record before them is missing. There the log fails (-1.5 against -4.9 nm/min measured).
5. **After a new sample or tip** the fitted correction fails on ramps (sideways 1240 nm, worse than none, 918). Repeat a short ramp.
6. **Missing:** slipping joints, piezo creep, feedback errors. The simulated truth resembles the correction method, which flatters it.
7. **The highest peak** of the record touches the top of the axis and may be cut. The patent does not name the microscope.

## How to run it
About one minute on 4 cores (4 minutes on one); writes `results/` and the figures. Run again in full: same numbers to four digits. `python figure.py` alone redraws the images in 5 s.
```bash
pip install -r requirements.txt && bash run.sh
```
For your instrument, change `params.csv` and the logs in `measured/`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Challenge: Denis Alikin, University of Aveiro.
- Real record (fig. 7; only our numbers are here): [US patent 9,116,168](https://patents.google.com/patent/US9116168B2/en), Ruiter et al. Scale of the drawing: [210 mm chuck](https://www.nanophys.kth.se/nanolab/afm/icon/bruker-help/Content/System%20Overview/System%20Specifications.htm), our guess.
- Switch-on: [euspen 2010](https://www.euspen.eu/knowledge-base/ICE10159.pdf). Cantilever, 80 nm/K: [arXiv 1502.03305](https://arxiv.org/abs/1502.03305). Compensated stage: [Oulevey 1999](https://doi.org/10.1063/1.1149689) (abstract).
- Materials: [PI Ceramic](https://www.pi-usa.us/fileadmin/user_upload/pi_us/files/technotes_whitepapers/Piezo_Ceramics_Material_Data.pdf), Engineering ToolBox ([expansion](https://www.engineeringtoolbox.com/linear-expansion-coefficients-d_95.html), [emissivity](https://www.engineeringtoolbox.com/emissivity-coefficients-d_447.html)), Wikipedia ([6061](https://en.wikipedia.org/wiki/6061_aluminium_alloy), [Macor](https://en.wikipedia.org/wiki/Macor)). Densities and heat capacities: usual values, not looked up.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
