# 1.13 Segmenting force maps and counting the materials

> **In one sentence:** one command divides a force map into soft matrix, large stiff areas, discs and fibres, and says "at least two materials"; in five PS-LDPE maps not used to set it, it finds 219 of 268 discs (82 %) and invents 2, **but in the SBS-PS maps it finds only 14 of 61, one plain threshold does better (50), and on the two large ones the report withholds the number of discs**. The discs were marked by eye by the authors of the method; no microscopist has checked them.

The [one-command report](../c1_13_15_wavemode_report/README.md) runs this on any file: start there.

| | |
|---|---|
| Status | partly solved: in PS-LDPE the large areas are right and most discs are found, but half are missed in the window of map 5, full of fibres; small spots in SBS-PS mostly missed; the answer "at least two" agrees with the two phases expected in SBS-PS (confirmed by Nanosurf); a possible second SBS phase is not resolved; for PS-LDPE the number is a lower limit |
| Data | real, no labels. 7 Nanosurf WaveMode recordings of **one place** of a "PS-LDPE" (polystyrene / polyethylene) blend: 3 maps of 20 um, 4 of 5 um inside them, 512 x 512 force curves each. 3 maps of an SBS-PS blend |
| Please check first | are the yellow threads in maps 5 and 6 fibres of crystalline polyethylene? And are our disc marks right (`discs_by_eye.json`)? They were made by the authors of the method on enlarged pictures; no microscopist has checked them |

![Slope, one threshold, and our regions for the worst test map of each kind](c113.png)

*Data: Nanosurf. Not the best maps: of each kind, the test map where we found the smallest share of discs. The counts are for windows of the map, not the whole map. Bottom: the failure. The soft part has a fine texture, and our step finds none of the five discs.*

## The problem
Each pixel stores one force curve. Asked: divide a map into regions and count the materials.

**In-contact slope**: how much the cantilever bends per nanometre of travel while the tip touches; 1 = rigid, lower = softer. **Adhesion**: the largest pulling force when the tip leaves. **ARI**: agreement of two segmentations, 1 = identical, 0 = chance.

## What we did
1. **Height calibration**, on the stiffest areas where the file holds none.
2. **One threshold on the slope for each map** (Otsu's method) gives stiff and soft. It must pass four tests before we say "two materials".
3. **Comparison with the matrix beside.** A small disc reads softer than a large one, because the tip also feels the soft matrix around it, so one threshold loses it. We subtract the local level of the matrix and keep round spots that stand 0.10 above it, or 0.04 if the height map shows a bump there too. Each disc is outlined at half of its own height.
4. **Fibres:** what is left above the matrix and is long or branched.

## Results: discs
Windows were drawn by a rule written before opening them. The discs were marked on the raw slope and height maps before our outlines were drawn on the test maps. Maps 1 and 2 were used to set the program.

| Map | By eye | Found | Missed | Invented | One threshold: found / invented | Discs in the whole map |
|---|---|---|---|---|---|---|
| 0 (20 um), test | 90 | **72** | 18 | 2 | 16 / 0 | 301 |
| 4 (20 um), test | 116 | **99** | 17 | 0 | 80 / 0 | 293 |
| 3 (5 um), test | 29 | **27** | 2 | 0 | 21 / 0 | 46 |
| 5 (5 um), test | 16 | 8 | 8 | 0 | **13** / 106 | 38 |
| 6 (5 um), test | 17 | 13 | 4 | 0 | **17** / 91 | 36 |
| 1 (20 um), tuning | 131 | 111 | 20 | 0 | 23 / 0 | 333 |
| 2 (5 um), tuning | 23 | 23 | 0 | 3 | 14 / 0 | 47 |
| SBS-PS 10 kHz, test | 54 | 14 | 40 | 0 | **43** / 9 | 37 |
| SBS-PS 18 kHz, test | 5 | 0 | 5 | 0 | **5** / 124 | 0 |
| SBS-PS example, test | 2 | 0 | 2 | 2 | **2** / 13 | 2 |

**Are the marks right?** They were made by the authors of the method, no microscopist has checked them. A second, separate reading of two windows, finished before seeing the first marks or our outlines there (`discs_second_reading.json`):

| Window | First reading | Second reading | In both | Program finds, of the first / second |
|---|---|---|---|---|
| map 0 (PS-LDPE, 20 um) | 65 | 65 | 65 | 50 / 50 |
| SBS-PS 10 kHz | 29 | 32 | 27 | 8 / 8 |

So the definition of a disc can be repeated on the same pictures. This does not prove that a microscopist would draw the same discs: both readings use the same rule.

**In SBS-PS the spots are real objects, and our step misses them.** At 10 kHz, 94 % of the 54 marked spots are clearly stiffer than the soft part around them in the forward scan and 85 % in the backward scan (random places: 7 %), and 69 % are raised in the height map (random: 8 %). They are only a few pixels wide in a grainy matrix. The report therefore compares the two rules: if the threshold marks more separate stiff spots than we outline discs, it gives no number of discs. This check was written after seeing these maps; it changes no outline and no count above. It stops the number at 10 kHz (37 outlined, 53 more spots), and at 18 kHz the report already gave none; on the small SBS-PS example it does not help: the report prints two discs, both invented.

With the marks moved aside, 35 of the 268 would match by chance. In the five PS-LDPE test maps 93-100 % of our discs are found again in the backward scan. Two in three of the missed discs are faint: their top stays below the full limit. Another 102 spots in these windows were too small or doubtful to count. On the same maps one threshold finds 147 of 268 and invents 197, nearly all bits of fibres; a Gaussian mixture with two classes, the usual clustering, finds 103 and invents 197.

![All ten maps: slope above, regions below](all_maps.png)

*All ten maps (data: Nanosurf). Click to enlarge. The last three are SBS-PS: most small spots of map 7 are missed, and what is yellow in map 8 is the fine texture of the soft part, not fibres; the report shows neither discs nor fibres there.*

## Results: materials
In PS-LDPE we read the stiff, less sticky discs as polystyrene, a glassy polymer (Young modulus 2.5-3.5 GPa), and the soft, sticky matrix as LDPE (0.23 GPa) [[1]](https://en.wikipedia.org/wiki/Young%27s_modulus). Our slope is not a modulus, so only the order is compared.

- **At least two:** a soft, sticky part and a stiff, less sticky one, in all 7 recordings and in the SBS-PS maps.
- **The discs need only one material**, if the large stiff areas, which were not identified (bare substrate is possible), are left aside. In map 0 their slope rises with size, from 0.47 below 150 nm to 0.89 above 700 nm, towards the 0.99 of the large areas, while adhesion hardly changes (10.0 to 9.1 nN).
- **Fibres are a third kind of region, perhaps not a third material.** In maps 5 and 6 they cover 34 and 37 %, stand 4 nm above the matrix, are 0.06 stiffer and equally sticky. Our guess: the matrix polymer in crystal form. Nobody counted them by eye.
- **The large stiff areas** of the 20 um maps look like bare substrate to a microscopist of the team. Our height calibration assumes they are rigid, so their slope of 0.99 is true by construction.
- **SBS-PS: two phases are expected, PS and SBS, and sometimes a second SBS phase** (confirmed by Nanosurf; Gunstheimer et al. show two soft phases, 46 and 91 MPa). Our "at least two" agrees with the two. The program has no path to "three", so we tested for a second soft phase apart, by a rule fixed beforehand: the same four tests again inside the soft part, away from the stiff areas, and two peaks in the histogram. **Not resolved** in any of the three maps: one peak in the two large maps, and the two halves agree between the scans by ARI 0.05, 0.20 and 0.08 (limit 0.5; the small example has only 75 pixels to judge). Details and picture: [report](../c1_13_15_wavemode_report/README.md). This does not prove there is no third phase.
- **Automatic counting fails:** BIC asks for the largest number tried (8) in all 9 maps tested, stability gives 3-7.

## Why we believe it
- The stiff / soft split repeats between the two scans (ARI 0.87-0.98) and between recordings of the same place (0.88-0.93 at 20 um, 0.58-0.77 at 5 um; shifted on purpose, 0.00).
- On the two SBS-PS maps of another probe the same threshold agrees between scans by 0.90 and 0.88; a mixture fitted in each scan does as well (0.92, 0.94). On the 5 um PS-LDPE maps the mixture splits something else (ARI with the threshold 0.32 to -0.02).
- "Soft = more adhesive" is larger than the reading error (6-8 % in simulation, [1.14](../c1_14_force_reconstruction/README.md)), except in map 6.

## Limits and open doubts
- **All 7 PS-LDPE maps show one place.** The test maps are other recordings, not other samples: the same discs, seen at other stiffness, noise and scale.
- **Uneven matrix.** The limit for a disc rises with the unevenness of the matrix: 0.16-0.19 with many fibres, 0.41 in the SBS-PS map at 18 kHz. The report prints it, and gives no discs when it exceeds the step from soft to stiff.
- **False discs:** a few in the star-shaped patch of map 1, outside the windows.
- **What breaks the threshold:** one fixed value for all recordings (ARI down to -0.02), another fit window in maps 5 and 6 (0.00-0.52). A false "two" comes out on 13 % of the crops without stiff pixels.
- **What is "95.4 deg" to "106.0 deg" in the file names?** The matrix is softer at 105-106 every time, and the dense fibres appear only at 95-96. Melting is a hypothesis: no field says temperature. If the numbers are °C, 105-106 is at the low end of the melting range of LDPE (105-115 °C [[2]](https://en.wikipedia.org/wiki/Polyethylene)) and above the glass transition of polystyrene (about 100 °C [[3]](https://en.wikipedia.org/wiki/Polystyrene)); a softer matrix there would fit LDPE starting to melt.

## How to run it
Put the 7 PS-LDPE `.nhf` files of the [challenge Drive folder](https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs) in `data/1.13-15/` (or set `FORCE_DATA` and `FORCE_OUT`) and install `../c1_13_15_wavemode_report/requirements.txt`. The SBS-PS maps are named in the report README; the example is inside the `nanosurf` package.

- `python count_discs.py SBS-PS_10kHz.nhf SBS-PS_SP0.06.nhf SBS-PS_example_data.nhf`, then `python figure.py`: the table and both pictures, about 5 minutes. The numbers are in `results/disc_count.txt`. The program is `objects.py` in the report folder.
- `python calibrate.py`, `extract.py`, `compare_calib.py`, `segment.py smooth`, `mixture_spread.py`: the clustering study, 5-20 minutes. Run `segment.py` before `count_discs.py` to have the mixture in the count. Agreement between scans and recordings: `robustness.py` and `cluster_check.py` in the report folder.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Gunstheimer et al., *Small* 2025, [doi 10.1002/smll.202507640](https://doi.org/10.1002/smll.202507640): method, calibration.
- [`nanosurf`](https://pypi.org/project/nanosurf/) 2.0.7 (MIT): file format, analysis script.
- Chang et al., *Sensors* 23, 4730 (2023), [doi 10.3390/s23104730](https://doi.org/10.3390/s23104730): clustering and the same order of adhesion in this pair.
- Polymer values: Wikipedia, [Young's modulus](https://en.wikipedia.org/wiki/Young%27s_modulus) (table, approximate values), [Polyethylene](https://en.wikipedia.org/wiki/Polyethylene), [Polystyrene](https://en.wikipedia.org/wiki/Polystyrene).
- Data and challenge: Héctor Corte-León and Hans Gunstheimer (Nanosurf). Figures made from these data are shown with permission of Nanosurf; the data files are not included here and come from the challenge page.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
