# 1.22 Find it, measure it: one flat AFM window per material

> **In one sentence:** from the fast electron images and the element maps, the program finds each material, keeps away from every edge, peak, valley and scratch, and sends the slow AFM to one flat window per material plus a control. **4-6 windows instead of 21-411** predict the roughness of the skipped ones within a factor 1.5 on brass (6 of 6) and wire (10 of 12), but not on the small film islands (7 of 15).

| | |
|---|---|
| Status | solved for flat targets on three samples; earlier plan (where names are least sure) kept as an option |
| Data | real, from Quantum Design: brass, PS/LDPE film (two areas), Nb3Sn wire (two scales) |
| Please check first | the picture below: are these the places you would scan, and is one window per material enough? |
| Checked by a microscopist of the team | on the film, the three readings of the earlier plan are right: dark grey round spots are flat islands, bright round spots are holes, small black marks are raised bits ([figure](polymer.png)). The brass question (inclusion, or a hole left by polishing?) is still open |

## The problem
Electron images (SE, and BSD with four quadrants) are fast; AFM (height) and EDS (elements) are slow. A microscopist of our team gave the rule we follow: **the slow, high-resolution scan goes to flat ground inside a material.** Edges, peaks and valleys are already seen by the SEM, a tip measures them badly, and EDS quantification assumes a flat surface. Two flat places with the same EDS teach the same thing, so the second is not needed.

## What we did
1. **Find** materials and objects: element maps, a pretrained network (SAM 2.1) for packed grains, classical filters for the rest.
2. **Avoid** what has relief: high BSD slope signal, holes, raised bits, scratches, bare substrate, with a margin of 0.1 µm (0.75 µm where a border is known only from an element map, whose pixel is 0.44 µm on the brass).
3. **Windows:** the largest squares (0.3-3 µm) that fit in what is left of each domain.
4. **Materials:** windows whose element shares differ by less than 0.05 are one material. Windows that are a mix of two materials (blur of the map at a border) are dropped; those like no material are listed for a check. **On the film the EDS sees mostly the silicon below**, so the kind of domain from the electron images is used.
5. **Measure** the flattest window of each material, then the one farthest from it. Stop when the two agree within a factor 1.5, else go on, up to five.

## Results
![Flat targets](flat.png)
*Red: avoided. White: flat windows skipped. Coloured, numbered: windows measured (first and control), with the roughness of each material; dashed: proposed where the data set holds no AFM. Data: Quantum Design USA.*

**Do the few measured windows tell the roughness of the skipped ones?** Roughness: rms height after removing a plane, in squares of the same size. Right: within a factor 1.5.

| | Brass | Film, fine | Film, broad | Wire, 60 µm |
|---|---|---|---|---|
| Flat windows found / AFM windows measured | 30 / 4 | 80 / 6 | 21 / 4 | 411 / 4 |
| Skipped windows with AFM data | 6 | 15 | 3 | 12 |
| **Our plan, right** | **6 of 6** | 7 of 15 | **3 of 3** | **10 of 12** |
| Same number of random flat windows, any material | 99 % | 57 % | 87 % | 82 % |
| Same number of random squares anywhere | 63 % | 43 % | 27 % | 12 % |
| AFM time, plan / every candidate window in the AFM field | 155 / 362 s | 201 / 665 s | 139 / 258 s | 139 / 578 s |

- **Flatness is what matters.** Flat windows predict each other much better than random places do.
- **Grouping by material is no gain for roughness here:** random flat windows of any material do as well. Its value is the saved time, and a separate value for each material where they differ (wire: filaments 12.5 nm, copper 25.3 nm).
- **Film islands fail:** at 0.44 µm the readings spread from 1.0 to 2.8 nm.

**Are the windows flat?** Median roughness of our windows against random windows of the same size in the same domain: brass 2.5 and 2.2 nm against 3.4 and 3.1; film islands 1.4 against 2.4; wire filaments 14 against 29. A simple rule, the window of lowest contrast inside the same domain, is as flat except on the islands (ours 0.83 times, 95 % range 0.71-0.95).

**Edges within 100 nm?** Film islands, fine area: the outline lies 40 nm from the AFM outline (median), but only 41 % of the islands stay within 100 nm along nearly all their outline. Brass alloys: no, their border comes from an element map with 0.44 µm pixels. Wire: not checked.

**Requests in words.** "Find flat Zn-rich areas and recommend where to measure roughness" gives the flat plan of that alloy; "Cu-rich regions with notable surface relief" keeps the relief search; "tantalum-rich particles" is refused, as Ta M and Si K are one peak.

**Silicon or tantalum in the wire?** Only the particles inside the niobium barrier are used (7 and 38 in the two supplementary maps with full spectra). The shape of their peak fits silicon, not tantalum: chi-square 19 against 113 for all tantalum (23 points) and 72 against 322 (47 points); a tantalum share above 8 % and 4 % is excluded (95 %), up to about a fifth if the energy scale were 3 eV off ([figure](wire.png)). A microscopist of our team agrees; Quantum Design leaves it open.

**Height from the BSD:** our own integration explains as much of the AFM height as the instrument's map, no more ([figure](height.png)).

**Earlier plan** (`--explore`): AFM where the name of an object is least sure. Scored on the film it did not beat a line-by-line scan (0.593 against 0.598, `results/test.json`); it named 88 % of the objects of the fine area rightly from the fast images, with names that a microscopist of the team finds right ([figure](polymer.png), [brass](brass.png)).

## Why we believe it
The rule of the test (factor 1.5, rivals) was written before the run. On metal the materials come from the element maps; on the film from the electron images. The AFM is read only through a stage that logs every window.

## Limits and open doubts
1. **Not a blind test:** we had seen the roughness of these windows once, in a first version of the same rule.
2. **Roughness only.** Another property (stiffness, phase) may differ inside one EDS group; the film shows it, as its two polymers have the same EDS.
3. **Few skipped windows with AFM data** (3-15 per field): the percentages are rough.
4. **Is 12.5 nm flat enough on the wire?** A NIST abstract (Newbury and Ritchie) asks for relief below 20 nm in quantitative EDS with low-energy X-rays; we read this in a search excerpt, not in the full text. The filaments reach 60 nm peak to valley.
5. **Six wire windows of different composition** (two filaments richer in Nb, four squares of 0.3-0.4 µm) are listed, not explained: noise of the map or something real.
6. **Perfect stage, assumed time of a move (30 s).** Wire at 700 µm: windows of 9 µm, no AFM; edges cannot be placed to 100 nm with 0.7 µm pixels.

## How to run it
From the repository root, Python 3.12. The link (887 MB) is on the page of challenge 1.22 of the hackathon board.
```
pip install -r challenges/c1_22_find_measure/requirements.txt
export FIND_MEASURE_URL="<link>"
python challenges/c1_22_find_measure/run.py            # 7 minutes, no GPU; --ask "..." for a request, --explore for the earlier plan
python challenges/c1_22_find_measure/physics/run.py    # height, Si or Ta: 5 minutes, +35 simulation
```
Output: `outputs/1.22/objects/`, with `<sample>_flat.png`; ours is in `results/` (`flat.json` for this page). Test of the flat plan: `python challenges/c1_22_find_measure/test_flat.py challenges/c1_22_find_measure out.json` (4 minutes; needs the prepared fields).

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- [SAM 2.1](https://github.com/facebookresearch/sam2), Apache 2.0, not trained by us.
- Flat specimens for EDS: Newbury and Ritchie, [Quantitative SEM/EDS, step 1: what constitutes a sufficiently flat specimen?](https://core-prod.cambridgecore.org/core/services/aop-cambridge-core/content/view/E9E18A67EED08A3A7F23C4559F81DE93/S1431927613008210a.pdf/quantitative-semeds-step-1-what-constitutes-a-sufficiently-flat-specimen.pdf), Microscopy and Microanalysis 19, suppl. 2 (2013); full text not opened by us.
- BSD height: Neggers et al., [Strain 58 (2022)](https://hal.science/hal-04502013v1). X-rays: Elam tables (`xraydb`); [Bote and Salvat, NIST](https://github.com/usnistgov/BoteSalvatICX.jl).
- **Data: Quantum Design USA**, who allow derived figures and numbers to be shared with credit. Their files are not included; the figures are not under our open licence.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
