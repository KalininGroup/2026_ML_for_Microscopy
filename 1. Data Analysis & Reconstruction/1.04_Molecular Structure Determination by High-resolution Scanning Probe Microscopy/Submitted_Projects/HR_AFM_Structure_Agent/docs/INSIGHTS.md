# What the papers tell us (read before day 1)

## 1. Auto-HR-AFM (Arias, Zhang, Zahl, Hollen, J. Phys. Chem. A 127, 6116, 2023; SI)
- Zahl's group already automated HR-AFM: a script picks molecules on an STM map, takes HR-AFM images and
  **adjusts the tip-molecule distance** until the image is good, logging every step.
- The decision model is **Detectron2 instance segmentation** trained on COCO polygons drawn in
  makesense.ai. The labels: **ideal** distance (green), **too far** (red), **too close** (purple).
- ⇒ `CPTsample/annotations.json` is very likely this kind of label set. Check the categories:
  `python -c "import json;d=json.load(open('data/raw/HRAFM-exp-images/CPTsample/annotations.json'));print(d.get('categories'))"`
- Setup: Cu(111), 5 K, CO tip, qPlus at 30.2 kHz, ~60 pm amplitude, GXSM constant-height mode.
- **Our opportunity:** add an LLM agent on top of this loop that explains its decisions, decides
  where to image next and proposes structures. This is the "agent-driven instrument" award.

## 2. Heavy-oil mixtures by AFM (Schuler et al., Energy & Fuels 31, 6856, 2017; SI)
- Three classes for molecules in mixtures: **PAH**, **aliphatic chains**, **bulky (non-planar)**;
  many molecules mix them.
- Expert cues (now in the agent prompt): pentagons are common (fluorene / fluoranthene); S appears as
  a bigger bright spot; C=O as a dark spot; NH as an elongated bright feature; bulky groups hide the PAH core.
- Structures were assigned from **several images at different heights**, and labelled
  "high uncertainty" vs "ambiguous but high confidence". Our output should use the same honesty.
- They checked AFM structures against MS via **carbon number vs DBE**: an extra validation we can add
  using the meteorite MS data (PSJ 2026).

## 3. Meteorite study (BNL news, Sept 2026; PSJ 2026)
- Imaging a handful of molecules took **days to months**, which is the bottleneck we attack.
- MS gives formulas, but one formula has many isomers, and only AFM shows how atoms connect.
- Murchison vs Aguas Zarcas share only a small fraction of molecules.

## Official task now known (see CHALLENGE_1.4.md)
The task is **structure determination with confidence**, focused on **out-of-plane side groups**.
So **Track B is the main deliverable**. Track A (tip height) is a supporting step: pick the best image
height before proposing structures.

## Two tracks for the team
| Track | Data | Metric | Award fit |
|---|---|---|---|
| A. **Tip-height agent** (far/ideal/close + z step) | PTCDA Z0–Z14 stack, CPT annotations | agreement with labels; picks the ideal Z | Agent-driven instrument |
| B. **Structure agent** (propose → ppafm → compare) | PTCDA, H2Pc, TOAT (known), meteorites | blind-test top-1/top-3, SSIM | Best AFM/SPM |

Priority: B (structure + confidence) first. A is a helper and a bonus for the agent-driven award.
