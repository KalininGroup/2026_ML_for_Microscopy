# Challenge 1.4: Molecular Structure Determination by High-resolution SPM
Owners: **Eric Altman (Yale)** (eric.altman@yale.edu) · **Percy Zahl (BNL)** (pzahl@bnl.gov)

## Official task (from the Miro board, 14 Dec 2026)
**Challenge:** determine the chemical structure of unknown molecules from HR-AFM frequency-shift (Δf)
images and tunnelling-current (I) maps: which atoms are present and how they are connected,
combining the measured data, background information about the molecules, and the rules of chemistry.

**Input:** Δf images and I maps · background information about the sample and possible elements ·
ppafm for validation.

**Expected output:**
1. A **workflow** for determining molecular structures from the data
2. **Candidate structures** with atomic identities and connectivity
3. Special focus on **slightly out-of-plane functional side groups** (the -R groups), besides the
   easy-to-see aromatic core
4. **Statistical confidence estimates** for the proposed structures

**Data:** BNL Box "HRAFM-exp-images". Of special interest are the meteorite molecules in
Frye-Jones et al., PSJ 2026 (doi:10.3847/PSJ/ae9a8d), whose structures have **unresolved -R groups**.

**References:** BNL news 123172 · Arias et al. JPCA 2023 (Auto-HR-AFM) · Schuler et al. E&F 2017
· ACS AMI 15(18), 22692 (still to read) · ppafm

## How our repo maps to the deliverables
| Deliverable | Where |
|---|---|
| Workflow | `README.md` pipeline + `src/hrafm/agent.py` (segment → propose → simulate → compare → refine) |
| Candidates with atoms & connectivity | agent output: top-k SMILES, checked by RDKit and allowed elements |
| Out-of-plane side groups | 3-D geometry kept in `simulate.py`; candidates differ only in R groups and are ranked at **several tip heights** |
| Confidence | `src/hrafm/rank.py`: multi-height SSIM → softmax probabilities, plus the margin to the runner-up |

## Questions for Altman / Zahl (ask at the opening)
1. Are **tunnelling-current (I) maps** available for the meteorite molecules? (The share only has Δf renderings.)
2. Can we get **raw .nc data** (real Δf values, pixel size, tip heights) instead of PNG renderings?
3. Which **elements** are allowed per sample? (MS says C, H, N, O, S, plus Fe/Mg compounds in meteorites.)
4. What are the **R-group candidates** they consider for the PSJ structures?
5. What do the CPTsample annotation categories mean?
6. How do you want confidence reported (probability per candidate, or per atom/bond)?
