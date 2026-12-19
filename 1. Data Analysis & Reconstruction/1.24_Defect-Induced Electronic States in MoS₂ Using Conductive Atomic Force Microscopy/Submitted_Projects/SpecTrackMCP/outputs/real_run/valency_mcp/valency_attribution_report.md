# Valency MCP Scientific Attribution Report (MoS2)

- **MCP Endpoint:** `https://labs.valency.io/mcp`
- **Connection Status:** `connected`
- **Valency MCP Tools Chained (6):** `semantic_search_papers, get_paper_by_id, find_similar_papers, get_citing_papers, export_papers_bibtex, get_keyword_trends`
- **Queries Generated:** 10 (Stages 7A Priors, 7B Defect Attribution, 7C TIBB/Artifact Audit + 7D Citation Graph/BibTeX/Trends)

## Defect `Dataset 1:D1` (Cluster 3) — `VERIFIED_LIVE_VALENCY_MCP`
- **Topography & Spatial Halo:** flat (Δz=+11.3 pm, r_topo=4.92 nm, r_elec=2.67 nm)
- **Empirical Background Gap:** [-1.50, +0.90] V
- **Preliminary Electronic Phenotype:** `unoccupied_midgap_acceptor_like_defect`
- **Detected Mid-Gap Peaks (V):** [0.7]
- **Top Ranked Candidate Physical Identities:**
  - **Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)** — Score: `0.995` (Observable: 0.55, Valency Literature: 0.45, Papers: 4)
    - *Scanning tunneling microscopy chemical signature of point defects on the MoS2(0001) surface.* `https://pubmed.ncbi.nlm.nih.gov/14753952/`
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Oxygen-Passivated Chalcogen Vacancy (O_S / O_Se)** — Score: `0.654` (Observable: 0.39, Valency Literature: 0.26, Papers: 2)
    - *Electronic Spectroscopy of Atomic Defects in Molybdenum Disulfide under Ambient Conditions.* `10.1021/acsomega.6c07020`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Sulfur / Chalcogen Vacancy (V_S / V_Se)** — Score: `0.616` (Observable: 0.49, Valency Literature: 0.13, Papers: 1)
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
- **Physics & TIBB Audit Notes:**
  - Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak (+0.70 V) scales with lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically smaller in magnitude than the applied sample bias.
  - Sweep Hysteresis Index = 1.098: Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping.
  - Valency MCP TIBB/Artifact Audit retrieved 12 peer-reviewed reference(s) for calibration.

## Defect `Dataset 1:D2` (Cluster 1) — `VERIFIED_LIVE_VALENCY_MCP`
- **Topography & Spatial Halo:** flat (Δz=+17.3 pm, r_topo=5.70 nm, r_elec=3.45 nm)
- **Empirical Background Gap:** [-1.50, +0.86] V
- **Preliminary Electronic Phenotype:** `amphoteric_multistate_midgap_defect`
- **Detected Mid-Gap Peaks (V):** [0.4]
- **Top Ranked Candidate Physical Identities:**
  - **Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)** — Score: `0.991` (Observable: 0.54, Valency Literature: 0.45, Papers: 4)
    - *Defects, band bending and ionization rings in MoS2.* `10.1088/1361-648X/ac4f1d`
    - *Scanning tunneling microscopy chemical signature of point defects on the MoS2(0001) surface.* `https://pubmed.ncbi.nlm.nih.gov/14753952/`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Metal Vacancy / Antisite Complex (V_Mo / Mo_S2 / W_Se2)** — Score: `0.653` (Observable: 0.39, Valency Literature: 0.26, Papers: 2)
    - *Bandgap, mid-gap states, and gating effects in MoS2.* `10.1021/nl501659n`
    - *Theoretical characterisation of point defects on a MoS2 monolayer by scanning tunnelling microscopy.* `10.1088/0957-4484/27/10/105702`
  - **Oxygen-Passivated Chalcogen Vacancy (O_S / O_Se)** — Score: `0.594` (Observable: 0.33, Valency Literature: 0.26, Papers: 2)
    - *Electronic Spectroscopy of Atomic Defects in Molybdenum Disulfide under Ambient Conditions.* `10.1021/acsomega.6c07020`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
- **Physics & TIBB Audit Notes:**
  - Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak (+0.40 V) scales with lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically smaller in magnitude than the applied sample bias.
  - Sweep Hysteresis Index = 1.104: Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping.
  - Valency MCP TIBB/Artifact Audit retrieved 12 peer-reviewed reference(s) for calibration.

## Defect `Dataset 2:D1` (Cluster 1) — `VERIFIED_LIVE_VALENCY_MCP`
- **Topography & Spatial Halo:** flat (Δz=-14.1 pm, r_topo=4.28 nm, r_elec=2.66 nm)
- **Empirical Background Gap:** [-1.50, +1.28] V
- **Preliminary Electronic Phenotype:** `amphoteric_multistate_midgap_defect`
- **Detected Mid-Gap Peaks (V):** [0.9]
- **Top Ranked Candidate Physical Identities:**
  - **Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)** — Score: `0.995` (Observable: 0.55, Valency Literature: 0.45, Papers: 4)
    - *Scanning tunneling microscopy chemical signature of point defects on the MoS2(0001) surface.* `https://pubmed.ncbi.nlm.nih.gov/14753952/`
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Metal Vacancy / Antisite Complex (V_Mo / Mo_S2 / W_Se2)** — Score: `0.680` (Observable: 0.42, Valency Literature: 0.26, Papers: 2)
    - *Bandgap, mid-gap states, and gating effects in MoS2.* `10.1021/nl501659n`
    - *Theoretical characterisation of point defects on a MoS2 monolayer by scanning tunnelling microscopy.* `10.1088/0957-4484/27/10/105702`
  - **Sulfur / Chalcogen Vacancy (V_S / V_Se)** — Score: `0.637` (Observable: 0.51, Valency Literature: 0.13, Papers: 1)
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
- **Physics & TIBB Audit Notes:**
  - Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak (+0.90 V) scales with lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically smaller in magnitude than the applied sample bias.
  - Sweep Hysteresis Index = 1.098: Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping.
  - Valency MCP TIBB/Artifact Audit retrieved 12 peer-reviewed reference(s) for calibration.

## Defect `Dataset 2:D2` (Cluster 1) — `VERIFIED_LIVE_VALENCY_MCP`
- **Topography & Spatial Halo:** flat (Δz=-14.2 pm, r_topo=5.74 nm, r_elec=3.31 nm)
- **Empirical Background Gap:** [-1.92, +1.32] V
- **Preliminary Electronic Phenotype:** `amphoteric_multistate_midgap_defect`
- **Detected Mid-Gap Peaks (V):** [0.8]
- **Top Ranked Candidate Physical Identities:**
  - **Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)** — Score: `0.996` (Observable: 0.55, Valency Literature: 0.45, Papers: 4)
    - *Scanning tunneling microscopy chemical signature of point defects on the MoS2(0001) surface.* `https://pubmed.ncbi.nlm.nih.gov/14753952/`
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Metal Vacancy / Antisite Complex (V_Mo / Mo_S2 / W_Se2)** — Score: `0.653` (Observable: 0.39, Valency Literature: 0.26, Papers: 2)
    - *Bandgap, mid-gap states, and gating effects in MoS2.* `10.1021/nl501659n`
    - *Theoretical characterisation of point defects on a MoS2 monolayer by scanning tunnelling microscopy.* `10.1088/0957-4484/27/10/105702`
  - **Oxygen-Passivated Chalcogen Vacancy (O_S / O_Se)** — Score: `0.612` (Observable: 0.35, Valency Literature: 0.26, Papers: 2)
    - *Electronic Spectroscopy of Atomic Defects in Molybdenum Disulfide under Ambient Conditions.* `10.1021/acsomega.6c07020`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
- **Physics & TIBB Audit Notes:**
  - Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak (+0.80 V) scales with lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically smaller in magnitude than the applied sample bias.
  - Sweep Hysteresis Index = 1.104: Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping.
  - Valency MCP TIBB/Artifact Audit retrieved 12 peer-reviewed reference(s) for calibration.

## Defect `Dataset 3:D1` (Cluster 2) — `VERIFIED_LIVE_VALENCY_MCP`
- **Topography & Spatial Halo:** flat (Δz=+13.4 pm, r_topo=3.92 nm, r_elec=2.45 nm)
- **Empirical Background Gap:** [-1.50, +1.08] V
- **Preliminary Electronic Phenotype:** `amphoteric_multistate_midgap_defect`
- **Detected Mid-Gap Peaks (V):** [0.7]
- **Top Ranked Candidate Physical Identities:**
  - **Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)** — Score: `0.956` (Observable: 0.51, Valency Literature: 0.45, Papers: 4)
    - *Scanning tunneling microscopy chemical signature of point defects on the MoS2(0001) surface.* `https://pubmed.ncbi.nlm.nih.gov/14753952/`
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Oxygen-Passivated Chalcogen Vacancy (O_S / O_Se)** — Score: `0.667` (Observable: 0.41, Valency Literature: 0.26, Papers: 2)
    - *Electronic Spectroscopy of Atomic Defects in Molybdenum Disulfide under Ambient Conditions.* `10.1021/acsomega.6c07020`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Sulfur / Chalcogen Vacancy (V_S / V_Se)** — Score: `0.655` (Observable: 0.53, Valency Literature: 0.13, Papers: 1)
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
- **Physics & TIBB Audit Notes:**
  - Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak (+0.70 V) scales with lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically smaller in magnitude than the applied sample bias.
  - Sweep Hysteresis Index = 0.453: Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping.
  - Valency MCP TIBB/Artifact Audit retrieved 12 peer-reviewed reference(s) for calibration.

## Defect `Dataset 4:D1` (Cluster 4) — `VERIFIED_LIVE_VALENCY_MCP`
- **Topography & Spatial Halo:** flat (Δz=+12.2 pm, r_topo=2.23 nm, r_elec=1.53 nm)
- **Empirical Background Gap:** [-0.60, +1.40] V
- **Preliminary Electronic Phenotype:** `amphoteric_multistate_midgap_defect`
- **Detected Mid-Gap Peaks (V):** [1.2]
- **Top Ranked Candidate Physical Identities:**
  - **Transition-Metal Substitutional Impurity (e.g. Re, Nb, Cr, Fe, W)** — Score: `0.893` (Observable: 0.44, Valency Literature: 0.45, Papers: 4)
    - *Scanning tunneling microscopy chemical signature of point defects on the MoS2(0001) surface.* `https://pubmed.ncbi.nlm.nih.gov/14753952/`
    - *Defects, band bending and ionization rings in MoS2* `10.1088/1361-648X/ac4f1d`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Oxygen-Passivated Chalcogen Vacancy (O_S / O_Se)** — Score: `0.692` (Observable: 0.43, Valency Literature: 0.26, Papers: 2)
    - *Electronic Spectroscopy of Atomic Defects in Molybdenum Disulfide under Ambient Conditions.* `10.1021/acsomega.6c07020`
    - *Single atom chemical identification of TMD defects in ambient conditions.* `10.1088/1361-6528/ae5194`
  - **Metal Vacancy / Antisite Complex (V_Mo / Mo_S2 / W_Se2)** — Score: `0.680` (Observable: 0.42, Valency Literature: 0.26, Papers: 2)
    - *Bandgap, mid-gap states, and gating effects in MoS2.* `10.1021/nl501659n`
    - *Theoretical characterisation of point defects on a MoS2 monolayer by scanning tunnelling microscopy.* `10.1088/0957-4484/27/10/105702`
- **Physics & TIBB Audit Notes:**
  - Tip-Induced Band Bending (TIBB): Apparent cAFM bias peak (+1.20 V) scales with lever-arm factor alpha in [0.3, 0.8]; intrinsic defect energy relative to E_F is typically smaller in magnitude than the applied sample bias.
  - Sweep Hysteresis Index = 0.453: Elevated hysteresis suggests bias-driven charge-state switching or carrier trapping.
  - Valency MCP TIBB/Artifact Audit retrieved 12 peer-reviewed reference(s) for calibration.
