# Challenge 1.22 · Find It, Measure It: one SEM scan → a 4D map, and where AFM or EDS is still needed

Microscopy Hackathon 3 (Dec 2026). Data: Quantum Design FusionScope packages for brass, PS/LDPE polymer and Nb₃Sn wire (SE, BSD quadrants, EDS, AFM, FIRE).

**Why.** In a combined SEM + AFM microscope the SEM image of a whole field takes minutes, but each slow map (AFM height, FIRE stiffness, EDS) takes 10–70 min for a small patch. The goal is to know what the SEM alone can tell, how sure it is, and where a slow map would change the answer.

**Results.** (1) One SEM scan gives a 4D map (x, y, height, material) with a "grey = unsure" flag; confident pixels are 95–98% right. (2) Height: physics (BSD shape-from-shading) is the safe default; ML helps on a trained area (0.45 → 0.58) but loses on a new area (0.51 vs 0.60), and an uncertainty gate keeps it safe (0.58). (3) Brass Cu/Zn cannot be seen by BSD, but the 68-min EDS map can be much shorter: sampling every 4th pixel (4.4 min) reproduces 95% of the phase map, every 2nd (17 min) 97% (`figures/v2/eds_sparse.py`, `results/v2/eds_sparse.json`; simulated on the recorded map). (4) Measuring where the map is unsure beats random: 10 guided FIRE patches lift the polymer soft-domain map from 0.58 to 0.76 (random 0.65).

| From SEM only | Material | Height |
|---|---|---|
| Wire (one SE image) | F1 0.96 vs EDS (random forest, trained on the other half) | r 0.55 vs AFM |
| Polymer (one BSD scan) | F1 0.69 vs FIRE (physics-named 2-group mixture, no training) | r 0.51 vs AFM |
| Brass (one BSD scan) | "EDS needed" (predicted BSE contrast 0.26% < noise 0.86%) | r 0.81 vs AFM |

Confident pixels are 95–98% right; flagged (grey) pixels 62–66%. Demo: open `demo/sem_only_4d.html` in a browser.

## Tasks and scripts

| Task | Scripts | Main output |
|---|---|---|
| Data checks and registration | `brass_first_look.py`, `step2_register.py`, `wire_maps.py`, `poly_maps.py` | `registration_result.json` (brass AFM off by ~2 µm, −1.5° rotation) |
| 1 · Contrast source per pixel | `step3_maps.py`, `step4_figs.py`, `summary_all.py`, `figs_all.py`, `step7_physics.py`, `step7_fig.py` | `figures/contrast_maps_3samples.png`, `physics_predictions.json` |
| 2 · Height from BSD (physics vs ML) | `step5_eval.py`, `step9_afm_clean.py`, notebooks `brass_height_v5`, `height_v5b`, `polymer_transfer_v6` (Colab GPU) | `results/v5_*.csv`, `results/v6_*.csv` |
| 2b · New-area test (polymer broad area) | `broad_build.py`, `broad_eval.py`, `broad_soft.py` | `broad_eval.json`, `figures/v6_transfer.png` |
| 3 · Request → plan, predict → measure loop | `task3.py`, `step8_loop.py`, `fig_simple.py` | `loop_results.json` (polymer F1 0.58 → 0.76 with 10 guided patches vs 0.65 random) |
| 4 · Trust by sample, channel, scale | `wire_ms1..4.py`, `wire_ms5_extras.py`, `wire_ms_fig.py` | `wire_multiscale.json` |
| SEM-only 4D map | `fourd.py`, `fourd_fig.py`, `fourd_fig_slide.py`, `fourd_html.py` | `fourd_metrics.json`, `demo/sem_only_4d.html` |
| 3D map (AFM where measured, SEM elsewhere) | `step6_3d.py`, `step10_3d.py`, `snap3d.py` | `3d_maps_v3.html` |

## Run

```bash
pip install -r requirements.txt
mkdir run && cd run
mkdir datasets          # unzip the three Quantum Design packages here
cp ../results/* .       # data packs for the ML parts (dl_*.npz) and saved Colab outputs
MPLBACKEND=Agg bash ../src/run_all.sh
```

Checked from a clean folder: every saved JSON in `results/` is reproduced exactly. `results/poly_afm_clean_extra_checks.json` holds extra checks of the polymer AFM cleaning done interactively; it has no script.

CPU only; GPU parts (U-Net height models) are the notebooks in `notebooks/`, run on Google Colab with the matching `results/dl_*.npz` uploaded. Their outputs are saved in `results/` so the local pipeline runs without a GPU.

## Height from SEM (mean r vs AFM on held-out regions)

| | Physics (vendor shape-from-shading) | Linear | Hybrid U-Net |
|---|---|---|---|
| Brass | **0.65** | 0.61 | 0.61 |
| Polymer, same area | 0.45 | 0.42 | **0.58** |
| Polymer, new area (mean of both directions) | **0.60** | 0.53 | 0.51 |

Rule: physics is the safe default; ML helps only on ground it has seen. An uncertainty gate (fall back to physics where the ensemble disagrees) keeps ML from hurting on a new area.

## Limits

One area each for brass and wire, two for polymer. EDS and FIRE are uncalibrated (relative only). Ensemble uncertainty ranks errors (Spearman 0.60) but is 2–3× too small. Thresholds were set by hand. SEM scan time is not in the metadata. The raw data are not included; get them from the hackathon organisers.
