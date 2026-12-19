# Ablation runs

Each file is `rose_adaptive` with the twin profile and one setting changed, on tuning seeds:

| File | Command option | Seeds |
|:--|:--|:--|
| no_guard.csv | `--set guard.max_focus_jump_um=99 --set guard.max_astig_um=99 --set guard.max_sigma_focus_um=99 --set guard.max_sigma_astig_um=99` | 0–69, all tasks |
| cnr_margin_1.1.csv | `--set cnr_margin=1.1` | 0–69, all tasks |
| guard_every_run_S1-a.csv | `--set guard.max_focus_jump_um=0` | 0–69, S1-a |
| no_focus_correction_S1-a.csv | `--set cs_focus_fraction=0.0` | 0–34, S1-a |
| full_focus_correction_S1-a.csv | `--set cs_focus_fraction=1.0` | 0–34, S1-a |
| real_profile_no_stig_verification.csv | copy of `gemini500_real.yaml` with `stig_verify_above_um: null`, run with `--instrument <copy>` (stopped after S1-b seed 33) | 0–199 S1-a, 0–33 S1-b |

The default to compare with is results/rose_adaptive_twin.csv on the same seeds.
