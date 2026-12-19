"""Collect the 10 main figures (and supplementary ones) into figures/final/ with stable names.

    python scripts/make_final_figures.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phagekin.config import FIGURES  # noqa: E402

MAIN = [
    ("F01_data_overview.png", "stage1/s1_example_tracks.png"),
    ("F02_mobility_law_collapse.png", "stage2/s2_data_collapse.png"),
    ("F03_ct_hmm_posteriors.png", "stage3/s3_example_posteriors.png"),
    ("F04_lomo_confusion.png", "stage4/s4_confusion_matrices.png"),
    ("F05_events_and_calibration.png", "stage4/s4_events_calibration.png"),
    ("F06_hazard_laws.png", "stage5/s5_hazards_truth.png"),
    ("F07_depletion_two_observables.png", "stage6/s6_c_curves_by_condition.png"),
    ("F08_mass_balance_koff_kdig.png", "stage7/s7_mass_balance.png"),
    ("F09_observability.png", "stage8/s8_observability.png"),
    ("F10_neural_vs_physical.png", "stage9/s9_neural_vs_physical.png"),
]
SUPP = [
    ("S01_mobility_alpha_delta_bootstrap.png", "stage2/s2_alpha_delta_bootstrap.png"),
    ("S02_method_comparison_stage3.png", "stage3/s3_method_comparison.png"),
    ("S03_accuracy_strata.png", "stage4/s4_strata.png"),
    ("S04_simulated_regimes.png", "stage4/s4_regimes.png"),
    ("S05_depletion_examples.png", "stage6/s6_c_curves_examples.png"),
    ("S06_depletion_agreement.png", "stage6/s6_agreement_scatter.png"),
    ("S07_parameter_recovery.png", "stage8/s8_parameter_recovery.png"),
    ("S08_ppc_SAUJ7P.png", "stage8/s8_ppc_SAUJ7P.png"),
    ("S09_ppc_FZKVZK.png", "stage8/s8_ppc_FZKVZK.png"),
    ("S10_motion_fingerprint_N.png", "stage1/s1_motion_fingerprint.png"),
]
out = FIGURES / "final"; out.mkdir(parents=True, exist_ok=True)
for name, src in MAIN + SUPP:
    shutil.copyfile(FIGURES / src, out / name)
    print(f"{name:42s} <- figures/{src}")
