"""Regenerates every result in order (CPU).

Run: python -m src.pipelines.run_all [--with-cnn]"""

import importlib
import sys
import time

STEPS = [
    ("data previews + feature table", "src.visualization.previews.patch_stats"),
    ("features of every window", "src.data.window_grid"),
    ("final protocol", "src.pipelines.final_analysis"),
    ("ensemble", "src.experiments.ensemble"),
    ("cross-prediction", "src.experiments.cross_prediction"),
    ("robustness (nested penalty, permutation, null run)", "src.experiments.robustness"),
    ("drift", "src.experiments.drift"),
    ("domain depth (Phase channel)", "src.experiments.domain_depth"),
    ("vocabulary vs selection", "src.experiments.vocabulary_vs_selection"),
    ("stability, interactions, lapse rate", "src.experiments.agent_noise"),
    ("wall-detector thresholds", "src.experiments.wall_thresholds"),
    ("one pooled GPT formula", "src.experiments.pooled_gpt"),
    ("term stability (bootstrap, thresholds)", "src.experiments.term_stability"),
    ("location control", "src.experiments.location_control"),
    ("two-objective mixture", "src.experiments.mixture"),
    ("exemplar model", "src.experiments.exemplar"),
    ("explanation figures", "src.visualization.figures.explain_step"),
    ("prototypes", "src.visualization.figures.prototypes"),
    ("summary figure", "src.visualization.figures.summary_figure"),
    ("saved reward models", "src.tools.predict"),
]
CNN_STEPS = [
    ("CNN residual analysis", "src.experiments.cnn_residual"),
    ("CNN scorers for the blended predictor", "src.models.cnn_model"),
]


def run(module: str) -> None:
    mod = importlib.import_module(module)
    argv, sys.argv = sys.argv, [module] + (["--export"] if module == "src.tools.predict" else [])
    try:
        if module == "src.models.cnn_model":
            from src.data.loading import GPT_TRACES
            for trace in GPT_TRACES:
                mod.train_and_save(trace)
        else:
            mod.main()
    finally:
        sys.argv = argv


def main() -> None:
    steps = STEPS + (CNN_STEPS if "--with-cnn" in sys.argv else [])
    total = time.perf_counter()
    for name, module in steps:
        start = time.perf_counter()
        print(f"\n=== {name} ({module}) ===", flush=True)
        run(module)
        print(f"--- {name}: {time.perf_counter() - start:.0f} s", flush=True)
    print(f"\nAll done in {(time.perf_counter() - total) / 60:.1f} min")


if __name__ == "__main__":
    main()
