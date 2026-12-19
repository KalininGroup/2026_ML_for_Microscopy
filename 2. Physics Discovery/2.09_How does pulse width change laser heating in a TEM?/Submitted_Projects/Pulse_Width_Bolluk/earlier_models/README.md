# Earlier models

Earlier development versions of the Team UConn heat model. The submitted model in `waviks-pulse-heating/` grew out of them. They are kept for transparency.

- `model_b/`: axisymmetric finite-element model
- `model_c/`: 2-D finite-element model (scikit-fem)

They are compared in `waviks-pulse-heating/CODE_COMPARISON.md`. To rerun the comparison, from `waviks-pulse-heating/`:

    python team_benchmark.py --model-b ../earlier_models/model_b --model-c ../earlier_models/model_c/model_c_sim.py
