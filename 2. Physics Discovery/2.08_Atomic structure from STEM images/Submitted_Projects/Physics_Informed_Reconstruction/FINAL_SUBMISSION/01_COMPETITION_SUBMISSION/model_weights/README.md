# Model weights and data-derived resources

The weights are not stored in this branch. They ship inside the frozen package `Final_Competition_Frozen.zip` as an asset of the GitHub Release **physstem-recon-final-v1**:

    https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/physstem-recon-final-v1/Final_Competition_Frozen.zip
    sha256 6170c6c7fee494f2160fb55fff8840ed21a053497b1d0e681c0252a49357e607   (37,857,586 bytes)

This is the same archive that was frozen at 2026-12-17T09:29:52-0600 (machine time -06:00), byte for byte. After unzipping, `shasum -a 256 -c SHA256SUMS` checks all 143 files. A copy of that list is in ../manifest/frozen_package_SHA256SUMS_143.txt.

| Resource | Path inside the package | Role in the frozen model | sha256 |
|---|---|---|---|
| picker_lgbm.joblib | runtime/16_learned_picker/picker_lgbm.joblib | LightGBM 2209 lambdarank picker (55 features, Top-10, argmax) | `be8e882607591ccff5382ba421a3b676bade05382278736f573a5abdb215a8ac` |
| features.json | runtime/16_learned_picker/features.json | ordered list of the 55 picker features | `fdfd50e2cc4e6a82121c7fddded946ea1e60289f69fa2122ede67814fe643937` |
| thickness_regressor.joblib | runtime/06_thickness_regression/thickness_regressor.joblib | H3: ExtraTrees regressor for material thickness h, vacuum v and c (RF/XGB members are stored but not used) | `e0eaee26beaaffa7171d1badd8be8b8a051cfd1902e822fdeb970515d3a2b3e1` |
| lib.json | runtime/00_baseline/lib.json | crystallographic template library built from Training structures (also used for element-role and layer-order priors) | `6a4a685863a5bf1ad4f7891fc8fc16721d651842e1bb60a7e160c189a5bba7d4` |
| f3.pkl | runtime/00_baseline/models/f3.pkl | template store used at inference (full library, key 3) | `5b8d01492194e104e4820daab0eda79e9b854110ff44aebcc39abfe7f5d4a681` |
| priors.pkl | runtime/00_baseline/models/priors.pkl | physics priors used by B3 scoring | `8cbba03ac9a3d1bccc2c8a393098854e08e12c474d560c18511bd66aec841c05` |
| weights.json | runtime/00_baseline/weights.json | B3 score weights (calibrated on 50 Training control samples, cv.json) | `2a34290938edcd4bbda7983389fc98072c5695e3f1d39a181a6ebef68a7974f7` |
| frozen.joblib | runtime/12_multi_objective_ranking/400/frozen.joblib | ML2 multi-objective ranker from an earlier release; shipped with the runtime and NOT used by infer_2209.py | `9ce478928f46a8dcb8446283e667926fe214e3c7314174bd4447a794c2aca394` |

The fold libraries f0–f2.pkl exist for out-of-fold (sha256(formula) % 3) training-candidate generation. Inference uses f3.pkl only.

**Licence.** All rights are reserved by the authors (see LICENSE). No redistribution licence is granted. The resources are derived from the official Train split of HF knc6/microscopygpt-c2db-stem, whose dataset card states no licence. NIST code keeps its original notice (runtime/00_baseline/source/NOTICE.txt). LightGBM (MIT) and xgboost (Apache-2.0) are vendored under deps/.
