# AFM Contact 1.2.2

The trained weights and contact selection rules are unchanged from 1.0.0. Version 1.2.1 updates the code documentation for the models and offline editor. The evaluation metrics describe the model predictions before any manual intervention.

## Intended use

This release predicts the location a human reader would mark as the single contact event on a complete, calibrated AFM **retraction**. For each valid 306-sample trace, it selects a boundary and optionally labels every sample. The model uses the entire sequence, including samples after the predicted event. This is an offline analysis tool.

The output estimates an annotation convention. Experiments with a different definition of contact, an approach curve, a different cantilever or acquisition protocol, multiple events, missing contact or a different sampling density require separate evaluation. Distance in samples is specific to the acquisition. Use the measured displacement coordinate for nm.

## Bundled weights

| File | Full-data refit | Role |
|---|---|---|
| `xgb.ubj` | XGBoost, 80 rounds, depth 5, seed 42 | Default reported contact |
| `cnn.pt` | Compact 1D CNN, 18 epochs, seed 100 | Local event comparison |
| `pretrained.pt` | Three 1D U-Nets, seeds 801–803, 20 supervised epochs each | Second opinion and adaptive ensemble |

The [weight manifest](../afm_contact/models/sha256.json) records SHA-256 digests for all three files. The loader checks them before scoring and loads PyTorch tensors with `weights_only=True`. Use weights from a trusted source. The manifest detects inconsistent files and does not authenticate the publisher.

Full-data training used **3,800 marks on 2,398 distinct curves**. The two readers' votes have equal weight when the same trace has two marks. Each distinct trace contributes one training example. The auxiliary pretraining task used 1,832,610 unlabeled retractions per seed after excluding supervised pixels. No AI-generated contact labels entered training. The original data are private. The included six curves were generated with [a synthetic signal generator](../examples/generate.py).

## From force to contact

1. **XGBoost** smooths the force with a Gaussian of width two samples. Nineteen features capture position, force relative to the minimum and changes on either side at offsets of 3, 8, 16 and 32 samples. The tree estimates the fraction of votes at or before each candidate point. Every third candidate is used in training with a staggered offset. All 306 candidates are evaluated at inference.
2. **Compact CNN** uses force, differences at four scales and relative position as ten inputs. Five dilated 1D layers predict a probability for each sample. Each human vote is smoothed over neighboring points during training.
3. **Pretrained U-Net** processes 14 channels using filters of width 3, 9 and 21 and a residual encoder and decoder with skip connections. Each network learns to reconstruct masked force regions and then trains on human contact votes with noise, gain, drift and spike augmentation. Its supervised objective combines cross-entropy, cumulative probability error and a distance penalty. Inference averages the three cumulative distributions before decoding the U-Net pick.
4. **Boundary decoder** compares the expected cost of placing a single transition at each sample. Moving a candidate one step later adds the cumulative score at the current point minus the target quantile to the running cost. The earliest minimum at quantile 0.5 is the selected index. This gives a median on a monotone distribution and can also decode nonmonotone tree scores.

## Prediction modes

Both modes compute all models and diagnostics. `xgb` always reports the tree pick. The optional `adaptive` rule substitutes the midpoint of the compact CNN and averaged U-Net picks, rounding halves toward the later sample, when all three conditions hold.

- The decoded XGBoost 90th and 10th percentile positions differ by more than 10 samples.
- The compact CNN and the three individual U-Net picks span at most five samples.
- The pick decoded from the averaged U-Net distribution lies inside that span.

## Review policies

The review policy operates independently of the prediction mode. It never changes the reported contact.

- **Standard** flags a curve if the XGBoost and averaged U-Net picks differ by more than 10 samples.
- **Strict** also flags a curve if the XGBoost range between the decoded 10th and 90th percentiles exceeds 10 samples. Both measurements must be at most 10 for automatic processing. This sends all adaptive switches to review.

Use `--review-policy strict` in the CLI or `review_policy="strict"` in the Python API. The CLI saves all predictions and automatically splits them into two additional files. See the [workflow example](../README.md#route-ambiguous-curves-to-a-person).

## Output fields

| Name | Definition |
|---|---|
| `trace_id`, `curve_id`, `source`, optional `pixel_index` | Local row number, curve identifier, input basename and optional source pixel. CSVs are sorted by curve ID and point. NumPy rows receive sequential one-based identifiers. |
| `method`, `predicted_point` | Selected method and one-based contact index from 1 through 306. |
| `predicted_x_nm`, `predicted_force_nN` | Input coordinates at the reported contact. Missing x coordinates give an empty displacement field. |
| `xgb`, `cnn`, `pretrained` | One-based contact positions from XGBoost, compact CNN and averaged pretrained U-Net. |
| `gap_samples`, `review` | Absolute XGBoost to pretrained U-Net distance and the review decision under the selected policy. |
| `review_policy`, `automatic`, `review_reason` | Strict mode adds the policy name, the inverse of `review` and the trigger (`gap`, `width`, `gap+width` or `none`). |
| `proposed`, `adaptive_point`, `switch` | Neural midpoint, final adaptive position and whether that position differs from XGBoost. These describe the alternative even in default mode. |
| `spread`, `neural_span`, `ensemble_review` | Range across the three model outputs, range across the compact CNN and individual U-Net picks, and whether either exceeds 10 samples. |
| `xgb_width` | Difference between decoded positions at score quantiles 0.9 and 0.1. |
| `neural_support` | Smaller mass assigned by the two neural distributions to the ±5-sample window around the proposed point. |
| `selective` | Diagnostic position from a stricter rule requiring a large switch, strong neural support and rising local force. It does not change the reported contact. |

### Final decisions

The [offline editor](../README.md#correct-contacts-and-export-the-final-csv) retains each original prediction and appends `review_status`, `final_point`, `final_x_nm` and `final_force_nN`. The final measurements come from the selected one-based sample. An unchanged, unreviewed prediction is `automatic`. A reviewer can confirm the original sample (`confirmed`) or choose a different sample (`corrected`). Final export requires a decision on every flagged trace. Edits apply only to this report and do not update the model weights.

## Interpretation and limitations

The [seven-grid study](VALIDATION.md) compared independent fold models. The default XGBoost prediction had a median error of two samples and a mean error of 5.20. Its agreement within five samples varied from 60.25% to 87.50% across grids. The selected model still made 188 errors over ten samples from every mark. Disagreement flags help prioritize human review, and none of the reported diagnostic scores is a calibrated probability of being correct.

Both models can favor the same misleading feature. If a shift to another location changes the scientific interpretation, inspect the trace and the local experimental convention. For deployment evaluation, reserve new acquisition groups and exclude them from both masked training and fine-tuning.
