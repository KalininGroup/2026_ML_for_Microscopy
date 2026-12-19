# Evaluation: v11_toat_test

predictor `agent`, split `test`, 15 cases

## exact references: correct = exact structure

- cases 15, answered 15
- **top-1 0%** (95% CI 0%-20%), top-3 0%
- core similarity (Tanimoto) 0.219 (CI 0.161-0.285); mean |carbon difference| 2.93
- five-membered-ring agreement 1.0
- confidence quality: Brier 0.6135, ECE 0.751 (0 = perfectly calibrated)
- cost $0.4955
- generator recall: truth in pool top-6 0/15, top-8 0/15, top-20 3/15, anywhere 3/15
- current map used in 15 of 15; agent abstained in 0; core marked identified in 2
