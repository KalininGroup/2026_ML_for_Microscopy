# Evaluation: dev_calib_v10

predictor `agent`, split `dev`, 13 cases

## exact references: correct = exact structure

- cases 13, answered 13
- **top-1 23%** (95% CI 8%-50%), top-3 31%
- core similarity (Tanimoto) 0.361 (CI 0.177-0.578); mean |carbon difference| 5.69
- five-membered-ring agreement 0.923
- confidence quality: Brier 0.4548, ECE 0.448 (0 = perfectly calibrated)
- cost $0.5484
- generator recall: truth in pool top-6 2/13, top-8 3/13, top-20 3/13, anywhere 3/13
- current map used in 13 of 13; agent abstained in 0; core marked identified in 1
