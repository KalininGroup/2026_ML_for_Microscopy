# TwinLitho dose and robustness experiments

Use Python 3.11 in the extracted folder. Install requirements.txt, then run python robustness.py, python maps.py and python second.py. The included best.pt is the fixed epoch 25 U-Net. No retraining is required. Upstream simulator and LICENSE from KenanElibol/TwinLitho revision 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f.

Each folder has a summary, individual scores with process settings, and compressed dose arrays keyed by method along with ids and target. The original simulator thresholds exposure at 1 on an 80 by 80 grid. Dose is bounded from 0 to 4. Mean dose matching to within 0.000001 per layout is equivalent to matching total dose on this grid. Original is the unrestricted U-Net. Physics uses 35 inverse steps. Scaled uniformly rescales Original to the Physics budget.

robust covers official splits plus 48 additional masks (12 each of lines, dots, rings and bowties, seeds 800 through 811). Refined projects the U-Net output to the budget, then uses 35 Adam steps with nominal soft Dice and projection after each step. This recovers much of the loss from scaling but falls short of Physics on all reported splits.

second is a follow-up on 48 new masks (900 through 911). PhysicsPlus starts from Physics and uses 35 projected steps with nominal and mildly perturbed soft Dice. Random mean IoU changes by only 0.000025. The methods in the two folders were tested on different draws, so compare each with its own Physics control.

Each fresh set has 12 independently sampled processes shared across its 48 layouts. Random means average 576 pairs, not 576 independent processes. The draws are within the training ranges (core 0.85 to 1.45 nm, gain 0.82 to 1.18, integer dx 0 to 4 and dy -3 to 1 pixels). The plans are fixed across trials. All 344 masks across training, validation, official and new sets are distinct. These are synthetic tests. The larger training set and higher dose of Original limit claims about architecture alone. Contour means omit empty outcomes. The maps use nominal settings unless marked shift.
