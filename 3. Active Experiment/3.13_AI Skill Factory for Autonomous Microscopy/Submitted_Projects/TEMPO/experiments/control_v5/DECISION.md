# Adopt the robust V5 detector

Promote recommended/find_particles.py into the V4 set. Its SHA-256 is 9da080431f905263b92ae2b6e63b8205e25e610c5e6fb8b79f1059807d8436b7. The other four files remain unchanged. Rollback is one file from original.

The candidate won every paired comparison, cleared the engineering objective of 0.70 minimum development F1, retained two acquisitions and passed 90/90 fresh integrated checks. The fresh recapture exposed a V4 failure in the priority 10–12 group that the new detector cleared. On the historical four-group comparison V5 lost 0.035 percentage points of official score despite higher F1. The evaluator pays for crossing the acceptance threshold and elapsed time. Once a scene passes, a higher F1 gives a safety margin without additional score credit.

This decision prioritizes avoiding complete task failures across varied development scenes. The detector is calibrated to this simulator. Keep the existing settings and validate the five-skill sequence after integration. Next investigate localized contrast estimation for sparse fields, then recovery of small round objects without increasing false positives. The generalization of optical-state interpolation and robustness to hardware remain untested.
