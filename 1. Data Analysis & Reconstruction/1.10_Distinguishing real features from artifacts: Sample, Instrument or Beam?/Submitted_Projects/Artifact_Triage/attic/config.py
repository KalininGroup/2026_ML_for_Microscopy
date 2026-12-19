#class balanced 
IMBALANCE_THRESHOLD = 3.0       # max/min count above which data is "skewed"
CLASS_WEIGHT_POWER = 1.0        # 0 = no reweighting, 1 = inverse frequency
CLASS_WEIGHT_CLIP = 10.0        # cap so one rare class cannot dominate
USE_WEIGHTED_SAMPLER = "auto"   # True | False | "auto"
THRESHOLD_METRIC = "balanced_accuracy"   # or "f1"