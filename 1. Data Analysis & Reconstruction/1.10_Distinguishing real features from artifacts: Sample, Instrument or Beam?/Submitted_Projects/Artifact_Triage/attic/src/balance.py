"""
1.balance.py - measures and proposes and config.py sets the policy - for a balanced dataset it returns strategy = "none" 

2.class balance utilities for classififcation and segmentation - dataset could be balanced , skewed - each function measures the sataset and returns a strategy

3.from src import balance 

"""

from __future__ import annotations
import numpy as np


def class_counts (labels , num_classes =None):
    "counts per class"
    y = np.asarray(labels)
    if y.ndim == 1:
        if num_classes is None:
            num_classes = int(y.max()) + 1
        return np.bincount(y.astype(int) , minlength = num_classes)
    return y.astype(np.float32).sum(axis=0)
    
def foreground_fraction(masks):#for image segmentation (ex- 0-background and 1 is foreground) 
    "fraction of foreground pixels"

    "mask: (H,W) single mask -> float; (N,H,W) -> (N,) ; (N,H,W,C) -> (N,C) "

    m = np.asarray(masks)
    if m.ndim == 2:
        return float(m.mean())
    if m.ndim == 3:
        return m.mean(axis=(1,2))
    return m.mean(axis=(1,2))
    
def skew_ratio(counts):
    """max / min over classess that occur 1.0 = balanced ; > 3 its skewed  """
    c = np.asarray(counts , dtype=np.float64) #counts hold the labels 
    present = c[c > 0] # returns true , false  -> o/p true vals
    if present.size == 0: #case for where the class is empty 
        return 1.0
    return float(present.max() / present.min())

def is_skewed(counts , threshold=3.0):
    return skew_ratio(counts) >= threshold #checks if the skew ratio crossess the threshold 


#weights 

def inverse_frequency_weights(counts , power =1.0 , clip =10.0):

    "per-class loss weights proporioal to (1/count) ** power "
    c = np.asarray(counts, dtype=np.float64)
    w = np.zeros_like(c)

    present = c > 0
    if not present.any():
        return w.astype(np.float32)
    w[present] = 1.0 / np.power(c[present] , power)
    w[present] /= w[present].mean()
    w[present] = np.clip(w[present] , 1.0 / clip , clip)
    return w.astype(np.float32)


def sample_weights(labels , power =1.0 , clip = 10.0):
    """per sample weights for weightedrandomsampler"" 
    single label(N,) : weight of the sample class 
    multilabel (N,C) mean weight of the positive labels it carries"""

    y = np.asarray(labels)
    if y.ndim == 1:
        weights = inverse_frequency_weights(class_counts(y) , power , clip)
        return weights[y.astype(int)]
    if y.ndim != 2:
        raise ValueError("lables must be (N,) or (N,C)")
    
    class_w = inverse_frequency_weights(y.sum(axis=0) , power , clip)
    positives = np.maximum(y.sum(axis=1) , 1.0)
    return (y*class_w).sum(axis=1) / positives


def pos_weights_from_fraction(fg_fraction , eps=1e-6):
    """pos_Weight for BCEWithLogits on binary segmentation mask"""
    fg = float(np.clip(fg_fraction , eps , 1.0 - eps))
    return (1.0 - fg) / fg


#splitting 
def stratified_split(labels , val_fraction = 0.2 , seed =42): #the training and validation hsould have same ratio of the class labels 
    "return (train_idx , val_idx) that keeps every class represented"
    "single - label : stratified by class , multi-label stratifierd by the number of positive labels per sample"
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    n = len(y)
    if n == 0:
        raise ValueError("empty label array")
    
    key = y if y.ndim == 1 else y.sum(axis = 1)
    val = []
    for value in np.unique(key):
        idx = np.where(key == value)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        if len(idx) > 1:
            n_val = max(1,n_val)
        val.extend(idx[:n_val].tolist())

    if not val :
        val = rng.choice(n , size=1 , replace =False).tolist()

    val = np.array(sorted(set(val)) , dtype =int)
    mask = np.zeros(n, dtype=bool)
    mask[val] = True
    return np.where(~mask)[0] , val
    

#threshold 
def balanced_accuracy(y_true , y_pred):
    """(sensitivity + spcificity ) / 2"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return 0.5 * (sens + spec)

def f1_score(y_true , y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0



def find_threshold(scores , labels , metric="balanced_accuracy" ,n=101):
    "pick the decision threshold on validation data only"
    "returns threshold,score - never tune this on test dataset"
    s = np.asarray(scores , dtype=np.float64).ravel()
    y =np.asarray(labels).astype(int).ravel()
    lo , hi = float(s.min()) , float(s.max())
    if hi <= lo:
        return 0.5, 0.0
    
    scorer = balanced_accuracy if metric == "balanced_accuracy" else f1_score
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(lo, hi, n):
        value = scorer(y, (s >= t).astype(int))
        if value > best_v:
            best_t, best_v = float(t), float(value)
    return best_t, best_v


def find_thresholds(scores, labels, metric="balanced_accuracy", n=101):
    """Per-column thresholds for a multi-label (N, C) score matrix."""
    s = np.asarray(scores)
    y = np.asarray(labels)
    if s.ndim == 1:
        return [find_threshold(s, y, metric, n)]
    return [find_threshold(s[:, c], y[:, c], metric, n) for c in range(s.shape[1])]



def describe(labels):
    """Compact, loggable summary of the distribution you actually got."""
    counts = class_counts(labels)
    return {
        "counts": counts.tolist(),
        "skew_ratio": round(skew_ratio(counts), 3),
        "skewed": bool(is_skewed(counts)),
    }


def recommend(counts, threshold=3.0):
    """Suggest a strategy from the observed counts (does not apply it)."""
    ratio = skew_ratio(counts)
    if ratio < threshold:
        return {
            "strategy": "none",
            "loss": "bce",
            "weighted_sampler": False,
            "class_weights": None,
        }
    return {
        "strategy": "reweight",
        "loss": "focal" if ratio >= 10.0 else "bce_dice",
        "weighted_sampler": True,
        "class_weights": inverse_frequency_weights(counts).tolist(),
    }


