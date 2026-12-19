"""A deliberately simple CPU baseline; confidence is an uncalibrated heuristic."""

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter


def predict(image, sigma=0.0, min_distance=4, threshold=0.25):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D image")
    if sigma < 0 or min_distance < 1 or not 0 <= threshold <= 1:
        raise ValueError("sigma>=0, min_distance>=1 and 0<=threshold<=1 required")
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    processed = gaussian_filter(scaled, sigma) if sigma else scaled.copy()
    size = 2 * min_distance + 1
    # Require positive local prominence: constant images must yield no columns.
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = (
        (processed == maximum_filter(processed, size=size, mode="reflect"))
        & (processed > threshold)
        & (processed - floor > 1e-8)
    )
    # Each equal-valued plateau produces at most one candidate.
    labels, count = label(mask)
    # A plateau has a constant value. np.unique(...,return_index=True)
    # gives its first row-major member exactly as the original np.where.
    rr,cc=np.nonzero(labels)
    _,ix=np.unique(labels[rr,cc],return_index=True)
    candidates=[(processed[row,col],int(row),int(col)) for row,col in zip(rr[ix],cc[ix])]
    kept=[]
    grid={}
    for _,row,col in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        block=row//min_distance,col//min_distance
        if all((row-r)**2+(col-c)**2>=min_distance**2
                for i in range(block[0]-1,block[0]+2) for j in range(block[1]-1,block[1]+2)
                for r,c in grid.get((i,j),())):
            kept.append((row,col))
            grid.setdefault(block,[]).append((row,col))
    residual = scaled - gaussian_filter(scaled, 1)
    noise = np.median(np.abs(residual - np.median(residual))) / 0.6745
    points, confidences = [], []
    for row, col in kept:
        r0, r1 = max(0, row - 2), min(image.shape[0], row + 3)
        c0, c1 = max(0, col - 2), min(image.shape[1], col + 3)
        patch = processed[r0:r1, c0:c1]
        weights = np.maximum(patch - patch.min(), 0)
        total = weights.sum()
        yy, xx = np.mgrid[r0:r1, c0:c1]
        points.append(
            [float((weights * xx).sum() / total), float((weights * yy).sum() / total)]
            if total
            else [col, row]
        )
        prominence = max(float(processed[row, col] - floor[row, col]), 0)
        confidences.append(prominence / (prominence + 3 * noise + 1e-12))
    return {
        "xy": np.asarray(points, dtype=float).reshape(-1, 2),
        "confidence": np.asarray(confidences, dtype=float),
        "image_confidence": float(np.median(confidences)) if confidences else 0.0,
        "processed": processed,
    }
