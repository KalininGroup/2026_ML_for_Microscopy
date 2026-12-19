"""The whole pipeline for one image: frames -> mask -> decision -> carbide fraction.

    from pipeline import analyse
    result = analyse({"bse_low": image1, "se_low": image2})
    result["decision"]           # "accept", "request" or "abstain"
    result["carbide_fraction"]   # 0 to 1 if accepted, otherwise None

1. carbide_predictor.py   the exported U-Net (carbide_unet_v2.pt) gives the probability map
2. folded_mean.py         measures how uncertain that map is
3. frame_advisor.py       predicts the folded mean for every combination with more frames
4. acquisition_policy.py  decides, from the threshold and the costs of the frames
5. carbide_fraction.py    carbide pixels / all pixels of the binary mask

Keep these files, entropy_mask.py, carbide_unet_v2.pt and frame_advisor.pt next to this one.
"""
from acquisition_policy import COSTS, THRESHOLD, decide
from carbide_fraction import carbide_fraction
from carbide_predictor import VIEWS, predict, read_image
from folded_mean import folded_mean
from frame_advisor import advise, load_advisor


def load_frames(files):
    """Read the images. files: frame name -> path, or None for a frame you don't have."""
    return {frame: read_image(path) for frame, path in files.items() if path is not None}


def analyse(images, threshold=THRESHOLD, costs=COSTS):
    """Run the whole pipeline on one image.

    Parameters
    ----------
    images : dict
        Frame name -> 2D array, all aligned and of the same shape. "bse_low" is required;
        "bse_high", "se_low" and "se_high" are optional.
    threshold : float
        The mask is accepted when its folded mean (at 95% coverage) is below this.
    costs : dict
        Total cost of every combination of frames.

    Returns
    -------
    dict with:
        decision            "accept": the mask is good enough
                            "request": record next_frames, then run the pipeline again
                            "abstain": no combination of frames is expected to be enough
        carbide_fraction    carbide pixels / all pixels if accepted, otherwise None
        have                frames used, as a code: bse_low, bse_high, se_low, se_high
        next_frames         frames to record (empty unless the decision is "request")
        next_combination    code after recording them
        extra_cost          what they cost
        folded_mean         measured on the current map (smaller = more certain)
        options             the advisor's prediction for every combination with more frames
        prob, mask          probability map, and binary mask (probability of at least 0.5)
    """
    prob = predict(images)
    mask = prob >= 0.5
    have = "".join("1" if v in images else "0" for v in VIEWS)
    uncertainty = folded_mean(prob, load_advisor()[1])
    options = advise(images, prob)
    decision, combination = decide(have, uncertainty, options, threshold, costs)
    return {
        "decision": decision,
        "carbide_fraction": carbide_fraction(mask) if decision == "accept" else None,
        "have": have,
        "next_frames": [v for v, new in zip(VIEWS, combination) if new == "1" and v not in images],
        "next_combination": combination if decision == "request" else None,
        "extra_cost": costs[combination] - costs[have],
        "folded_mean": uncertainty,
        "options": options,
        "prob": prob,
        "mask": mask,
    }


def describe(result):
    """The decision as text."""
    if result["decision"] == "accept":
        return f"ACCEPT: the mask is good enough. Carbide fraction: {result['carbide_fraction']:.1%}"
    if result["decision"] == "request":
        return (f"REQUEST: record {' and '.join(result['next_frames'])} (extra cost {result['extra_cost']}), "
                "then run the pipeline again with all frames")
    reason = "no combination of frames is expected to be good enough" if result["options"] else \
        "still not good enough with all 4 frames"
    return f"ABSTAIN: {reason}. No carbide fraction is given."
