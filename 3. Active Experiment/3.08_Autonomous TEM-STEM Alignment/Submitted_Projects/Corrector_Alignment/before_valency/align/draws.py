# random hidden misalignments from the published ranges (js/scenarios.js), as true optics in knob units
import numpy as np

def draw(rng, scale=1.0):
    sg = lambda: rng.choice([-1, 1])
    return {"C1": sg() * (2 + rng.random() * 38) * scale, "C3": sg() * (6 + rng.random() * 54) * scale,
            "A1": (8 + rng.random() * 110) * scale, "A1a": rng.random() * 180,
            "B2": (120 + rng.random() * 2400) * scale, "B2a": rng.random() * 360,
            "A2": (120 + rng.random() * 2400) * scale, "A2a": rng.random() * 120,
            "A3": rng.random() * 15 * scale, "A3a": rng.random() * 90}
