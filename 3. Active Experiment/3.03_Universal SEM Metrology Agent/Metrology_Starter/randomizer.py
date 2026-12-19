"""Random starting controls for a newly opened SEM sandbox."""
from math import cos, radians, sin, sqrt, tau
import random


def random_settings(controls, rng=random):
    """Return values for session.set() using the fresh sandbox's controls."""
    def signed(low, high):
        return rng.choice([-1, 1]) * rng.uniform(low, high)

    def offset(low, high):
        angle = rng.uniform(0, tau)
        length = rng.uniform(low, high)
        return length * cos(angle), length * sin(angle)

    radius = 1e-6 * sqrt(rng.uniform(350**2, 425**2))
    theta = rng.uniform(0, tau)
    wd = rng.uniform(0.009, 0.012)

    # A new sandbox starts with the source aligned. Move it away from that point.
    tx, ty = offset(0.35, 0.38)
    sx, sy = offset(0.27, 0.31)
    return dict(
        stageX=radius * cos(theta), stageY=radius * sin(theta),
        rot=radians(rng.uniform(20, 340)), tilt=radians(rng.uniform(22, 34)),
        srot=radians(signed(25, 75)), wd=wd,
        focus=wd - 85e-6 + signed(350, 560) * 1e-6,
        gtX=controls["gtX"] + tx, gtY=controls["gtY"] + ty,
        gsX=controls["gsX"] + sx, gsY=controls["gsY"] + sy,
        bsX=signed(8, 16) * 1e-6, bsY=signed(8, 16) * 1e-6,
        stigX=rng.uniform(-0.045, 0.045), stigY=rng.uniform(-0.045, 0.045),
        mag=rng.randrange(750, 1451, 10), spot=rng.randint(5, 7),
        hv=rng.randrange(2500, 8500, 500), dwell=rng.choice([0.6e-6, 1e-6, 1.5e-6]),
        brightness=rng.randint(3, 12), contrast=rng.randint(46, 63),
        detector=rng.choice(["etd", "bse"]), res=rng.choice(["512x384", "1024x768"])
    )


def randomize_sandbox(env, rng=random):
    """Apply a hard start immediately after a sandbox reset. Return the new observation."""
    if env.challenge is not None or env.session is None or env.session.challenge is not None:
        raise ValueError("Use this only after resetting a sandbox.")
    s = env.session
    s.set(**random_settings(env.values, rng))
    if s.clock["mode"] == "simulated":
        s.wait(0.6)
    # Keep TwinEnv's relative moves in sync with the actual controls.
    env.values = s.get()
    image, ro = s.acquire()
    obs = env.observe(image, ro)
    return obs, {"session": s.id, "challenge": None, "readouts": ro}
