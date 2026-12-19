import numpy as np
LEVELS = (.035, .07, .11, .16, .21, .27, .33, .40)


def simulated(seed):
    for i, sub in enumerate(np.random.SeedSequence(seed).spawn(24)):
        rng = np.random.default_rng(sub)
        group = f"s{seed}-g{i:02}"
        family = ("regular", "crowded", "weak", "streaks")[i % 4]
        pitch = rng.uniform(4.5, 5.7) if family == "crowded" else rng.uniform(7, 10)
        grid = np.indices((23, 23)).reshape(2, -1).T - 11
        a = rng.uniform(0, np.pi / 2)
        c, s = np.cos(a), np.sin(a)
        q = grid @ np.array([[c, s], [-s, c]]) * pitch + rng.uniform(29, 34, 2)
        q += rng.normal(0, .28, q.shape)
        q = q[(np.linalg.norm(q-31.5, axis=1) < rng.uniform(23, 30))
              & (rng.random(len(q)) > .10)]
        amp = rng.uniform(.72, 1.15, len(q))
        if family == "weak":
            amp[::3] *= .38
        y, x = np.indices((64, 64))
        w = rng.uniform(.95, 1.32)
        clean = sum(h*np.exp(-((x-u)**2+(y-v)**2)/(2*w*w)) for (u,v),h in zip(q,amp))
        clean += .10 + .09*x/64
        for k, sd in enumerate(LEVELS):
            z = rng.normal(size=clean.shape)
            if family == "streaks":
                z += .5*rng.normal(size=(64,1))
                z += (rng.random(clean.shape) < .002)*6
            im = clean + sd*z
            yield dict(image_id=f"{group}-{k}", group_id=group, noise_level=str(sd),
                       family=family), im, q


