"""Generate a recorded synthetic field from six independent streams."""

from common import SIDE, TILE, SURVEY_KEYS, np, sq
from scipy.ndimage import gaussian_filter, zoom
def field(random):
    # Coarse correlated domains, plus independent structure at the tile scale.
    coarse = gaussian_filter(random.normal(size=(6, 6)), .55, mode="reflect")
    coarse /= max(.05, coarse.std())
    return zoom(coarse, TILE, order=1) + .12 * random.normal(size=(SIDE, SIDE))

def physical_surface(random, drive):
    surface = np.zeros((SIDE, SIDE))
    ys, xs = np.indices((TILE, TILE), dtype=float)
    all_pixels = np.ones_like(xs, dtype=bool)
    for y in range(0, SIDE, TILE):
        for x in range(0, SIDE, TILE):
            region = np.s_[y:y + TILE, x:x + TILE]
            phase = random.uniform(0., 2 * np.pi, 3)
            angle = random.uniform(0., np.pi)
            along = xs * np.cos(angle) + ys * np.sin(angle)
            across = ys * np.cos(angle) - xs * np.sin(angle)
            wavelength = random.uniform(3.8, 7.5)
            texture = np.sin(2 * np.pi * along / wavelength + phase[0])
            texture += .57 * np.cos(2 * np.pi * across / 6.2 + phase[1])
            texture += .23 * np.sin(2 * np.pi * (along + across) / 4.8 + phase[2])
            amplitude = .059 + .043 * np.tanh(np.mean(drive[region]))
            surface[region] = texture * (amplitude / sq(texture, all_pixels))
            surface[region] += .001 * xs - .0007 * ys
    return surface

def acquisition(surface, registration, random):
    # Offsets are hidden landmark residuals in x,y. The raster is indexed by command.
    dx, dy = map(int, registration)
    y, x = np.indices(surface.shape)
    sample_x, sample_y = x + dx, y + dy
    valid = (sample_x >= 0) & (sample_x < SIDE) & (sample_y >= 0) & (sample_y < SIDE)
    height = surface[sample_y.clip(0, SIDE - 1), sample_x.clip(0, SIDE - 1)].copy()
    height += random.normal(0., .005, height.shape)
    height += random.normal(0., .002, (SIDE, 1)) + random.uniform(-.001, .001) * y
    valid &= random.random(height.shape) >= .025
    for _ in range(3):
        cy, cx = random.integers(0, SIDE, 2)
        radius = random.integers(6, 14)
        valid &= (y - cy) ** 2 + (x - cx) ** 2 >= radius ** 2
    height[~valid] = np.nan
    return height

def scene(condition, streams):
    latent, texture, instrument, geometry, trace, retrace = streams
    domain, mechanical, artifact = (field(latent) for _ in range(3))
    fraction = .55 + .22 * np.tanh(.85 * domain)
    if condition == "decoupled":
        drive = mechanical
    elif condition == "misleading":
        drive = -.9 * domain + .60 * mechanical
    else:
        drive = .83 * domain + .66 * mechanical
    surface = physical_surface(texture, drive)
    y, x = np.indices(surface.shape, dtype=float)
    if condition == "misleading":
        oxide = np.maximum(artifact + .8 * domain, 0.)
        proxy = (.12 + .09 * np.tanh(domain + artifact)) * np.sin(x / 2.6 + y / 3.7)
    else:
        oxide = .35 * np.maximum(artifact, 0.)
        proxy = .95 * gaussian_filter(surface, .75)
    proxy += .037 * artifact * np.sin(x / 3.4 - y / 4.2)
    gy, gx = np.gradient(gaussian_filter(proxy, .55))
    gx, gy = np.clip(2.0 * gx, -.34, .34), np.clip(2.0 * gy, -.34, .34)
    noise = lambda scale: instrument.normal(0., scale, surface.shape)
    cu = 1.1 * fraction + .07 * oxide + noise(.026)
    zn = .89 * (1. - fraction) + .015 * oxide + noise(.025)
    se = 1. + .22 * domain + .42 * oxide + np.hypot(gx, gy) + noise(.029)
    baseline = 1. + .1 * np.tanh(domain)
    quadrant = [baseline * (1. + sx * gx + sy * gy) + noise(.003)
                for sx, sy in ((1, -1), (-1, -1), (1, 1), (-1, 1))]
    survey_mask = instrument.random(surface.shape) >= .015
    for _ in range(2):
        cy, cx = instrument.integers(0, SIDE, 2)
        survey_mask &= (x - cx) ** 2 + (y - cy) ** 2 >= 13 ** 2

    offsets = geometry.integers(-1, 2, size=(2, 2))
    if condition == "registration_failure":
        offsets += geometry.choice((-1, 1), size=2) * geometry.integers(5, 8, size=2)
    afm = np.stack((acquisition(surface, offsets[0], trace),
                    acquisition(surface, offsets[1], retrace)))
    survey = dict(zip(SURVEY_KEYS, (cu, zn, se, *quadrant, survey_mask), strict=True))
    return survey, dict(fraction=fraction, surface=surface, afm=afm, offsets_xy=offsets)

