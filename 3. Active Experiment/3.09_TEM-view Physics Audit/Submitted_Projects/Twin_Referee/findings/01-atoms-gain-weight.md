# Finding: heated atoms gain weight instead of blurring, and so do coarsely sampled ones

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

## Reproduce

```python
import numpy as np
import temview_kit as tk
tem = tk.connect()

# A 2 nm crystal, heated from 293 to 1000 K. Vibration should dim these spots.
tem.set(mode="diff", specimen="sto", kV=200, thickness_nm=2, camera_length_mm=1000, holder="heat", temperature_K=293)
tem.step(40)
a = tem.acquire()
cold, k = a["pattern"], a.calibration["k_per_px_invA"]
tem.set(temperature_K=1000)
tem.step(40)
hot = tem.acquire()["pattern"]
y, x = np.mgrid[:256, :256] - 127.5
for name, g in (("110", np.sqrt(2) / 3.905), ("200", 2 / 3.905)):
    ring = abs(np.hypot(x, y) * k - g) < 0.02
    print(f"{name} spots, hot / cold = {hot[ring].sum() / cold[ring].sum():.2f}")

# The same Si/SiO2 interface at two zooms. The X-ray ratio should barely move.
tem.set(holder="room")
r = {}
for fov in (4, 20):
    tem.set(mode="eds", specimen="si", fov_nm=fov, thickness_nm=80, dose=20000)
    s = tem.acquire(steps=200)["spectrum"]                         # 10 eV per channel
    peak = lambda a, b: s[a:b].sum() - (b - a) * (s[a - 6:a].mean() + s[b:b + 6].mean()) / 2
    r[fov] = peak(43, 63) / peak(162, 186)
print(f"O/Si from X-rays, 4 nm field / 20 nm field = {r[4] / r[20]:.2f}")
tem.close()
```

Prints:

```
110 spots, hot / cold = 1.23
200 spots, hot / cold = 1.15
O/Si from X-rays, 4 nm field / 20 nm field = 1.28
```


## What should happen

Vibration spreads an atom's potential. It cannot add to it. In a crystal thin enough for single scattering, each diffraction
spot therefore fades as exp(-4 pi^2 (change in mean-square vibration) g^2) when the crystal is heated ([Peng 2005](https://pubmed.ncbi.nlm.nih.gov/16076864/),
[Gao and Peng 1999](https://pubmed.ncbi.nlm.nih.gov/10927302/)).

Four inner spot families of SrTiO3 summed, 200 kV, 293 to 1009 K, hot / cold:

| Thickness | TEM-view | Full multislice with the same vibrations (abTEM) | TEM-view with the fix |
| --- | --- | --- | --- |
| 2 nm | 1.19 | 0.91 | 0.88 |
| 3 nm | 1.18 (at 80 kV) | 0.96 | 0.88 (at 80 kV) |

**Limit of this claim.** It holds for crystals up to about 3 nm. In a thicker crystal the beams feed each other and a real spot can get
brighter or dimmer on heating. Our own first version of this check used a 15 nm crystal and was wrong to expect every spot to dim;
the multislice run showed it, and the referee now refuses to apply the law there.

The X-ray part has the same cause. The ratio of oxygen to silicon in the two fields really differs by 3 %, not by 28 %.

## How much it matters

The sign is wrong. A student who heats the specimen sees the diffraction spots brighten and learns the opposite of Debye-Waller damping.
Anyone who reads temperature from spot brightness gets cooling for heating. X-ray composition is off by 33 to 40 % in a 3 nm field and 26 to 33 % in a 5 nm
field (20 repeat audits), and right from about 10 nm up.

## What TEM-view says about it

The README promises "Debye-Waller damping in images, diffraction and CBED". Nothing says that composition depends on zoom.

## Suggested fix

`projectMaps()` in `js/physics.js` draws every atom with a fixed peak height, so a wider atom has more weight in total. Atoms get wider
when they are heated and when the pixels are coarse, because the drawn width has a floor of 0.6 to 0.7 pixels. The same function already
keeps the total when it smears a column for tilt. Scaling the peak by (reference area / drawn area) does the same for heat and for pixels.

Patch: [`fixes/01-atoms-keep-their-weight.patch`](../fixes/01-atoms-keep-their-weight.patch). With all six fixes in place, the script above prints:

```
110 spots, hot / cold = 0.91
200 spots, hot / cold = 0.85
O/Si from X-rays, 4 nm field / 20 nm field = 0.95
```
