# Finding: knock-on damage rises 2.4 to 2.9 times from 200 to 300 kV; the cross-section rises 1.13 times

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

## Reproduce

```python
import numpy as np
import temview_kit as tk
tem = tk.connect()

# Short exposures of fresh graphene, repeated, so that few atoms have already lost a neighbour.
rate = {}
for kV in (200, 300):
    lost = seen = 0
    for _ in range(24):
        tem.set(mode="tem", specimen="gr", kV=kV, fov_nm=8, dose=20000)
        tem.fresh_specimen()
        n = tem.structure()["atoms_in_view"]
        tem.step(4)
        lost += n - tem.structure()["atoms_in_view"]
        seen += n
    rate[kV] = -np.log(1 - lost / seen)
    print(f"{kV} kV: {lost} of {seen} atoms lost")
print(f"damage rate, 300 kV / 200 kV = {rate[300] / rate[200]:.2f}   (McKinley-Feshbach cross-sections: 16.4 / 14.5 barn = 1.13)")
tem.close()
```

Prints:

```
200 kV: 724 of 113280 atoms lost
300 kV: 1802 of 113280 atoms lost
damage rate, 300 kV / 200 kV = 2.50   (McKinley-Feshbach cross-sections: 16.4 / 14.5 barn = 1.13)
```
Damage events are drawn at random and the twin exposes no seed, so the ratio moves between runs: over five runs it ran from 2.46 to 2.77, and over the 40 experiments of 20 repeat audits from 2.38 to 2.90, against 1.13 from the cross-sections.

## What should happen

Well above the threshold the knock-on cross-section flattens out. The McKinley-Feshbach formula with the displacement threshold of graphene
(21.14 eV, [Susi et al. 2016](https://pubmed.ncbi.nlm.nih.gov/27721420/)) gives 14.5 barn at 200 kV and 16.4 barn at 300 kV, a factor of 1.13.

## How much it matters

It exaggerates the penalty of working at 300 kV by a factor of about 2.2. Someone who uses the twin to choose a voltage for a light material
would rule out 300 kV for the wrong reason. The threshold itself is right: at 80 kV the sheet survives.

## What TEM-view says about it

A comment in the code says the rate is scaled so that graphene loses about one atom per second at 200 kV. The absolute rate is therefore a declared
choice. The dependence on voltage is not described as approximate.

## Suggested fix

`sputter()` in `js/sim.js` uses ((kV - 86) / 114)^1.5, which keeps climbing. The patch uses the McKinley-Feshbach cross-section, scaled to the same rate at
200 kV. Atoms at edges keep the original formula, which is why the repaired ratio is a little above 1.13.

Patch: [`fixes/06-damage-follows-the-cross-section.patch`](../fixes/06-damage-follows-the-cross-section.patch). With all six fixes in place, the script above prints:

```
200 kV: 685 of 113280 atoms lost
300 kV: 889 of 113280 atoms lost
damage rate, 300 kV / 200 kV = 1.30   (McKinley-Feshbach cross-sections: 16.4 / 14.5 barn = 1.13)
```
