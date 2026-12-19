# Finding: a crystal 16 times thicker gives exactly the same dark-field signal

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

## Reproduce

```python
import temview_kit as tk
tem = tk.connect()

# Mean dark-field signal of the same crystal, 5 to 80 nm thick.
for t in (5, 10, 20, 40, 80):
    tem.set(mode="stem", specimen="sto", kV=200, fov_nm=4, detector="haadf", convergence_mrad=22, thickness_nm=t)
    print(f"{t:3d} nm: mean HAADF signal {tem.acquire()['image'].mean():.4f}")
tem.close()
```

Prints:

```
  5 nm: mean HAADF signal 0.0597
 10 nm: mean HAADF signal 0.0597
 20 nm: mean HAADF signal 0.0597
 40 nm: mean HAADF signal 0.0597
 80 nm: mean HAADF signal 0.0597
```


## What should happen

A thicker crystal scatters more electrons onto the dark-field detector. Full multislice with the twin's own detector (66 to 200 mrad) gives
1.9 % of the beam at 9 nm, 6.3 % at 41 nm and 10.8 % at 80 nm, so x3.15 from 10 to 40 nm. Experiments on SrTiO3 up to 120 nm agree closely with such
calculations ([LeBeau et al. 2008](https://pubmed.ncbi.nlm.nih.gov/18518557/)).

## How much it matters

Nobody can measure thickness, count atoms in a column or compare two images by brightness. A method that does this on a real microscope
fails here for no visible reason, and a thickness series used as training data teaches that brightness carries no information.

## What TEM-view says about it

The array is labelled "haadf signal (a.u.)", so arbitrary units are declared. That each image has its own arbitrary unit is not.

## Suggested fix

`computeSTEM()` in `js/sim.js` divides the scattering map by its own maximum before forming the image. The patch divides by one fixed number instead.
The screen scales its own contrast anyway, so the picture looks the same.

Patch: [`fixes/05-dark-field-on-one-scale.patch`](../fixes/05-dark-field-on-one-scale.patch). With all six fixes in place, the script above prints:

```
  5 nm: mean HAADF signal 0.0253
 10 nm: mean HAADF signal 0.0456
 20 nm: mean HAADF signal 0.0821
 40 nm: mean HAADF signal 0.1480
 80 nm: mean HAADF signal 0.2668
```
