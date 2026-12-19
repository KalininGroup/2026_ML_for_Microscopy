# Finding: the beam stops damaging graphene when you leave TEM or STEM mode

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

## Reproduce

```python
import temview_kit as tk
tem = tk.connect()

# The same 200 kV beam on the same graphene for 4 seconds; only the detector in use differs.
for mode in ("tem", "stem", "diff", "cbed", "eds", "eels", "ronch"):
    tem.set(mode="tem", specimen="gr", kV=200, fov_nm=6, dose=10000)
    tem.fresh_specimen()
    tem.set(mode=mode)
    n = tem.structure()["atoms_in_view"]
    tem.step(80)
    print(f"{mode:5} atoms lost: {n - tem.structure()['atoms_in_view']:4d} of {n}")
tem.close()
```

Prints:

```
tem   atoms lost:  214 of 2495
stem  atoms lost:  201 of 2495
diff  atoms lost:    0 of 2495
cbed  atoms lost:    0 of 2495
eds   atoms lost:    0 of 2495
eels  atoms lost:    0 of 2495
ronch atoms lost:    0 of 2495
```
Damage events are drawn at random and the twin exposes no seed, so the two counts move between runs: over five runs TEM lost 193 to 239 atoms and STEM 182 to 233. The five zeros were zero every time.

## What should happen

A 200 kV electron knocks carbon atoms out of graphene whether or not somebody is taking a picture. The number lost follows the dose
([Meyer et al. 2012](https://arxiv.org/abs/1203.2372) measured the cross-section by counting lost atoms against dose). The same beam should remove the same share in every mode.

## How much it matters

A 200 or 300 kV experiment in diffraction, EDS or EELS looks safe for graphene when it is not. An agent that plans a low-damage session on
this twin would learn to avoid imaging and then expose the specimen for as long as it likes in any other mode.

## What TEM-view says about it

The README says the beam knocks atoms out "in TEM/STEM". It does not say that the other modes leave the specimen untouched, and nothing
warns the user. UiO-66, the beam-sensitive crystal, does decay in diffraction mode.

## Suggested fix

`sputter()` in `js/sim.js` returns early unless the mode is `tem` or `stem`. The patch keeps the early return only for modes that have
their own specimen or their own dose.

Patch: [`fixes/03-damage-in-every-mode.patch`](../fixes/03-damage-in-every-mode.patch). With all six fixes in place, the script above prints:

```
tem   atoms lost:  181 of 2495
stem  atoms lost:  228 of 2495
diff  atoms lost:  234 of 2495
cbed  atoms lost:  191 of 2495
eds   atoms lost:  242 of 2495
eels  atoms lost:  187 of 2495
ronch atoms lost:  218 of 2495
```
