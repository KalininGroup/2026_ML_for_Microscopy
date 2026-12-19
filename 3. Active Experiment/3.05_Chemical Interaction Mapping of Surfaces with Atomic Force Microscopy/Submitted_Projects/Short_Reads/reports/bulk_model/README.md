# P16 · Physical Model of the Bulk Tip Background

**English** | [中文](README_CN.md)

P9 splits the potential into a tip apex component and a bulk component B(z) that is "smooth in XY". Question for this stage: does B(z) follow the van der Waals form of a macroscopic tip? Can tip parameters be given?

## Method ([bulk_model.py](../../src/bulk_model.py))

The data are the 25.6 s scan reconstruction, separated as in P9, then the laterally averaged B(z) is taken; each of the 5 background quantiles gives one curve, used as the source of parameter uncertainty. All models are written as "subtract the value at 30 Å" (the SJ target is 0 at the far-end cutoff), with gap d = z + z₀, where z₀ is an unknown zero offset.

| Model | Form |
|---|---|
| Sphere (d ≪ R) | −A(1/d − 1/d₃₀), A = H·R/6 |
| Full Hamaker sphere–plane | −H/6·[R/d + R/(d+2R) + ln(d/(d+2R))], minus the value at d₃₀ |
| Sphere + cone | sphere + K·ln(d/d₃₀) |
| Exponential | −A(e^(−z/λ) − e^(−30/λ)) |
| Power law | −A(d^(−n) − d₃₀^(−n)) |

Each model is fitted twice: once over the full 0–30 Å range, and once using only 4–30 Å and then extrapolated to 0–4 Å to test extrapolation ability.

## Results ([models.csv](models.csv))

![models](bulk_models.png)

| Model | Number of parameters | Full-range fit RMS | RMS extrapolated to 0–4 Å | Parameters |
|---|---:|---:|---:|---|
| Sphere | 2 | 24.6 meV | 2873 meV | A ≈ 3.0×10³ meV·Å, z₀ ≈ 2.9 Å |
| Hamaker sphere | 3 | 10.3 | 157 | R falls to the lower bound of 1 Å, no physical meaning |
| Sphere + cone | 3 | 24.6 | 2873 | cone term is 0, degenerates to the sphere |
| **Exponential** | 2 | **4.1** | **25.3** | **A = 847 ± 2 meV, λ = 5.05 ± 0.01 Å** |
| Power law | 3 | 4.9 | 48.9 | n ≈ 6.3, z₀ ≈ 28 Å, effectively approaching the exponential form |

## Conclusions

- **The bulk background of this dataset does not look like the van der Waals interaction of a macroscopic tip.** The 1/d forms, sphere and cone, both fit poorly, and the free power law runs off to a near-exponential shape with n ≈ 6 and z₀ ≈ 28 Å. The best description is **B(z) ≈ −847 meV·exp(−z / 5.05 Å)**, with an error of 4 meV, only 0.5% of the −868 meV amplitude; the parameters barely change across the 5 background selections.
- Interpretation: a decay length of 5 Å indicates that the laterally smooth part comes mainly from the interaction between the nanoscale end of the tip and the substrate, not from the macroscopic tip. Another possibility is that the true long-range background had already been subtracted when the raw data were prepared. From this dataset alone, the two cannot be distinguished.
- **Quantifying the 30 Å far-end cutoff**: under the exponential model, what remains beyond 30 Å is 847·e^(−30/5.05) ≈ **2.2 meV**. That is, the absolute potential with zero set at 30 Å is overall about 2 meV too shallow. In addition, the Δf tail beyond 30 Å also affects the potential itself within 0–30 Å through the SJ integral kernel, and this term is larger (about 17 meV at Z = 0 on CoPc); see [P13](../synthetic/README.md). This agrees with the conclusion of the [far-field study](../tail/README.md) that "extrapolation beyond 30 Å significantly affects the absolute potential"; here a concrete number is given.
- Extrapolation ability is limited: when fitting only 4–30 Å, the exponential model's error at 0–4 Å is 25 meV. So the near-surface bulk background should still come directly from the P9 lateral separation, not from model extrapolation.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/prescan.py
.venv/Scripts/python.exe src/bulk_model.py
~~~
