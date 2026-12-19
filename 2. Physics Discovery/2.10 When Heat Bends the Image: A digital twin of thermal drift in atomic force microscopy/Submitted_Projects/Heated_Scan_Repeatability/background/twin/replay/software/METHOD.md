# Thermal, mechanical and imaging assumptions

## Prescribed stage, responsive mount

Use temperature **rise** in kelvins above a 20 °C room. The boundary condition u(t) is a prescribed stage temperature programme. The sample holder, supports, scanner and base each evolve with their own heat capacities. All start in equilibrium with the room. No internal power generation, radiation nonlinearity or feedback control is modeled. The illustrated rise is small enough to motivate a linear approximation, without establishing its accuracy for a real device.

For each cell i, let Cᵢ be heat capacity (J/K), gᵢⱼ a symmetric internal conductance (W/K), Sᵢ the stage contact and Vᵢ the ambient loss conductance. The balance is

    Cᵢ dθᵢ/dt = Σⱼ gᵢⱼ (θⱼ − θᵢ) + Sᵢ (u − θᵢ) − Vᵢ θᵢ.

With diagonal C and graph Laplacian G, let H = G + diag(S + V). At any nonzero vector v, vᵀHv is the sum of within-link squared jumps weighted by conductance plus Σᵢ(Sᵢ+Vᵢ)vᵢ². Each component has a connection to a boundary. The symmetric matrix C⁻¹ᐟ²HC⁻¹ᐟ² therefore has positive rates. Boundary faces with no listed link are insulating apart from the explicit stage or ambient conductances.

The [apparatus](physics.py) uses the previously developed 4 by 9 synthetic holder topology. Cells 0 through 35 are indexed by 9r+c, with row zero at the bottom. Additional nodes in order are left support, right support, scanner head and mount. The geometry does not model a specific manufacturer. The coefficients below are fixed illustrative values, with unequal support masses and contact gradients.

| Component | Capacity in J/K | Conductances in W/K |
|---|---:|---|
| Each holder cell | .1035 | Horizontal .049, vertical .1165 to nearest neighbors. Stage .012(1.35−.7c/8)(1.12−.24r/3). Ambient .001 plus .0018 on columns 0 and 8. |
| Left and right supports | .27 and 1.77 | Each has five .0046 links to the plate, .00235 to the head and .00155 to the mount. |
| Head | .655 | .0045 to the mount and .0022 to ambient, plus support links. |
| Mount | 2.075 | .0011 per linked central plate cell, .0036 to ambient, plus head and support links. |

The left support attaches at cells 1, 2, 10, 11 and 19. The right attaches at 16, 24, 25, 33 and 34. The base links at 4, 5, 12, 13, 21, 22, 30 and 31. Heat flow through the controlled stage can reverse while cooling.

### Numerical check

Diagonalize the symmetric rate matrix as QΛQᵀ, write U = C⁻¹ᐟ²Q, θ = Uz and b = UᵀS. Each independent state solves z′ = −λz + bu. For a segment u(t₀+h) = u₀+vh,

    z(t₀+h) = exp(−λh) z(t₀)
             + b [ u₀ (1−exp(−λh))/λ + v (λh−1+exp(−λh))/λ² ].

This is evaluated at every actual sample time, without framewise resampling. A small-argument Taylor series avoids cancellation of the second kernel. A distinct matrix exponential on the original temperatures, augmented with the stage level, ramp slope, cumulative stage heat and cumulative ambient loss, supplies a second computation at one-second intervals. The code checks the maximum component disagreement and

    |Σᵢ Cᵢ θᵢ(t) − Qstage(t) + Qroom(t)|,

where Qstage is heat entering from the stage and Qroom is heat exiting to ambient. The example additionally reports the image and motion errors from substituting linear interpolation between samples at .5 and .25 s. Agreement of numerical routes validates only the calculation for the chosen equations.

## What the thermometers and motion represent

The four virtual probes occupy SW, SE, NW and NE corners. The readout starts at equilibrium and updates at 1 Hz. For a probe with lag τ, the filtered value at step n is exp(−1/τ) times its previous filtered value plus (1−exp(−1/τ)) times that corner's current temperature rise. Add bias once to the output. Lags in the listed order are 1.2, 1.9, 2.6 and 3.3 s. Biases are +.04, −.05, +.03 and −.02 K. There is no random electronics noise in this reproducible illustration.

The relative translation p = (dx,dy,dz) is a sum of temperature differences times signed sensitivities, in nm/K. Write b for mean corner rise, h for head rise, m for mount rise, ℓ and r for support rises.

    p = b (3.1, −1.5, .55)
      + (b − h) (2.6, 3, −.4)
      + (ℓ − r) (15, −8, 1.2)
      + (SW − NE) (1.2, 2, .2)
      + (h − m) (.9, −.6, .2)
      + (m − b) (.4, −.8, .2).

The support difference represents tilt converted into a displacement by a mechanical lever. Each term is a small-motion approximation. Mechanics are treated as quasistatic relative to temperature evolution. Translation is common to the field at each instant. Flexural mode shapes, true piezo response and independent vertical feedback dynamics are absent. In an unknown system, the same temperatures can lead to different motions when the signed mechanical transfer changes. The model predicts from the prescribed input and fixed physics. Sensors are outputs. Reducing their number changes what can be observed but does not change this forward prediction. These curves cannot validate an inverse model or a controller on a new microscope.

## One pixel, one time

With a 1.25 s line clock and a 1.05 s forward trace, every line includes an unmeasured .20 s return. For row r and column c starting at zero in the supplied 128² raster, the pixel midpoint is

    t = 96 + 1.25 r + 1.05 (c+.5)/128 seconds.

The scan finishes at 256 s, including the last flyback. One-pixel dwell is 8.203125 ms. There is a 96 s warm-up before measurement. Neither programme uses an opening survey, pause, learned adjustment or optional reference landmark. Its 16,384 height observations and four thermometer time series form one simulation. The two schedules together represent two separate scans on the same synthetic device.

For a fixed terrain H and nominal sample site (x,y), [the imaging code](raster.py) samples by bilinear interpolation in nm.

    h(t) = H(x+dx(t), y+dy(t)) + dz(t)
    lateral = H(x+dx(t), y+dy(t)) − H(x,y)
    error = lateral + dz(t)
    mean(error²) = mean(lateral²) + mean(dz²) + 2 mean(lateral × dz).

A positive dx probes toward positive x, so a fixed feature can appear at a smaller nominal x. A positive dz adds to indicated height. No plane removal or coordinate correction is applied. The cross term can increase or cancel the apparent error. A nearly flat terrain can conceal lateral motion. No clipping, border reuse, periodic extension or invented missing pixels are allowed. No tip convolution, finite feedback bandwidth, height-sensor noise or intra-dwell averaging is included.
