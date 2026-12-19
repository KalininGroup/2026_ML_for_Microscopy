> **Development note, not the submitted result.** The submitted numbers are in `README.md` and `REPORT_2PAGE.pdf`.

# Appendix: further checks

These sections test details beyond the brief. Every result in `REPORT.md` stays as it is. All numbers come from `python run_all.py`.

## A1. Two layers: interface, lattice match and strain

**How the model treats the stack.** The WSe₂ film and its substrate (MoSe₂ or graphene) share one temperature at each radius. Their heat capacities add, their absorptances add, and their sideways conductances add. The lattice does not enter the heat model directly. It enters only through these material values. Sharing one temperature means perfect thermal contact between the layers. We tested that assumption.

**Interface conductance.** Measured van der Waals interfaces give about 7–52 MW/m²K between 2D layers (MoS₂/hBN 17, graphene/hBN 52, from a Raman Joule-heating study) and about 3 MW/m²K between WSe₂ and a substrate (Easy et al.). We tried 0.5–50 MW/m²K, which also covers a poor amorphous-on-crystal contact. An amorphous film cannot spread heat sideways. So at steady state it sits above its substrate by exactly the heat flux it absorbs divided by the interface conductance. The substrate temperature does not change, because the same heat still enters it at the same place.

| Hole centre, 9.2 mW, film absorbs 5 % | 0.5 | 1 | 3 | 10 | 50 MW/m²K |
|---|---|---|---|---|---|
| Film hotter than substrate by (K) | 8–30 | 4–15 | 1–5 | 0.4–1.5 | 0.1–0.3 |

`outputs/interface_check.csv`

- **The pulse-width answer does not change.** The interface reaches its own balance in 0.03–2.5 ns, and that time is far shorter than either pulse. A small step adds nearly the same amount to the end of a 10 ms pulse and to the end of a 300 µs pulse.
- **The step matters only for a poor contact.** At realistic 2D/2D values (3 MW/m²K or more) it is at most 5 K at 9.2 mW, or 15 K for an absorbing film at 14 mW. At 0.5 MW/m²K and 14 mW it could reach 93 K. The film, which is what the movies show, would then be hotter than our numbers. Our numbers are for the substrate.
- **A crystalline film is even better coupled.** Its heat spreads sideways over 25–250 nm before crossing to the substrate, far less than the 1.25 µm hole radius.

**Lattice match.** WSe₂ (3.297 Å) on MoSe₂ (3.283 Å) is a 0.4 % mismatch, and on graphene (2.445 Å) it is 25.8 % (values from the paper). The close match is why the paper finds epitaxial alignment on MoSe₂. A 0.4 % mismatch with no twist gives a moiré period of about 77 nm, and the paper shows moiré fringes. That suggests each layer mostly keeps its own lattice, with local registry, rather than one layer being fully strained to the other. Twisted domains also give moiré fringes, so this is not proof. On graphene the interface is incommensurate and the layers can slide.

**Strain from the lattice.** If WSe₂ took the full registry strain anyway, it would be compressed by 0.42 %. Compression shifts its A exciton up. With the published uniaxial gauge (about −50 meV per % tensile, arXiv:2006.06660), that is about +21 meV. The exciton would then meet the 785 nm photon at 569 K instead of 516 K. If the biaxial gauge is about twice that, which is our assumption, the crossing would be at 622 K. So any strain moves the absorption jump in Regime II by up to about 100 K. It changes the absolute temperature, not the pulse-width answer.

**Strain from heating.** TMD layers expand by about 7.5 × 10⁻⁶ per K (measured on 1L MoS₂, Nano Lett. 2019). A hole centre 250–700 K above the cold rim wants to grow by 0.19–0.53 %, but the colder rim holds it back. That puts the hot film in compression, which can wrinkle a suspended membrane. The paper reports "wavy image contrast" after the bilayer forms at 25 mW, which then disappears over more pulses. That fits, but it is not proof. On graphene, which shrinks on heating, the two layers want to move in opposite directions. The incommensurate interface lets them slide. Thermal strain does not change heat flow much, but it shifts the exciton the same way as compression. It also moves lattice spacings by a few tenths of a percent, below what our movie FFTs can resolve, because the 40° tilt alone spans 0.22–0.28 nm.

## A2. Heterostructure optics (Fig. 6)

The main results add the layers' absorptances, and the film-stage section of the report uses our picks of 2 % and 10 % for crystalline WSe₂. This section keeps those results as they are and adds a second set built from thin-film optics (`composite.py`). Nothing above is replaced.

**What is new here:**
- **Measured optics.** Room-temperature n and k of monolayer WSe₂ and MoSe₂ from Hsu et al. ([Adv. Opt. Mater. 2019](https://doi.org/10.1002/adom.201900239)), with a second WSe₂ set from Gu et al. ([Nanoscale 2019](https://doi.org/10.1039/C9NR04270A)). The tables are public-domain copies from the refractiveindex.info database, stored in `data/optics/`.
- **Transfer-matrix optics** for the free-standing stack at 785 nm, instead of a simple sum.
- **Temperature.** Each spectrum is shifted with temperature. WSe₂ uses the Varshni fit of Arora et al.; MoSe₂ uses this challenge's CW EELS data (−5.8 meV/mW over 17 K/mW).
- **The amorphous precursor.** The paper's 5 % was measured on quartz. Quartz lowers the light field at its surface, so a free-standing film absorbs 6.1–7.5 %. On the 200 nm SiN membrane the field factor is 0.81–1.00, so the film on the web absorbs 4.9–7.5 %.

**Absorptance at 785 nm (free-standing):**

| Layer temperature | 1L WSe₂ | 1L MoSe₂ | Stack | Sum of the two |
|---|---|---|---|---|
| 295 K | 0.8 % (Gu: 1.8 %) | 3.3 % | 4.1 % | 4.1 % |
| 500 K | 6.1 % | 2.0 % | 7.8 % | 8.1 % |
| 600 K | 6.8 % | 2.0 % | 8.5 % | 8.9 % |
| 800 K | 1.4 % | 4.2 % | 5.4 % | 5.6 % |
| 1000 K | 2.2 % | 6.1 % | 7.9 % | 8.3 % |

`outputs/composite_absorption.csv`

What the optics show:
- **Our picks hold up roughly.** Cold crystalline WSe₂ absorbs 0.8–1.8 %, a little below our 2 %. Its peak is 9.7 % at 555 K, close to our 10 %.
- **Absorption is not monotonic.** WSe₂ absorbs strongly only in a window around 500–650 K, where its exciton passes the laser. MoSe₂ does the opposite at first: its exciton moves away from the laser, so it absorbs less until about 600 K. Above that its B exciton comes in and it absorbs more again.
- **Adding the layers is nearly right.** The stack absorbs 0–5 % less than the sum.
- **The metadata's MoSe₂ value is high.** The measured MoSe₂ absorbs 3.3 % at room temperature, below the 5–7 % in the starter metadata. The CW calibration absorbs this difference, so the main results do not move, but the calibration factor partly reflects it.

**Heating with the composite values (9.2 mW, plausible scenarios):**

| Case | Main result | Composite, amorphous film |
|---|---|---|
| MoSe₂, 10 ms | 541–965 K | 546–1203 K |
| MoSe₂, 300 µs | 478–737 K | 482–884 K |
| Graphene, 10 ms | 339–837 K | 344–1071 K |
| 300 µs lower than 10 ms | 15–37 % | 15–38 % |

`outputs/composite_amorphous.csv`

The low ends barely move. The high ends rise because the precursor can absorb up to 7.5 % instead of 5 %, both over the hole and on the web. The pulse-width answer is unchanged.

**Crystalline film, solved with absorption that depends on temperature.** For crystalline WSe₂ on MoSe₂, the end-of-pulse hole temperature now sets the film's absorption, and that absorption sets the temperature. The model solves both together at each power of the staircase.
- At the same power, 300 µs is always cooler than 10 ms, by 9–65 %. The spread is wide because a 10 ms pulse can carry the film through the absorption peak while a 300 µs pulse at the same power does not.
- In 12 of 288 cases (scenario and power) there is more than one solution, a lower and a higher temperature. That is the runaway suggested earlier. A film can jump from below the absorption peak to above it. Above about 650 K, absorption falls again, so the jump stops there rather than running away without limit.
- The hot films settle at 566–605 K at their lowest for 10 ms pulses from 12 mW on, right above the absorption peak. The crystalline film tends to sit near the temperature where its exciton crosses the laser.

`outputs/composite_selfconsistent.csv`

**Assumptions of this section:**
- **Spectral shape.** Each spectrum moves rigidly with temperature. Real excitons also broaden when hot, which lowers and widens the peak.
- **Extrapolation.** The WSe₂ Varshni fit is used well above the range it was measured in. The MoSe₂ shift is linear, from the CW data.
- **No electronic coupling.** Each layer keeps its own measured n and k. Interlayer excitons and screening shifts in the WSe₂/MoSe₂ stack are not included. Monochromated EELS on the stack would measure them directly.
- **Where absorption is evaluated.** It uses the hole-average temperature. The hotter centre reaches the absorption peak first.
- **Geometry and calibration.** Normal incidence. The MoSe₂ calibration is kept as fitted, and only the WSe₂ film's absorption follows temperature.

![Composite optics](outputs/fig6_composite.png)

Fig. 6. (a) Absorptance at 785 nm of free-standing monolayer WSe₂ (two measured data sets), monolayer MoSe₂ and their stack, against layer temperature, from measured room-temperature n and k with a rigid thermal shift. (b) End-of-pulse hole-average temperature of crystalline WSe₂ on MoSe₂, solved with temperature-dependent absorption, for 10 ms and 300 µs pulses. Lines are the lowest and highest solutions over the plausible scenarios. Shaded bands are the fixed 2–10 % bracket of the film-stage section.

## A3. Stage-resolved model: film state measured in the movies (Fig. 7)

The earlier sections take the film's state from picks or from the paper's regime names. Here the film state at every power step is **measured in the two movies** and fed into the heating model (`crystallinity.py`, `staged.py`). Earlier results stay as they are.

**What the paper gives, and what it does not.** The paper gives the regimes, their power windows, the Se/W ratio from EELS, and the timing: five 10 ms pulses per power step at 0.5 Hz (Fig. S5), with each change happening on the first pulse at a new power and nothing more on the next four. It gives no crystalline fraction and no time course within a step, so we measured those.

**How the film state is measured.** Each frame is cut into 3.8 nm tiles. A tile counts as crystalline when its local FFT shows a lattice spot well above the average at the same spatial frequency: an isotropic ring is amorphous, a spot is crystalline. The bands are the WSe₂/MoSe₂ in-plane spacing (0.24–0.34 nm) and, on graphene, the vertical-layer fringes (0.55–0.90 nm). The threshold comes from the frames below 6 mW, where the paper reports no change, so no tuning by eye. Break-up (Regime III) is flagged when the lattice signal drops by more than 30 % from its peak, or when the image turns two-phase (islands and bare substrate). The per-frame table is in `data/crystallinity_per_frame.csv`, so the model runs without the movies.

| Stage | Graphene (S1): movie | Graphene: paper | MoSe₂ (S2): movie | MoSe₂: paper |
|---|---|---|---|---|
| First lattice signal | 8.2 mW | Regime I from 6 mW | 10.0 mW | nanocrystals from 6 mW, 2D nanodomains at 9.2 mW |
| Plateau (continuous crystalline film) | 16.0 mW | Regime II 13.4–17.1 mW | 14.1 mW | epitaxial by 13.5 mW |
| Break-up (Regime III) | 17.4 mW (two-phase from 20.0 mW) | 17.1–20 mW | 15.2 mW (two-phase from 16.3 mW) | beyond 14 mW |

`outputs/staged_film_states.csv`

The movie stages agree with the paper's windows. The first signal comes 2–4 mW later than the paper's first nanocrystals, because nanocrystals smaller than a 3.8 nm tile show no clear spot. At the plateau, 47 % (graphene) and 40 % (MoSe₂) of the area shows resolved lattice. Crystalline areas that are off a zone axis or slightly out of focus show no spots, so these numbers are a lower bound. We carry two readings: the **measured** fraction, and the fraction **normalised** to its plateau, which treats the plateau as fully crystalline, as the paper describes it.

**The model at each power step:**
- **Film absorption.** It mixes the two phases by the measured fraction f: (1 − f) × amorphous (6.1–7.5 %, the paper's UV-Vis converted to a free film) + f × crystalline WSe₂ (from measured optics, shifted with temperature, as in A2).
- **Film conduction.** It is f × 49 W/m·K.
- **The film on the SiN web stays amorphous** (4.9–7.5 %), because the web runs far cooler than the hole.
- **Regime III steps** are bracketed between film gone (0 %) and W-rich particles (10 %).
- **Temperature and absorption are solved together.** The staircase is followed in order, keeping the solution nearest the previous step's temperature, as a real film would.

**Results at 9.2 mW (the brief's cases), plausible scenarios:**

| Case | Film state measured | Stage-resolved | Median (main model median) |
|---|---|---|---|
| Graphene, 10 ms | 14–29 % crystalline | 336–1062 K | 461 K (440 K) |
| MoSe₂, 10 ms | 2–5 % crystalline | 563–1220 K | 697 K (659 K) |
| MoSe₂, 300 µs | same film | 491–896 K | 607 K (574 K) |
| 300 µs lower than 10 ms | | 14–38 % | |

`outputs/staged_summary.csv`

What the stage-resolved model shows:
- **At 9.2 mW the MoSe₂ film is still almost amorphous**, and the graphene film is partly crystalline. So for the brief's MoSe₂ cases the simple layered picture holds, and the medians move by only 20–40 K from the main model.
- **Most of the width of each range is thermal, not the film stage.** Holding the thermal scenario fixed, the stage inputs alone move the 9.2 mW result by 42 K (graphene), 84 K (MoSe₂, 10 ms) and 56 K (MoSe₂, 300 µs), as medians over scenarios. The wide ranges come from the heat-flow uncertainty: beam size, conductivities and calibration.
- **The pulse-width answer holds at every step.** 300 µs is cooler by 14–38 % at 9.2 mW and by 9–52 % across the whole staircase.
- **Crystallization can cool the film.** Once MoSe₂ reaches its plateau at 14.1 mW, the coolest 300 µs cases drop. Cold crystalline WSe₂ absorbs under 1 % at 785 nm, less than the amorphous film. It only absorbs strongly when hot enough to bring its exciton onto the laser.
- **The staircase keeps the film on its lower branch.** On graphene, up to 36 of the combinations at one step have two possible temperatures. Climbing the staircase step by step, the film never jumps: it follows the lower one. A single high-power pulse, as in Fig. S4, starts from the amorphous state and could land on the upper branch. This is one physical reason why a staircase and a single pulse can end differently.

**Assumptions left in this model:**
- **The thermal ensemble and calibration** are those of the main model (beam, conductivities, the fitted factor).
- **Linear mixing.** Absorption and conduction mix linearly with the measured fraction. At low f a percolation picture would give less conduction.
- **Crystalline optics.** As in A2: rigid spectral shift, no electronic coupling between layers, absorption at the hole-average temperature.
- **The web film stays amorphous.**
- **The 300 µs runs reuse the film states measured with 10 ms pulses.** A real 300 µs staircase would crystallize at its own powers.
- **Regime III** is still a bracket, because particle coverage and absorption were not measured.

![Stage-resolved model](outputs/fig7_staged.png)

Fig. 7. (a) Lattice-resolved area against power in the graphene (S1) and MoSe₂ (S2) movies, after subtracting the below-6 mW baseline. Dotted lines mark where Regime III starts in each movie. (b, c) End-of-pulse hole-average temperature of the stage-resolved model over the plausible scenarios (shaded), against the main fixed-absorption model (dashed: lowest and highest scenario). Hatched: Regime III bracket. Movies © the authors, CC BY-NC 4.0.

## A4. Smaller review questions

Each was run through the same calibrated model (`extra_checks.py`, `outputs/extra_checks.csv`).

| Question | What the model says | Changes the pulse-width answer? |
|---|---|---|
| Crystallization releases heat. | Latent heat of the film over the hole (50–200 J/g, our bracket) is at most 1 × 10⁻⁵ of the energy absorbed in a 10 ms pulse and 3 × 10⁻⁴ of a 300 µs pulse. Only if the whole film crystallized within about 50 ns would it give a short spike, 120–480 K for about 55 ns. | No. |
| W particles and islands on graphene. | At 17.1 mW (damage onset) the hole runs at 323–1508 K across film states. Islands enter as coverage times particle absorption; half-covered islands absorbing 10 % act like the as-deposited film. On graphene the web supplies most of the heat, so the film state matters less than on MoSe₂. | No. |
| Why a power staircase? | No heat carries over. Two seconds after a 10 ms pulse the rise left is about 10⁻¹⁹ K. The memory is structural: each step changes the film, and the next step heats that new film (Fig. 5). | No. |
| Se loss makes the film lighter. | Cutting the film heat capacity by 44 % (Se/W 4.2 to 1.9) changes the end temperature only for pulses under about 1 µs (370 to 380 K at 30 ns). At 300 µs and 10 ms nothing changes. Its effect on absorption is covered by the film stages. | No. |
| Metastable phases on cooling. | The hole drops 106 K in the first 100 ns and 404 K in the first ms after a 10 ms pulse. That fast quench can freeze intermediate phases, which fits the stepwise intermediates the paper sees. | No. |
| Lattice match and wetting. | See A1. Lattice match acts through interface contact and strain. Wetting acts through coverage, which changes absorption and sideways conduction. | No. |
