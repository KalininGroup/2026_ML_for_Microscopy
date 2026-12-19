# Literature-Grounded Decision Log (Valency MCP)

Each entry links a scientific question to the cited paper, relevant passage, applicable experimental conditions, and the concrete code or test decision changed.

## 1. Room-temperature lateral thermal conductivity and interfacial thermal conductance of monolayer MoSe2
- **Citation:** Zhang, X. et al., ACS Appl. Mater. Interfaces 7, 25923-25929 (2015) / arXiv:1509.07100 (https://doi.org/10.1021/acsami.5b08580)
- **Applicable Conditions:** Suspended and supported 1L CVD/exfoliated MoSe2, refined optothermal Raman, 300 K
- **Evidence Passage:** > For 1L MoS2 and MoSe2, the room-temperature thermal conductivities are 84 +/- 17 and 59 +/- 18 W/(m*K), respectively... Crucially, the interfacial thermal conductance is found to be of order 0.1-1 MW/m^2K.
- **Decision Changed:** Set MaterialParams.k_mose2_300=59.0 W/(m*K) (uncertainty +/-18) and g_int_mose2=0.5 MW/(m^2*K) (range 0.1-1.0 MW/m^2K) for rim contact resistance in src/mic3/thermal.py.
- **Recorded:** `2026-12-15T19:23:24.791478+00:00`

## 2. Thermal conductivity and interfacial conductance of CVD monolayer graphene (suspended vs supported)
- **Citation:** Cai, W. et al., Nano Lett. 10, 1645-1651 (2010) (https://doi.org/10.1021/nl9041966)
- **Applicable Conditions:** CVD monolayer graphene suspended over holes and supported on substrate, micro-Raman laser heating
- **Evidence Passage:** > We obtain room-temperature thermal conductivity and interface conductance of (370 +650/-320) W/m K and (28 +16/-9.2) MW/m^2 K for the supported graphene. Suspended graphene exceeds 2500 W/m K near 350 K and becomes 1400 W/m K at 500 K.
- **Decision Changed:** Set MaterialParams.g_int_graphene=28.0 MW/(m^2*K) and grounded supported/coated graphene conductivity prior around 300-450 W/(m*K) in src/mic3/thermal.py.
- **Recorded:** `2026-12-15T19:23:24.791672+00:00`

## 3. Suppression of graphene thermal conductivity by amorphous contact damping flexural ZA phonons
- **Citation:** Koniakhin, S. et al., Phys. Rev. B 95, 045418 (2017) / arXiv:1608.08856; Sadeghi, Jo & Shi, PNAS 110, 16321 (2013) (https://doi.org/10.1103/PhysRevB.95.045418)
- **Applicable Conditions:** Monolayer graphene in contact with amorphous film/substrate (analogous to amorphous PLD WSe_x precursor on graphene)
- **Evidence Passage:** > Interaction with an amorphous substrate drastically reduces phonon lifetime and completely suppresses the contribution of ZA phonons to heat conductivity, reducing total thermal conductivity by several times.
- **Decision Changed:** Used ZA-damped graphene conductivity k_graphene_susp_300=450 W/(m*K) (prior 250-800 W/mK) rather than pristine bare-graphene ~2500 W/mK when coated with amorphous WSe_x.
- **Recorded:** `2026-12-15T19:23:24.791757+00:00`

## 4. In-plane thermal conductivity and temperature dependence of suspended amorphous/low-stress SiNx membranes
- **Citation:** Ftouni, H. et al., Phys. Rev. B 92, 125439 (2015) / arXiv:1506.01838; Sikora, A. et al., Rev. Sci. Instrum. 83, 054902 (2012) (https://doi.org/10.1103/PhysRevB.92.125439)
- **Applicable Conditions:** Suspended LPCVD SiN membranes, 10-300 K, 3-omega Volklein method (comparable to 200 nm holey SiNx TEM grid)
- **Evidence Passage:** > Suspended low-stress silicon nitride membranes (50-400 nm) exhibit glass-like, stress-independent thermal conductivity (~2-5 W/(m*K) at 300 K) that increases monotonically with temperature.
- **Decision Changed:** Set MaterialParams.k_sinx_300=3.5 W/(m*K) (prior 2.5-10 W/mK) with glass-like T^0.35 scaling and Maxwell-Eucken porosity factor in src/mic3/thermal.py.
- **Recorded:** `2026-12-15T19:23:24.791821+00:00`

## 5. Which O'Donnell-Chen parameters convert the monolayer MoSe2 exciton-A shift (Liu et al. Figure S10 EELS) to temperature?
- **Citation:** Tongay, S. et al., Nano Lett. 12, 5576-5580 (2012); relation from O'Donnell, K. P. & Chen, X., Appl. Phys. Lett. 58, 2924 (1991); adoption by Liu et al. confirmed in C. Liu, PhD dissertation, Univ. of Tennessee, Sec. 2.5.2 (https://doi.org/10.1021/nl302584w)
- **Applicable Conditions:** Single-layer MoSe2 photoluminescence vs temperature (Tongay); bare suspended 1L MoSe2 low-loss EELS on a 77 K cryo holder in a Zeiss Libra 200MC (Liu)
- **Evidence Passage:** > We find that this model fits the temperature dependence of the bandgap well as shown in Figure 3f with Eg0 = 1.64 eV, S = 1.93, and <hw> = 11.6 meV (93 cm-1). [Liu dissertation: 'The values of these parameter adopted from Tongay et al. were fitted into the linear plot of peak position vs. temperature.']
- **Decision Changed:** invert_eels_exciton_a uses S = 1.93 and <hw> = 11.6 meV (same as Liu et al.). Corrected the earlier attribution to Ross et al., Nat. Commun. 4, 1474 (2013), which reports S = 1.96 and <hw> = 15 meV for X0.
- **Recorded:** `2026-12-17T17:06:49.141849+00:00`

## 6. Is the reported 5.2 x 3.7 um laser spot the footprint on the tilted specimen?
- **Citation:** Wu, Y., Liu, C. et al., Microsc. Microanal. 24, 647-656 (2018); C. Liu, PhD dissertation, Univ. of Tennessee, Ch. 5 (https://doi.org/10.1017/S1431927618015465)
- **Applicable Conditions:** Waviks 785 nm fiber laser delivery system on a Zeiss Libra 200MC (S)TEM; sample tilted ~45 deg (Wu 2018) or 40 deg (Liu 2021)
- **Evidence Passage:** > wx and wy were experimentally determined to be 3.7 and 5.2 um ... The temperature map exhibits the elliptical irradiation profile on the sample surface caused by the ~45 deg sample tilt with respect to the incident laser beam. [Liu dissertation: 'the unpolarized 3.7 um radius Gaussian laser spot (at 1/e2 irradiance measured at normal incidence and thus slightly elongated due to the tilt)'.]
- **Decision Changed:** Treat 5.2 and 3.7 um as 1/e2 irradiance radii in the specimen plane (tilt already included), as thermal.py does. 3.7/cos(45 deg) = 5.2 um; at 40 deg the long axis would be 4.8 um.
- **Recorded:** `2026-12-17T17:06:49.141993+00:00`
