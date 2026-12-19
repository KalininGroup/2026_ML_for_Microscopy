# Literature review: thermal drift in AFM and a digital twin to model it

*Microscopy Hackathon 3, challenge 2.10: "When Heat Bends the Image: A digital twin of thermal drift in atomic force microscopy".*

Scope: where thermal drift in scanning probe microscopy (SPM) comes from and how large it is; how drift is corrected from image data; physical (grey-box) models of thermal expansion and relaxation; AFM/SPM simulators and digital twins; uncertainty-aware calibration; and LLM/ML-driven decision making in microscopy.

Every entry below came up in a web search during this review. A DOI link is given wherever the DOI was confirmed in a search result. Where no DOI could be confirmed, the entry links to the publisher, repository, arXiv or PDF URL that was found, and it says so. Items requested in the brief that could **not** be verified are listed at the end of the relevant section, not invented.

---

## 1. Thermal drift in SPM/AFM: sources, magnitudes, time constants

**Balcon, M., Marinello, F., Savio, E., Carmignato, S. (2010).** *Thermal Drift Study on SPMs.* Proc. euspen Int. Conf., Delft. [link](https://www.euspen.eu/knowledge-base/ICE10159.pdf). Open-loop AFM watched with an IR thermocamera. After switch-on the scanner warms by about **5 °C**, and the temperature levels off after about **2 h**. Horizontal and vertical drift are **linear in the temperature rise** (R² > 0.9 for every scan setting). This is direct evidence for a drift model of the form "amplitude (nm/K) × temperature state".

**Marinello, F., Balcon, M., Schiavuta, P., Carmignato, S., Savio, E. (2011).** *Thermal drift study on different commercial scanning probe microscopes during the initial warming-up phase.* Meas. Sci. Technol. 22, 094016. [link](https://doi.org/10.1088/0957-0233/22/9/094016). Compares horizontal and vertical warm-up drift on **six commercial SPMs** under controlled conditions and links the drift trends to instrument architecture and materials. It shows that drift amplitudes and time constants depend on the instrument.

**Broekmaat, J., Brinkman, A., Blank, D. H. A., Rijnders, G. (2008).** *High temperature surface imaging using atomic force microscopy.* Appl. Phys. Lett. 92, 043102. [link](https://doi.org/10.1063/1.2836943). A heated-stage AFM with a small thermal mass, imaging up to 750 °C. The sample heater settles in **< 1 min**, but lateral drift starts at **~50 nm/min** and falls to **~7 nm/min** ("comparable to room-temperature drift") only after a **24 h** thermal stabilization. The cantilever needed about **30 min** to stabilize at each heater set point. This is the clearest published example of the fast-heater / slow-structure separation of time scales that our RC network reproduces.

**Ruiter, A. et al. (Bruker), US patent 9,116,168 (2015).** *Low drift scanning probe microscope.* [link](https://patents.google.com/patent/US9116168). Gives practical numbers. In an aluminium-bridge AFM a **~1.5 °C** change caused **~20 nm (y) and ~10 nm (x)** of drift. Without compensation, a tip 5 cm from the bridge centre would move roughly **1 µm/°C**. Active heater control of the bridge and Z-stage brings this below **1 nm per 1 °C**. It also notes that drift is largest at the start of heating and that stabilization has to be repeated after each power cycle.

**Mordue, C. W., Weaver, J. M. R., Dobson, P. (2023).** *Thermal induced deflection in atomic force microscopy cantilevers: analysis and solution.* Meas. Sci. Technol. 34, 125013. [link](https://doi.org/10.1088/1361-6501/acf061). Bimaterial (coated) cantilevers bend with temperature. The measured thermal deflection varies by up to **250 %** depending on where the laser spot sits, and in-contact topography artefacts reach **600 nm for a 2 K change**. Placing the spot at about 55–60 % of the lever length cuts these artefacts by up to 97 %. This makes the cantilever a separate Z-drift channel with a fast time constant.

**Mordue, C. (2022).** *PhD thesis, University of Glasgow* (thermal deflection of AFM cantilevers). [link](https://theses.gla.ac.uk/83293/1/2022MordueChrisPhD.pdf). Models out-of-contact tip deflection of up to **166 nm/K**. Gold-coated contact levers show tens of nm for 2 K once the design is optimized, against hundreds of nm without changes. One cited titanium-frame AFM reached **< 5 nm/h** with temperature stabilization.

**Rahe, P., Schütte, J., Schniederberend, W., Reichling, M., Abe, M., Sugimoto, Y., Kühnle, A. (2011).** *Flexible drift-compensation system for precise 3D force mapping in severe drift environments.* Rev. Sci. Instrum. 82, 063704. [link](https://doi.org/10.1063/1.3600453). Room-temperature nc-AFM 3D force mapping, with atom tracking used to correct large nonlinear drift over hours.

**SPECS/Nanonis application note.** *Drift-corrected 3D dynamic force spectroscopy at room temperature (Basel).* [link](https://www.specs-group.com/fileadmin/user_upload/products/application-notes/nanonis/AN-3DSpectra-RT-Basel.pdf). Reports maximum excursions of **5.1 nm (X), 4.3 nm (Y) and 48 nm (Z) over 23 h** in a stabilized room-temperature setup. Z drift is about 10× the lateral drift here, which is useful for setting the anisotropy of the drift amplitudes.

**Mandelli, L., Dankwart, C., Napoli, C. (2026).** *Ensemble modeling of nanoscale thermal drift in high-precision linear axes for photonic integrated circuit testing.* Eng. Appl. Artif. Intell. 163, 112905. [link](https://doi.org/10.1016/j.engappai.2025.112905). Not an AFM, but a nanopositioning analogue. Drift is driven by temperature gradients (an ARX model with temperature as exogenous input) and splits into transient and quasi-static parts. Reported drift falls from **23 to 8.7 nm/min RMSE under ±1 °C ambient**. This figure comes from an abstract-level snippet.

---

## 2. Drift correction from image data

### 2.1 Linear drift from image pairs (up/down, trace/retrace, counter-scanning)

**Rahe, P., Bechstein, R., Kühnle, A. (2010).** *Vertical and lateral drift corrections of scanning probe microscopy images.* J. Vac. Sci. Technol. B 28, C4E31. [link](https://doi.org/10.1116/1.3360909). A ready-to-use derivation of lateral and vertical correction under a **linear (constant-velocity) drift model**, using up/down image pairs and autocorrelation. This is the natural classical baseline for our project.

**Lapshin, R. V. (2007).** *Automatic drift elimination in probe microscope images based on techniques of counter-scanning and topography feature recognition.* Meas. Sci. Technol. 18, 907–927. [link](https://doi.org/10.1088/0957-0233/18/3/046). Uses counter-scanned (direct/reverse) image pairs plus one recognized feature to remove linear drift distortion. It assumes the drift velocity changes slowly.

**Lapshin, R. V. (2004).** *Feature-oriented scanning methodology for probe microscopy and nanotechnology.* Nanotechnology 15, 1135–1151. [link](https://www.ntmdt-si.com/data/media/files/publications/2004/07.01_rostislav_v_lapshin._english.pdf) (full text hosted by NT-MDT). The probe is moved relative to surface features rather than in absolute scanner coordinates, which cancels lateral drift during long measurements.

**Lapshin, R. V. (2016).** *Drift-insensitive distributed calibration of probe microscope scanner in nanometer range: Virtual mode.* Appl. Surf. Sci. 378, 530–539. [link](https://doi.org/10.1016/j.apsusc.2016.03.201) ([arXiv](https://arxiv.org/abs/1501.05726)). Runs scanner calibration on a recorded raster image and estimates drift and creep velocities. It is close to the idea of a virtual instrument.

**Dickbreder, T., et al. (2023).** *unDrift: A versatile software for fast offline SPM image drift correction.* Beilstein J. Nanotechnol. 14, 1225–1237. [link](https://www.beilstein-journals.org/bjnano/articles/14/101). Free GPL software with three algorithms that estimate drift velocity from **two consecutive (up/down) images**. One algorithm works on periodic structures without stationary features, and the tool handles sessions of hundreds of images. It is a strong practical baseline.

**Sequeira, I., et al. (2024).** *Manipulating moirés by controlling heterostrain in van der Waals devices.* arXiv:2409.07427. [link](https://arxiv.org/pdf/2409.07427). An application paper whose methods (according to search snippets of the PDF) record each AFM image with forward and reversed slow-scan directions and solve for a constant drift velocity (~0.08 nm/s in y). It shows the up/down-pair method as used in routine practice.

### 2.2 Nonlinear drift: orthogonal scans, rescanned strips, reference scans, non-raster paths

**Ophus, C., Ciston, J., Nelson, C. T. (2016).** *Correcting nonlinear drift distortion of scanning probe and scanning transmission electron microscopies from image pairs with orthogonal scan directions.* Ultramicroscopy 162, 1–9. [link](https://doi.org/10.1016/j.ultramic.2015.12.002) ([arXiv](https://arxiv.org/abs/1507.00320), [MATLAB code](https://uk.mathworks.com/matlabcentral/fileexchange/51941-nonlinear-drift-correction-from-scanning-probe-microscopy-spm-orthogonal-image-pairs)). Corrects linear and nonlinear drift line by line, by aligning scan-line origins between two images whose fast axes are 90° apart. The reference method for nonlinear drift.

**Salmons, B. S., Katz, D. R., Trawick, M. L. (2010).** *Correction of distortion due to thermal drift in scanning probe microscopy.* Ultramicroscopy 110(4), 339–349. DOI not confirmed in search. [link to the earlier APS abstract describing the method](https://archive.aps.org/mar/2007/r1/128). Each image is followed by a quick rescan of a narrow strip with the fast and slow axes swapped. Drift is modelled as a **low-order polynomial in time** whose coefficients come from registering the strip.

**Kizu, R., Misumi, I., Hirai, A., Gonda, S. (2020).** *A reference-scan-based method for correcting the nonlinear drift of atomic force microscopy at sub-nanometer precision.* Meas. Sci. Technol. 31, 054009. [link](https://doi.org/10.1088/1361-6501/ab6b50). Metrological AFM (AIST/NMIJ). Fast reference scans along the slow axis track drift during the main scan, giving sub-nm correction.

**Meyer, T. R., Ziegler, D., Brune, C., Chen, A., Farnham, R., Huynh, N., Chang, J.-M., Bertozzi, A. L., Ashby, P. D. (2014).** *Height drift correction in non-raster atomic force microscopy.* Ultramicroscopy. [link](https://escholarship.org/uc/item/8q96w4rm) ([PubMed](https://www.pubmed.gov/24295799/)). Self-intersecting (spiral) scan paths: height differences at crossings recover a continuous Z-drift function. A few crossings are enough.

**Yothers, M. P., Browder, A. E., Bumm, L. A. (2017).** *Real-space post-processing correction of thermal drift and piezoelectric actuator nonlinearities in scanning tunneling microscope images.* Rev. Sci. Instrum. 88, 013708. [link](https://doi.org/10.1063/1.4974271). A combined drift/hysteresis/creep transform fitted in real space on lattice images.

### 2.3 Lattice/Fourier-based and registration methods

**Le Ster, M., Pawłowski, S., Lutsyk, I., Kowalczyk, P. J. (2024).** *Fourier transform-based post-processing drift compensation and calibration method for scanning probe microscopy.* Ultramicroscopy 263, 113984. [link](https://arxiv.org/abs/2311.05345) (arXiv preprint; journal DOI not confirmed in search). Corrects linear drift in a single atomically resolved image by restoring the known reciprocal lattice. Needs periodic structure.

**Lawler, M. J., Fujita, K., Lee, J., et al. (2010).** *Intra-unit-cell electronic nematicity of the high-Tc copper-oxide pseudogap states.* Nature 466, 347–351. [link](https://doi.org/10.1038/nature09169). Origin of the "Lawler–Fujita" algorithm, widely used in STM to map a slowly distorted lattice onto an ideal one (removes creep and drift).

**Guizar-Sicairos, M., Thurman, S. T., Fienup, J. R. (2008).** *Efficient subpixel image registration algorithms.* Opt. Lett. 33, 156–158. [link](https://doi.org/10.1364/OL.33.000156). Upsampled-DFT phase correlation (the algorithm behind `skimage.registration.phase_cross_correlation`). Our choice for estimating frame-to-frame shifts.

**Yang, Q., Jagannathan, S., Bohannan, E. W. (2008).** *Automatic drift compensation using phase correlation method for nanomanipulation.* IEEE Trans. Nanotechnol. [link](https://scholarsmine.mst.edu/faculty_work/812). Block-wise phase correlation with **one-step-ahead drift prediction**, used for AFM nanomanipulation. A direct precedent for forecasting drift.

### 2.4 Real-time / feedforward compensation and atom tracking

**Mokaberi, B., Requicha, A. A. G. (2006).** *Drift compensation for automatic nanomanipulation with scanning probe microscopes.* IEEE Trans. Autom. Sci. Eng. 3(3), 199–207. [link](https://sites.usc.edu/requicha/files/2019/06/14.pdf). **Kalman-filter** drift estimation from landmark tracking, applied online. It notes that drift velocity is not constant, so a filter is needed rather than a fixed-velocity correction. This is the canonical "Kalman for AFM drift" reference.

**Abe, M., Sugimoto, Y., Custance, O., Morita, S. (2005).** *Room-temperature reproducible spatial force spectroscopy using atom-tracking technique.* Appl. Phys. Lett. 87, 173503. [link](https://www.phantomsnet.net/files/abstracts/TNT2005/TNT05_Abe.pdf) (related TNT2005 conference abstract; the APL DOI was not confirmed in search). Atom tracking measures a thermal drift velocity that stays roughly constant over a period, and feeds it forward to make room-temperature force spectroscopy reproducible.

**Sullivan, N. J., Valdés, J. J., Bevan, K. H., Grutter, P. (2025).** *afspm: A Framework for Manufacturer-Agnostic Automation in Scanning Probe Microscopy.* arXiv:2509.00113. [link](https://arxiv.org/abs/2509.00113). Open automation framework, validated on two instruments with a **thermal drift correction experiment**. Relevant architecture for an agent that decides when to scan.

**Zhang et al.** *Correlation steered scanning with spiral scanning path for AFM to correct image distortion with real-time compensation.* J. Microsc. [link](https://doi.org/10.1111/jmi.13422) (DOI as listed in the challenge brief; not found by our web search, see Section 8).

### 2.5 STEM analogues

**Sang, X., LeBeau, J. M. (2014).** *Revolving scanning transmission electron microscopy: correcting sample drift distortion without prior knowledge.* Ultramicroscopy 138, 28–35. [link](https://doi.org/10.1016/j.ultramic.2013.12.004). Rotates the scan between fast frames to fit a linear drift model, then inverts it with an affine transform.

**Jones, L., Nellist, P. D. (2013).** *Identifying and correcting scan noise and drift in the scanning transmission electron microscope.* Microsc. Microanal. [link](https://cambridge.org/core/journals/microscopy-and-microanalysis/article/abs/identifying-and-correcting-scan-noise-and-drift-in-the-scanning-transmission-electron-microscope/AB735AC52A7644B4B7BE82E3EF8308DA). Single-image correction of linear and some nonlinear distortion, using prior structural knowledge.

**Mosse, M., Peters, J. J. P., Moynihan, E., Gott, J. A., Sanchez, A. M., Conroy, M., Jones, L. (2026).** *Predictive drift compensation of multi-frame STEM via live scan modification.* Ultramicroscopy 285, 114416. Citation found in the reference list of [arXiv:2608.03344](https://arxiv.org/pdf/2608.03344); the full text was not reviewed. Conceptually the closest STEM precedent for **predicting drift and changing the scan live**, which is what our forecasting plus agent does.

**Degenhardt et al. (2022).** *Correction method for 3D non-linear drift distortions in atomic force microscopy raster measurements.* Meas. Sci. Technol. [link](https://doi.org/10.1088/1361-6501/ac9992) (DOI as listed in the challenge brief; our web search did not surface it, see Section 8). Registers two overlapping maps with orthogonal fast axes to recover non-linear drift in X, Y and Z.

---

## 3. Physical models of thermal expansion and relaxation

### 3.1 Lumped / grey-box thermal networks and identification

**Lumped-capacitance (RC) model, general reference.** [Cornell course notes](https://kircher.mae.cornell.edu/lc.pdf); [COMSOL thermal capacitor theory](https://doc.comsol.com/6.3/doc/com.comsol.help.heat/heat_ug_theory.07.045.html). A body with Biot number Bi < 0.1 can be treated as a single node. Its time constant is τ = R·C = ρVc/(hA), and its step response is a single exponential. A chain of N nodes gives a sum of N exponential modes, which justifies our reduced "sum of exponentials" model.

**Bacher, P., Madsen, H. (2011).** *Identifying suitable models for the heat dynamics of buildings.* Energy Build. 43, 1511–1522. [link](https://doi.org/10.1016/j.enbuild.2011.02.005) ([PDF](https://02417.compute.dtu.dk/material/week13/article-grey-box-models.pdf)). A forward-selection procedure for **stochastic RC grey-box models** of increasing order, with likelihood-ratio tests. It is a template for choosing how many thermal modes the AFM model needs.

**Juhl, R., Møller, J. K., Madsen, H. (2016).** *ctsmr – Continuous Time Stochastic Modeling in R.* arXiv:1606.00242. [link](https://arxiv.org/abs/1606.00242). Maximum-likelihood estimation of SDE grey-box models with (extended) Kalman filtering. It provides the state-space form we would use for online drift estimation.

### 3.2 Machine-tool thermal error compensation (closest engineering analogue)

**Bryan, J. (1990).** *International status of thermal error research.* CIRP Annals 39(2), 645–656. [link](https://doi.org/10.1016/S0007-8506(07)63001-7). Classic keynote on thermal errors in precision machines (heat sources → temperature field → deformation → error).

**Mayr, J., Jedrzejewski, J., Uhlmann, E., et al. (2012).** *Thermal issues in machine tools.* CIRP Annals 61(2), 771–791. [link](https://doi.org/10.1016/j.cirp.2012.05.008). Keynote review covering temperature and displacement measurement, FE / grey-box / phenomenological models and NC compensation. It notes that **two or more time constants** often need more than a first-order lag.

**Gebhardt, M., Schneeberger, J., Weikert, S., Knapp, W., Wegener, K. (2014).** *Thermally caused location errors of rotary axes of 5-axis machine tools.* Int. J. Autom. Technol. 8(4), 511–522. [link](https://www.jstage.jst.go.jp/article/ijat/8/4/8_511/_article/-char/en). Phenomenological (exponential-response) models of thermal error as a function of thermal load, for online compensation. *Note:* the "high-precision grey-box model … CIRP Annals 2014" paper by Gebhardt et al. named in the brief could not be confirmed in search. A related grey-box chapter on environmental thermal errors (peak-to-peak 4.0 → 2.2 µm) is [here](https://link.springer.com/chapter/10.1007/978-3-032-01194-7_11).

**Mareš, M., Horejš, O., Havlík, L. (2020).** *Thermal error compensation of a 5-axis machine tool using indigenous temperature sensors and CNC integrated Python code validated with a machined test piece.* Precis. Eng. 66, 21–30. [link](https://doi.org/10.1016/j.precisioneng.2020.06.010). **Transfer-function (sum of first-order dynamics) models** driven by machine temperature sensors, running in real time in Python inside the CNC and compared with multiple linear regression. The closest methodological analogue to our "sensor temperatures → drift" model.

**Li, Y., Yu, M., Bai, Y., Hou, Z., Wu, W. (2021).** *A review of thermal error modeling methods for machine tools.* Appl. Sci. 11(11), 5216. [link](https://www.mdpi.com/2076-3417/11/11/5216). Survey of a decade of empirical, physics-based and ML thermal-error models.

**Modal identification method (MIM) for reduced thermal models.** [HAL record: model reduction and function decomposition for identifying boundary conditions of linear thermal systems](https://hal.archives-ouvertes.fr/hal-00131189). Girault, Petit and Videcoq's MIM builds low-order modal state-space models of heat conduction, each mode with its own time constant, and these models solve inverse problems far faster than full FE. *Note:* the brief also cites Bouderbala et al. (2016), MIM + model predictive control for an ultra-high-precision metrology system: [link](https://doi.org/10.1016/j.applthermaleng.2016.05.085) (DOI from the brief, not independently verified).

### 3.3 Thermal expansion coefficients of AFM materials

**PI Ceramic.** *Piezo Ceramics Material Data.* [link](https://www.pi-usa.us/fileadmin/user_upload/pi_us/files/technotes_whitepapers/Piezo_Ceramics_Material_Data.pdf). For PI's PZT materials, CTE is **α₃ ≈ −4 to −6 ppm/K along the poling axis** and **α₁ ≈ +4 to +8 ppm/K perpendicular** (shorted electrodes). PZT is therefore **anisotropic and negative along poling**. A tube scanner's Z (poled radially or axially) and XY respond with different signs.

**Okada, Y., Tokumaru, Y. (1984).** *Precise determination of lattice parameter and thermal expansion coefficient of silicon between 300 and 1500 K.* J. Appl. Phys. 56, 314–320. [link](https://doi.org/10.1063/1.333965). Silicon (cantilevers, wafers): **α ≈ 2.6 ppm/K** at room temperature, rising about 0.01 ppm/K per K.

**NIST Cryogenic Materials Properties: Invar (Fe-36Ni).** [link](https://trc.nist.gov/cryogenics/materials/Invar(Fe-36Ni)/Invar_rev.htm); also [Invar overview](https://EN.wikipedia.com/wiki/Invar). Invar 36: **≈ 1.2–1.3 ppm/K** (20–100 °C), rising steeply above ~100 °C. Used in low-drift AFM frames.

**Engineering ToolBox.** *Metals – temperature expansion coefficients* and *Linear thermal expansion.* [link](https://engineeringtoolbox.com/thermal-expansion-metals-d_859.html), [link](https://engineeringtoolbox.com/linear-thermal-expansion-d_1379.html). Aluminium **≈ 23 ppm/K**, steel ≈ 12 ppm/K, austenitic stainless (e.g. 304) ≈ 16–17 ppm/K (the values vary by grade and source; a handbook check is advisable). Gives the order of magnitude: a 10 mm aluminium path moves ≈ 230 nm per K.

### 3.4 Piezo creep and hysteresis

**Devasia, S., Eleftheriou, E., Moheimani, S. O. R. (2007).** *A survey of control issues in nanopositioning.* IEEE Trans. Control Syst. Technol. 15(5), 802–823. [link](https://doi.org/10.1109/TCST.2007.903345). Standard review of creep, hysteresis and vibration in piezo scanners, with SPM as a case study.

**Croft, D., Shed(d), G., Devasia, S. (2001).** *Creep, hysteresis, and vibration compensation for piezoactuators: atomic force microscopy application.* ASME J. Dyn. Syst. Meas. Control 123. [link](https://faculty.washington.edu/devasia/Research/Papers/ASME_CROFT_AFM_01.pdf). Uses the **logarithmic creep law** x(t) = x₀[1 + γ log₁₀(t/t₀)] and inverse feedforward on an AFM. Creep is a non-thermal, voltage-step-triggered drift that our model must not confuse with thermal drift.

**Jung, H., Gweon, D.-G. et al. (2000).** *New open-loop actuating method of piezoelectric actuators for removing hysteresis and creep.* Rev. Sci. Instrum. 71, 3436. [link](https://doi.org/10.1063/1.1287627). Introduces "voltage creep" to compensate creep and hysteresis together in open loop.

**An, D., et al. (2018).** *Compensation of hysteresis on piezoelectric actuators based on tripartite PI model.* Micromachines 9(2), 44. [link](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6187534/). Example of a **Prandtl–Ishlinskii** operator model with an analytical inverse for piezo hysteresis (> 80 % tracking improvement).

### 3.5 Bimaterial cantilever thermal bending

See **Mordue et al. (2023)** and **Mordue (2022)** in Section 1. Timoshenko's bimetal relation predicts curvature ∝ (α₁ − α₂)·ΔT. Metal-coated Si levers give tens to hundreds of nm per K at the tip, depending on geometry and laser-spot position.

---

## 4. Digital twins and simulators of AFM/SPM; autonomous and LLM-driven microscopy

### 4.1 Simulators and synthetic data

**pycroscopy / DTMicroscope.** *Digital Twin Microscope* (MIT licence). [link](https://github.com/pycroscopy/DTMicroscope). ORNL/pycroscopy repository for digital twins of microscopes (STEM and AFM notebooks). It is the hackathon-ecosystem reference for a "microscope twin" API.

**Liu, Y., Slautin, B., Mercer, I., Maria, J.-P., Kalinin, S. V. (2026).** *From closed-loop optimization to open decision making: coupled digital twins for predictive and autonomous microscopy.* arXiv:2607.05758. [link](https://arxiv.org/abs/2607.05758). Splits the problem into a **sample twin** and an **instrument twin** that forecast outcome, uncertainty and risk before an SPM action. This is the conceptual framework our twin plus scan/wait agent fits into.

**Nečas, D., Klapetek, P. (2012).** *Gwyddion: an open-source software for SPM data analysis.* Cent. Eur. J. Phys. 10, 181–188. [link](https://doi.org/10.2478/s11534-011-0096-2). Standard SPM processing tool, which includes drift and line-correction modules and synthetic surface generators.

**Nečas, D., Klapetek, P. (2021).** *Synthetic data in quantitative scanning probe microscopy.* Nanomaterials 11, 1746. [link](https://doi.org/10.3390/nano11071746). Review of synthetic SPM data for developing methods, estimating uncertainty and studying artefacts, with Gwyddion examples. Justifies validating drift correction on simulated ground truth.

**Tracey, J., Federici Canova, F., Keisanen, O., Gao, D. Z., Spijker, P., Reischl, B., Foster, A. S. (2015).** *Flexible and modular virtual scanning probe microscope.* Comput. Phys. Commun. 196, 429–438. [link](https://doi.org/10.1016/j.cpc.2015.05.013). PyVAFM: modular virtual AFM (Python plus C) whose components mimic real hardware, including delays and artefacts.

**Oinonen, N., et al. (2024).** *Advancing scanning probe microscopy simulations: a decade of development in probe-particle models.* arXiv:2401.14564. [link](https://arxiv.org/abs/2401.14564). ppafm: an open-source high-resolution AFM/STM image simulator used to build ML training sets.

**Villarrubia, J. S. (1997).** *Algorithms for scanned probe microscope image simulation, surface reconstruction, and tip estimation.* J. Res. NIST 102, 425. [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC4882144). Morphological dilation/erosion for tip convolution, with C code. This is the standard forward model if tip effects are added to the twin.

**Chandrasekhar, K., Mehta, A. (2013).** *A real-time software simulator for scanning force microscopy.* arXiv:1307.7679. [link](https://arxiv.org/abs/1307.7679). An early real-time SFM simulator used for training and controller development.

### 4.2 Autonomous / ML-driven SPM

**Kalinin, S. V., et al. (2021).** *Automated and autonomous experiments in electron and scanning probe microscopy.* ACS Nano 15(8), 12604–12627. [link](https://doi.org/10.1021/acsnano.1c02104). Review of decision latency, human/AI roles and instrument non-idealities. It explicitly lists **drift** as a limitation that automated experiments must handle.

**Ziatdinov, M., Liu, Y., Kelley, K., Vasudevan, R., Kalinin, S. V. (2022).** *Bayesian active learning for scanning probe microscopy: from Gaussian processes to hypothesis learning.* ACS Nano 16(9), 13492–13512. [link](https://arxiv.org/abs/2205.15458) (arXiv preprint). GP, deep-kernel and hypothesis-learning approaches to SPM decision making.

**Liu, Y., Proksch, R., Bemis, J., et al., Kalinin, S. V. (2024).** *Machine learning-based reward-driven tuning of scanning probe microscopy: towards fully automated microscopy.* arXiv:2408.04055. [link](https://arxiv.org/abs/2408.04055). Optimizes tapping-mode parameters against a reward built from trace/retrace agreement. That reward would also penalize drift-induced mismatch.

**Slautin, B. N., Sanchez, S. L., Swanger, A., Liu, Y., Duscher, G., Shvartsman, V. V., Ahmadi, M., Kalinin, S. V. (2026).** *Hierarchical automation of scanning probe microscopy through agentic orchestration and algorithmic control.* arXiv:2609.04015. [link](https://arxiv.org/abs/2609.04015). LLM agents choose high-level actions while **deterministic algorithms** handle control and validation. This is the design pattern we follow (the LLM proposes scan/wait, a physics forecast and guard rails decide feasibility).

**Slautin, B., Pratiush, U., Liu, Y., Barakati, K., Kalinin, S. (2026).** *LLM-guided open hypothesis learning from autonomous scanning probe microscopy experiments.* arXiv:2605.06839. [link](https://arxiv.org/abs/2605.06839). LLM plus symbolic regression to find physical laws during autonomous PFM.

### 4.3 LLM agents for AFM/SPM

**Mandal, I., et al. (2025).** *Evaluating large language model agents for automation of atomic force microscopy.* Nat. Commun. [link](https://doi.org/10.1038/s41467-025-64105-7) ([arXiv:2501.10385](https://arxiv.org/abs/2501.10385)). The AILA framework and the **AFMBench** benchmark (100 tasks). State-of-the-art LLMs struggle with basic AFM tasks, multi-agent setups beat single-agent ones, and agents sometimes **"sleepwalk"** beyond their instructions. This motivates honest baselines and guard rails for our agent.

**Diao, Z., Yamashita, H., Abe, M. (2024).** *Leveraging large language models and social media for automation in scanning probe microscopy.* arXiv:2405.15490. [link](https://arxiv.org/abs/2405.15490). A ChatGPT-based agent turns chat messages into SPM commands.

**Diao, Z., et al. (2026).** *Autonomous laboratory agent via customized domain-specific language model and modular AI interface.* arXiv:2602.20669. [link](https://arxiv.org/abs/2602.20669). A fine-tuned small LM controlling room-temperature STM on consumer hardware.

---

## 5. Uncertainty-aware modelling and calibration

**Kennedy, M. C., O'Hagan, A. (2001).** *Bayesian calibration of computer models.* J. R. Stat. Soc. B 63(3), 425–464. [link](https://doi.org/10.1111/1467-9868.00294). Data = simulator(θ) + model discrepancy (a GP) + noise. The reference framework for calibrating a grey-box twin while admitting model inadequacy.

**Cross, E. J., Rogers, T. J., Pitchforth, D. J., Gibson, S. J., Zhang, S., Jones, M. R. (2024).** *A spectrum of physics-informed Gaussian processes for regression in engineering.* Data-Centric Eng. 5, e8. [link](https://doi.org/10.1017/dce.2024.2). A white-to-black spectrum of GP models (physics-derived means/kernels, constraints, residual GPs). Our natural upgrade path is a GP on the residual of the exponential-mode model.

**Foreman-Mackey, D., Hogg, D. W., Lang, D., Goodman, J. (2013).** *emcee: The MCMC Hammer.* PASP 125, 306–312. [link](https://doi.org/10.1086/670067). The affine-invariant ensemble MCMC sampler we use for posteriors over amplitudes (nm/K), time constants and noise.

**Goodman, J., Weare, J. (2010).** *Ensemble samplers with affine invariance.* Commun. Appl. Math. Comput. Sci. 5(1), 65–80. [link](https://doi.org/10.2140/camcos.2010.5.65). The algorithm behind emcee. It handles the strongly correlated amplitude/time-constant posteriors typical of exponential fits.

**Kalman filtering for drift.** See **Mokaberi & Requicha (2006)** (Section 2.4) for AFM drift estimation, and **Juhl et al. (2016)** (Section 3.1) for grey-box SDE models with Kalman filters. Mokaberi & Requicha warn that a Kalman filter can **diverge if the model or noise statistics are wrong**, which is an argument for physics-based process models.

**Physics-informed ML for structural health monitoring (Cross, Rogers et al., 2022).** arXiv:2206.15303. [link](https://arxiv.org/abs/2206.15303). Survey of grey-box and GP methods for engineering systems driven by temperature, where environmental (thermal) effects are the dominant confounder.

---

## 6. ML drift prediction in ambient AFM (Gemici Deveci et al.)

**Gemici Deveci, D., et al. (2025).** *Comprehensive analysis and machine learning-based solutions for drift behavior in ambient Atomic Force Microscope conditions.* Eng. Appl. Artif. Intell. 159, 111678. [link](https://doi.org/10.1016/j.engappai.2025.111678) ([repository record](https://gcris.yasar.edu.tr/handle/123456789/7307)). Combines computer vision (drift extraction from image sequences) with **LSTM** and **LightGBM** to predict drift in ambient AFM, reporting about **94 % prediction accuracy**. It stresses that drift is **non-stationary** and suggests coupling predictions to real-time feedback. This is the main purely data-driven comparison point for our physics twin. Full text is closed access; the details come from the abstract.

**Gemici Deveci, D., et al. (2026).** *A knowledge-driven computer vision framework for automated atomic force microscopy surface characterization.* Measurement, 120006. [link](https://gcris.yasar.edu.tr/entities/publication/3612dfdd-2c22-4b40-8285-d06f06f16b35/full). A two-step CV/ML pipeline that corrects drift direction and magnitude before characterizing the surface (abstract only).

---

## 7. Implications for our model (simulator parameters)

**[S]** = taken from a cited source. **[E]** = our rough estimate or derivation.

- **Warm-up time scale** [S]: scanner temperature rises about 5 °C and settles in **~2 h** after switch-on, with drift linear in ΔT (R² > 0.9). ([Balcon 2010](https://www.euspen.eu/knowledge-base/ICE10159.pdf))
- **Fast vs slow modes with a heated stage** [S]: the heater settles in **< 1 min**, the cantilever in **~30 min**, and full structural stabilization takes **~24 h**. Lateral drift goes from **~50 nm/min** to **~7 nm/min** after stabilization. ([Broekmaat 2008](https://doi.org/10.1063/1.2836943))
  → [E] Use 3–4 RC nodes with τ spanning roughly 1 min (stage), 10–30 min (holder/cantilever), 1–3 h (scanner) and ≥ 10 h (frame).
- **Room-temperature drift rates** [S]: roughly 1–10 nm/min for typical ambient AFMs (≈ 7 nm/min, [Broekmaat 2008](https://doi.org/10.1063/1.2836943); 2 nm/min as a low-drift design target, AFM-nDMA patent family; 1 nm/s → < 0.15 nm/s after optimization, Balcon 2010). Down to **< 5 nm/h** for thermally stabilized Ti-frame AFMs ([Mordue 2022](https://theses.gla.ac.uk/83293/1/2022MordueChrisPhD.pdf)).
- **Sensitivity per kelvin, whole instrument** [S]: unstabilized aluminium bridge **~10–20 nm per 1.5 °C**, up to **~1 µm/°C** at 5 cm lever arm; actively controlled **< 1 nm/°C**. ([US 9,116,168](https://patents.google.com/patent/US9116168))
  → [E] Lateral amplitudes of **5–50 nm/K** per mode and Z amplitudes of **20–200 nm/K** are plausible for an ambient AFM with a heated stage.
- **Z vs XY anisotropy** [S]: 48 nm Z against ~5 nm XY over 23 h in a stabilized nc-AFM ([Nanonis app note](https://www.specs-group.com/fileadmin/user_upload/products/application-notes/nanonis/AN-3DSpectra-RT-Basel.pdf)). → [E] Z amplitudes about 3–10× lateral.
- **Cantilever bending** [S]: up to **166 nm/K** out of contact ([Mordue 2022](https://theses.gla.ac.uk/83293/1/2022MordueChrisPhD.pdf)) and 600 nm artefact for 2 K in contact ([Mordue 2023](https://doi.org/10.1088/1361-6501/acf061)). → [E] Optional fast Z channel tied to head/cantilever temperature.
- **CTEs** [S]: PZT α₃ ≈ **−4 to −6 ppm/K** (poling axis) and α₁ ≈ **+4 to +8 ppm/K** ([PI Ceramic](https://www.pi-usa.us/fileadmin/user_upload/pi_us/files/technotes_whitepapers/Piezo_Ceramics_Material_Data.pdf)); Si **2.6 ppm/K** ([Okada 1984](https://doi.org/10.1063/1.333965)); Invar **~1.2 ppm/K** ([NIST](https://trc.nist.gov/cryogenics/materials/Invar(Fe-36Ni)/Invar_rev.htm)); Al **~23 ppm/K**, steel ~12, stainless ~16–17 ppm/K ([Engineering ToolBox](https://engineeringtoolbox.com/linear-thermal-expansion-d_1379.html)).
  → [E] Amplitude ≈ α·L: a 10 mm Al path gives 230 nm/K, a 10 mm stainless path ~170 nm/K, a 20 mm PZT tube (axial, α₃) about −100 nm/K. Signs can differ between components, so **partial cancellation** and non-monotonic transients are physically plausible and the model must allow amplitudes of either sign.
- **Linear term** [E]: slow ambient-room trends (e.g. 0.1–0.5 K/h HVAC drift) add a quasi-linear component; Balcon 2010 reports ±0.1 °C oscillations after stabilization [S].
- **Temperature sensor noise** [S/E]: a well-calibrated thermistor reaches **~0.6 mK·√s** noise ([arXiv:2205.11049](https://arxiv.org/abs/2205.11049)), and typical Pt100 4-wire readouts achieve ~10 mK relative accuracy (same search). → [E] Simulate sensors with **σ ≈ 5–20 mK** white noise plus 0.01–0.1 K offset/calibration error.
- **Creep** [S]: logarithmic creep after voltage steps ([Croft 2001](https://faculty.washington.edu/devasia/Research/Papers/ASME_CROFT_AFM_01.pdf)); a 3rd-order LTI model cut residual creep from 9.6 % to 2.6 % over 6.7 min (IEEE ACC 2002, via search). → [E] Optionally inject a log-creep term after large offsets, as a confounder.
- **Model structure** [S]: machine-tool practice uses sums of first-order lags / transfer functions driven by sensor temperatures ([Mareš 2020](https://doi.org/10.1016/j.precisioneng.2020.06.010); [Mayr 2012](https://doi.org/10.1016/j.cirp.2012.05.008)), selected by likelihood tests ([Bacher & Madsen 2011](https://doi.org/10.1016/j.enbuild.2011.02.005)). Reported error reductions of up to ~80 % for TF compensation (CTU group, via search) [S, secondary].


## 8. References listed in the challenge brief

These are the references in the organisers' brief (`ThermalDrift.pdf`, challenge 2.10, D. Alikin). DOIs are copied as given there. Some were also found independently above; the others are flagged as not independently verified.

1. Dickbreder et al., unDrift: fast offline SPM image drift correction. https://doi.org/10.3762/bjnano.14.101
2. Ophus et al., nonlinear drift correction from orthogonal scan pairs. https://doi.org/10.1016/j.ultramic.2015.12.002
3. Degenhardt et al., 3D non-linear drift correction in AFM raster measurements. https://doi.org/10.1088/1361-6501/ac9992
4. Le Ster et al., Fourier-transform-based drift compensation for SPM. https://doi.org/10.1016/j.ultramic.2024.113984
5. Salmons et al., correction of thermal-drift distortion in SPM. https://doi.org/10.1016/j.ultramic.2010.01.006
6. Meyer et al., height drift correction in non-raster AFM. https://doi.org/10.1016/j.ultramic.2013.10.014
7. Kizu et al., reference-scan-based nonlinear drift correction. https://doi.org/10.1088/1361-6501/ab6b50
8. Bacher & Madsen, grey-box heat dynamics models of buildings. https://doi.org/10.1016/j.enbuild.2011.02.005
9. Gebhardt et al., grey-box thermal error compensation on five-axis machines. https://doi.org/10.1016/j.cirp.2014.03.029
10. Mareš et al., thermal error compensation with indigenous sensors and CNC-integrated Python. https://doi.org/10.1016/j.precisioneng.2020.06.010
11. Bouderbala et al., MIM + MPC thermal regulation of a metrology system. https://doi.org/10.1016/j.applthermaleng.2016.05.085
12. Mosse et al., predictive drift compensation of multi-frame STEM via live scan modification. https://doi.org/10.1016/j.ultramic.2026.114416
13. Cross et al., physics-informed Gaussian processes for engineering regression. https://doi.org/10.1017/dce.2024.2
14. Zhang et al., correlation-steered spiral scanning for AFM. https://doi.org/10.1111/jmi.13422
15. Gemici Deveci et al., ML drift prediction in ambient AFM. https://doi.org/10.1016/j.engappai.2025.111678
16. Gemici Deveci et al., drift-aware reliability framework for AFM. https://doi.org/10.1111/jmi.70160
