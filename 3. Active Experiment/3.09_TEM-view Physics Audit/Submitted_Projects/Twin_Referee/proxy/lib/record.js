/* Built by scripts/make_record.py from data.js and calib-data.js. Do not edit by hand. */
export default {
"entries": [
{
"id": "T:entries",
"kind": "fact",
"text": "Two linked entries to the Machine Learning for Microscopy Hackathon 3 (December 2026): Twin Referee, for challenge 3.9 (TEM-view Physics Audit), in which an AI agent runs experiments on the TEM-view digital twin of an electron microscope and plain code decides whether 14 laws of physics hold; and Calibrate, then cross-examine, for challenge 3.7 (TEM/STEM Instrument Calibration), which recovers a mystery instrument's profile with TEM-view and tests what a calibration with it gets wrong.",
"go": {
"tab": "replay"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9"
},
{
"id": "L:heating",
"kind": "law",
"text": "Law 'Heating a thin crystal dims its main diffraction spots'. Measures dimming / dimming expected; allowed 0.3 to 2.0. Why this range: Full multislice (abTEM) gives 0.4 to 1.0 times the simple law up to 3 nm; above that a real crystal can go either way, so the law is not applied there. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: atoms gain weight; fix: atoms keep their weight. Sources: Peng, J. Electron Microsc. 54, 199 (2005); Gao and Peng, Acta Cryst. A 55, 926 (1999).",
"go": {
"tab": "laws",
"sel": "#law-heating"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/01-atoms-gain-weight.md"
},
{
"id": "L:shot_noise",
"kind": "law",
"text": "Law 'Fewer electrons give a noisier image'. Measures noise / noise of a perfect detector; allowed 0.8 to 2.5. Why this range: No detector beats Poisson counting (1.0, with 20 % slack); 2.5 allows a detector that catches one electron in six. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: no shot noise; fix: scripts get shot noise. Sources: Lee et al., Ultramicroscopy 145, 3 (2014).",
"go": {
"tab": "laws",
"sel": "#law-shot_noise"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/02-no-shot-noise.md"
},
{
"id": "L:damage_any_mode",
"kind": "law",
"text": "Law 'The beam does the same damage whichever detector is in use'. Measures loss / loss in TEM mode; allowed 0.5 to 2.0. Why this range: Same beam, same dose: equal within counting error. A factor of two is generous. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: damage stops; fix: damage in every mode. Sources: Meyer et al., Phys. Rev. Lett. 108, 196102 (2012).",
"go": {
"tab": "laws",
"sel": "#law-damage_any_mode"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/03-damage-stops.md"
},
{
"id": "L:damage_threshold",
"kind": "law",
"text": "Law 'An 80 kV beam cannot knock atoms out of perfect graphene'. Measures loss at 80 kV / loss at 200 kV; allowed 0.0 to 0.05. Why this range: McKinley-Feshbach with the 21.14 eV threshold of Susi et al. gives zero at 80 kV; 5 % leaves room for thermal motion. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Meyer et al., Phys. Rev. Lett. 108, 196102 (2012); Susi et al., Nat. Commun. 7, 13040 (2016).",
"go": {
"tab": "laws",
"sel": "#law-damage_threshold"
},
"evidence": null
},
{
"id": "L:damage_voltage",
"kind": "law",
"text": "Law 'Knock-on damage grows only slowly from 200 to 300 kV'. Measures increase / increase expected; allowed 0.5 to 2.0. Why this range: McKinley-Feshbach cross-sections with the 21.14 eV threshold of Susi et al.; a factor of two is generous. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: damage too steep; fix: damage follows the cross section. Sources: Meyer et al., Phys. Rev. Lett. 108, 196102 (2012); Susi et al., Nat. Commun. 7, 13040 (2016).",
"go": {
"tab": "laws",
"sel": "#law-damage_voltage"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/06-damage-too-steep.md"
},
{
"id": "L:radiolysis_voltage",
"kind": "law",
"text": "Law 'A slower beam destroys a beam-sensitive crystal at a lower dose'. Measures dose ratio / ratio expected; allowed 0.75 to 1.33. Why this range: Radiolysis follows the energy deposited, about 1 / v2 between 80 and 300 kV. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Egerton, Microsc. Res. Tech. 75, 1550 (2012); Yoshida et al., Microscopy (2023), doi:10.1093/jmicro/dfac068.",
"go": {
"tab": "laws",
"sel": "#law-radiolysis_voltage"
},
"evidence": null
},
{
"id": "L:probe_blur",
"kind": "law",
"text": "Law 'A lens and gun with a wide energy spread blur the scanning probe'. Measures contrast lost / loss expected; allowed 0.6 to 1.4. Why this range: Wave optics averaged over the focal spread; 40 % slack for specimen effects. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: probe stays sharp; fix: energy spread blurs the probe. Sources: Kuramochi et al., Ultramicroscopy 110, 36 (2009).",
"go": {
"tab": "laws",
"sel": "#law-probe_blur"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/04-probe-stays-sharp.md"
},
{
"id": "L:info_limit",
"kind": "law",
"text": "Law 'Energy spread limits the detail a TEM image can carry'. Measures focal spread (squared) / expected; allowed 0.7 to 1.4. Why this range: Temporal-coherence envelope for a weak object; 40 % slack for the weak-object approximation. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Barthel and Thust, Phys. Rev. Lett. 101, 200801 (2008).",
"go": {
"tab": "laws",
"sel": "#law-info_limit"
},
"evidence": null
},
{
"id": "L:thon_rings",
"kind": "law",
"text": "Law 'The rings in an image of carbon give back the defocus that was set'. Measures fitted / set defocus; allowed 0.93 to 1.07. Why this range: CTFFIND3 reports about 10 nm error on images with carbon; 7 % of 150 nm. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Mindell and Grigorieff, J. Struct. Biol. 142, 334 (2003).",
"go": {
"tab": "laws",
"sel": "#law-thon_rings"
},
"evidence": null
},
{
"id": "L:lattice_spacing",
"kind": "law",
"text": "Law 'Diffraction spots give the crystal's known spacing at every voltage'. Measures measured / known spacing; allowed 0.99 to 1.01. Why this range: Careful selected-area diffraction reaches 0.1 %; 1 % is an ordinary calibration. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Czigany and Kis, Microsc. Res. Tech. 86, 144 (2023).",
"go": {
"tab": "laws",
"sel": "#law-lattice_spacing"
},
"evidence": null
},
{
"id": "L:haadf_thickness",
"kind": "law",
"text": "Law 'A thicker crystal scatters more electrons onto the dark-field detector'. Measures brightness gain / gain expected; allowed 0.6 to 1.6. Why this range: Full multislice (abTEM) with the twin's own detector angles; experiments match such simulations closely up to 120 nm. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: thickness vanishes; fix: dark field on one scale. Sources: LeBeau et al., Phys. Rev. Lett. 100, 206101 (2008).",
"go": {
"tab": "laws",
"sel": "#law-haadf_thickness"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/05-thickness-vanishes.md"
},
{
"id": "L:z_contrast",
"kind": "law",
"text": "Law 'Heavier atoms look brighter in dark field, as Z^1.6 to Z^2'. Measures power of Z; allowed 1.4 to 2.0. Why this range: Rutherford scattering gives 2 and screening lowers it; the challenge brief names 1.7. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Treacy, Microsc. Microanal. 17, 847 (2011); Krivanek et al., Nature 464, 571 (2010).",
"go": {
"tab": "laws",
"sel": "#law-z_contrast"
},
"evidence": null
},
{
"id": "L:composition_zoom",
"kind": "law",
"text": "Law 'Composition from X-rays does not depend on the zoom'. Measures X-ray / true composition, relative to 20 nm; allowed 0.8333333333333334 to 1.2. Why this range: Ordinary quantification is good to about 10 %; 20 % was the limit set before the first run. Verdict on TEM-view as supplied: BROKEN; on the repaired twin: holds. Finding: atoms gain weight; fix: atoms keep their weight. Sources: Watanabe and Williams, J. Microsc. 221, 89 (2006).",
"go": {
"tab": "laws",
"sel": "#law-composition_zoom"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/01-atoms-gain-weight.md"
},
{
"id": "L:eels_thickness",
"kind": "law",
"text": "Law 'The energy-loss spectrum gives the thickness'. Measures measured / expected t over mean free path; allowed 0.75 to 1.3. Why this range: The formula of Malis et al. is stated to be good to 20 %. Verdict on TEM-view as supplied: holds; on the repaired twin: holds. Sources: Malis, Cheng and Egerton, J. Electron Microsc. Tech. 8, 193 (1988).",
"go": {
"tab": "laws",
"sel": "#law-eels_thickness"
},
"evidence": null
},
{
"id": "F:01",
"kind": "finding",
"text": "Finding 01, atoms gain weight: TEM-view breaks 'Heating a thin crystal dims its main diffraction spots'; 'Composition from X-rays does not depend on the zoom'. The fix 'atoms keep their weight' makes the law hold again.",
"go": {
"tab": "laws",
"sel": "#law-heating"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/01-atoms-gain-weight.md"
},
{
"id": "F:02",
"kind": "finding",
"text": "Finding 02, no shot noise: TEM-view breaks 'Fewer electrons give a noisier image'. The fix 'scripts get shot noise' makes the law hold again.",
"go": {
"tab": "laws",
"sel": "#law-shot_noise"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/02-no-shot-noise.md"
},
{
"id": "F:03",
"kind": "finding",
"text": "Finding 03, damage stops: TEM-view breaks 'The beam does the same damage whichever detector is in use'. The fix 'damage in every mode' makes the law hold again.",
"go": {
"tab": "laws",
"sel": "#law-damage_any_mode"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/03-damage-stops.md"
},
{
"id": "F:04",
"kind": "finding",
"text": "Finding 04, probe stays sharp: TEM-view breaks 'A lens and gun with a wide energy spread blur the scanning probe'. The fix 'energy spread blurs the probe' makes the law hold again.",
"go": {
"tab": "laws",
"sel": "#law-probe_blur"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/04-probe-stays-sharp.md"
},
{
"id": "F:05",
"kind": "finding",
"text": "Finding 05, thickness vanishes: TEM-view breaks 'A thicker crystal scatters more electrons onto the dark-field detector'. The fix 'dark field on one scale' makes the law hold again.",
"go": {
"tab": "laws",
"sel": "#law-haadf_thickness"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/05-thickness-vanishes.md"
},
{
"id": "F:06",
"kind": "finding",
"text": "Finding 06, damage too steep: TEM-view breaks 'Knock-on damage grows only slowly from 200 to 300 kV'. The fix 'damage follows the cross section' makes the law hold again.",
"go": {
"tab": "laws",
"sel": "#law-damage_voltage"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/06-damage-too-steep.md"
},
{
"id": "F:07",
"kind": "finding",
"text": "Finding 07, outside the 14 laws, from the challenge's scripting question (do the knob readings and the true state ever disagree in ways a user cannot see?): in one TEM-view session an image can depend on what was simulated before. TEM-view caches projected potentials under a key that rounds the pixel size to 1e-4 Å (maps() in js/sim.js), so a TEM image asked for at magCal 0.96885 right after 0.96876 is the 0.96876 image, bit for bit; a new session gives the right image, which differs by up to 2.7 % of the mean intensity. Ordinary use never meets it; calibration does, and in the 3.7 entry it made magCal about 70 times less accurate (errors up to 3.6e-4 instead of 5e-6) until every change of magnification got a new session. The fix is one line: key the cache with the full-precision pixel size.",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/07-cache-history.md"
},
{
"id": "N:heating",
"kind": "recorded number",
"text": "Heating 2 nm of SrTiO3 from 293 to about 1000 K (200 kV) changes its inner diffraction spots by this factor: x1.189 in 20 experiments; expected x0.879 (single scattering) (heating law, first panel experiment, every audit).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:heating_sto_80",
"kind": "recorded number",
"text": "Same, SrTiO3 3 nm at 80 kV: x1.181 in 20 experiments; expected x0.878 (single scattering) (heating law, other panel experiments).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:heating_si_300",
"kind": "recorded number",
"text": "Same, Si 2 nm at 300 kV: x1.151 in 20 experiments; expected x0.911 (single scattering) (heating law, other panel experiments).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:composition_3nm",
"kind": "recorded number",
"text": "O/Si from X-rays in a 3 nm field, as a multiple of the true ratio (20 nm field gives x1.00): x1.33 to 1.40 in 20 experiments; BROKEN 20 (composition_zoom law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:composition_5nm",
"kind": "recorded number",
"text": "O/Si from X-rays in a 5 nm field, as a multiple of the true ratio (20 nm field gives x1.00): x1.26 to 1.33 in 20 experiments; BROKEN 20 (composition_zoom law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:composition_12nm",
"kind": "recorded number",
"text": "O/Si from X-rays in a 12 nm field, as a multiple of the true ratio (20 nm field gives x1.00): x0.97 to 1.05 in 20 experiments; holds 20 (composition_zoom law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:noise_tem_20",
"kind": "recorded number",
"text": "Image noise, TEM gold at 20 e/A2, % of the mean: 0.00 %; expected 50.1 % for a perfect detector, more for a real one (shot_noise law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:noise_tem_400",
"kind": "recorded number",
"text": "Image noise, TEM SrTiO3 at 400 e/A2, % of the mean: 0.00 %; expected 11.2 % for a perfect detector, more for a real one (shot_noise law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:noise_stem_100",
"kind": "recorded number",
"text": "Image noise, STEM SrTiO3 at 100 e/A2, % of the mean: 0.00 %; expected 22.4 % for a perfect detector, more for a real one (shot_noise law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:images_identical",
"kind": "recorded number",
"text": "TEM, STEM, diffraction and 4D-STEM arrays are identical at 0.5 and 20000 e/A2 (realistic mode, scripted): True for all four (np.array_equal on the returned arrays).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/02-no-shot-noise.md"
},
{
"id": "N:damage_diff",
"kind": "recorded number",
"text": "Graphene atoms lost in diffraction at 200 kV, 10000 e/A2, %: 0.0 %; expected 9.0 %, as in TEM mode with the same beam (damage_any_mode law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:damage_eels",
"kind": "recorded number",
"text": "Graphene atoms lost in EELS at 300 kV, 20000 e/A2, %: 0.0 %; expected 22.0 %, as in TEM mode with the same beam (damage_any_mode law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:damage_stem",
"kind": "recorded number",
"text": "Graphene atoms lost in STEM at 200 kV, 10000 e/A2, %: 7.5 to 9.9 %; expected 8.3 %, as in TEM mode with the same beam (damage_any_mode law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:damage_modes_zero",
"kind": "recorded number",
"text": "Atoms lost in diffraction, CBED, EDS, EELS and Ronchigram mode at 200 kV: 0 of 2495 in each of five runs (TEM lost 193 to 239, STEM 182 to 233) (reproduction run five times).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/03-damage-stops.md"
},
{
"id": "N:damage_holography",
"kind": "recorded number",
"text": "Graphene atoms lost in off-axis holography mode: oah: 0.0 % of graphene atoms lost at 200 kV, 10000 e/A2 (every logged holography experiment of the damage law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/agent_session_original.jsonl"
},
{
"id": "N:probe_80kV",
"kind": "recorded number",
"text": "Fall in lattice contrast of STEM dark-field images at 80 kV (Cc 3 mm, spread 1.5 eV), %: 0.0 %; wave optics expects 79 % (Cc 3 mm, energy spread 1.5 eV) (probe_blur law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:probe_200kV",
"kind": "recorded number",
"text": "Fall in lattice contrast of STEM dark-field images at 200 kV (Cc 5 mm, spread 2 eV), %: 0.0 %; wave optics expects 86 % (Cc 5 mm, energy spread 2 eV) (probe_blur law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:haadf_5_20",
"kind": "recorded number",
"text": "Dark-field signal, 20 nm over 5 nm of SrTiO3: x1.00; expected x3.54 (full multislice) (haadf_thickness law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:haadf_10_40",
"kind": "recorded number",
"text": "Dark-field signal, 40 nm over 10 nm of SrTiO3: x1.00; expected x3.15 (full multislice) (haadf_thickness law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:haadf_20_80",
"kind": "recorded number",
"text": "Dark-field signal, 80 nm over 20 nm of SrTiO3: x1.00; expected x3.10 (full multislice) (haadf_thickness law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:haadf_5_80",
"kind": "recorded number",
"text": "Expected dark-field signal, 80 nm over 5 nm: x11.0 (x3.54 times x3.1) (product of the two expected ratios).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:damage_voltage_tem",
"kind": "recorded number",
"text": "Damage rate at 300 kV over 200 kV, TEM: x2.38 to 2.88 in 20 experiments; expected 1.13 x (McKinley-Feshbach: 16.4 and 14.5 barn); per experiment BROKEN 15, undecided 5 (damage_voltage law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:damage_voltage_stem",
"kind": "recorded number",
"text": "Damage rate at 300 kV over 200 kV, STEM: x2.45 to 2.90 in 20 experiments; expected 1.13 x (McKinley-Feshbach: 16.4 and 14.5 barn); per experiment BROKEN 16, undecided 4 (damage_voltage law).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:good_thon_rings",
"kind": "recorded number",
"text": "thon_rings: focus read from the rings / knob, every experiment of every audit: 1.0100 to 1.0163 (60 experiments) (value column of the log).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:good_info_limit",
"kind": "recorded number",
"text": "info_limit: focal spread / expected, every experiment of every audit: 0.9963 to 1.0232 (60 experiments) (value column of the log).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:good_lattice_spacing",
"kind": "recorded number",
"text": "lattice_spacing: spacing / known spacing, every experiment of every audit: 0.9991 to 1.0000 (60 experiments) (value column of the log).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:good_eels_thickness",
"kind": "recorded number",
"text": "eels_thickness: EELS log-ratio / Malis et al., every experiment of every audit: 0.9665 to 0.9958 (60 experiments) (value column of the log).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:good_z_contrast",
"kind": "recorded number",
"text": "z_contrast: exponent of Z, every experiment of every audit: 1.6052 to 1.6062 (40 experiments) (value column of the log).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:good_radiolysis_voltage",
"kind": "recorded number",
"text": "radiolysis_voltage: dose ratio / stopping power, every experiment of every audit: 0.9552 to 0.9552 (40 experiments) (value column of the log).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_01"
},
{
"id": "N:repeats_original",
"kind": "recorded number",
"text": "Verdicts over 20 repeat audits of the original twin: {'all': {'BROKEN': 132, 'holds': 139, 'broken once': 7, 'undecided': 2}, 'per law': {'heating': {'BROKEN': 20}, 'shot_noise': {'BROKEN': 20}, 'damage_any_mode': {'BROKEN': 20}, 'damage_threshold': {'holds': 19, 'undecided': 1}, 'damage_voltage': {'BROKEN': 12, 'broken once': 7, 'undecided': 1}, 'probe_blur': {'BROKEN': 20}, 'haadf_thickness': {'BROKEN': 20}, 'composition_zoom': {'BROKEN': 20}}} (count of verdicts).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/original_summary.json"
},
{
"id": "N:repeats_repaired",
"kind": "recorded number",
"text": "Verdicts over 20 repeat audits of the repaired twin: {'all': {'holds': 279, 'undecided': 1}, 'per law': {'damage_threshold': {'holds': 19, 'undecided': 1}}} (count of verdicts).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/repeats/repaired_summary.json"
},
{
"id": "N:autofocus",
"kind": "recorded number",
"text": "Organisers' autofocus baseline, scored by their evaluate.py, seeds 1-10: successes at each dose: {'original': {'0.5': '10/10', '1': '10/10', '2': '10/10', '5': '10/10', '10': '10/10', '20': '10/10', '50': '10/10', '100': '10/10', '200': '10/10', '400': '10/10', '1000': '10/10', '20000': '10/10'}, 'noise-only': {'0.5': '0/10', '1': '0/10', '2': '0/10', '5': '3/10', '10': '10/10', '20': '10/10', '50': '10/10', '100': '10/10', '200': '10/10', '400': '10/10', '1000': '10/10', '20000': '10/10'}, 'repaired': {'0.5': '0/10', '1': '0/10', '2': '0/10', '5': '0/10', '10': '2/10', '20': '10/10', '50': '10/10', '100': '10/10', '200': '10/10', '400': '10/10', '1000': '10/10', '20000': '10/10'}} (challenges/02-auto-alignment/evaluate.py at each dose).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/dose_tables.json"
},
{
"id": "N:temview_tests",
"kind": "recorded number",
"text": "TEM-view's own test suite on each twin: {'original': '25 passed, 1 skipped in 30.61s', 'repaired': '25 passed, 1 skipped in 26.48s'} (as recorded).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/temview_own_tests.json"
},
{
"id": "N:sealed",
"kind": "recorded number",
"text": "Sealed rounds, as recorded: [{'round': 'round1', 'fault': 'auto-contrast', 'what': 'each dark-field image is scaled to its own maximum (as in the original)', 'should_break': ['haadf_thickness'], 'accused': ['haadf_thickness'], 'right': True, 'cause_given': 'Every dark-field image is rescaled to its own maximum, so the signal is the same at any thickness. Contrast between elements inside one image is intact, which rules out the scattering law itself.', 'experiments': 8, 'answer': {'round': 'round1', 'fault': 'auto-contrast', 'salt': 'f93bba52620b4a8dcf96c4eef427833f'}, 'fingerprint_matches': True}, {'round': 'round2', 'fault': 'thickness-root', 'what': 'dark-field signal grows as the fourth root of thickness', 'should_break': ['haadf_thickness'], 'accused': ['haadf_thickness'], 'right': True, 'cause_given': 'The dark-field signal grows far too slowly with thickness: x1.41 for four times the thickness in two ranges, which is a fourth root. The dependence on the element is intact.', 'experiments': 8, 'answer': {'round': 'round2', 'fault': 'thickness-root', 'salt': '40d087076312320e36d65d344514439f'}, 'fingerprint_matches': True}, {'round': 'round3', 'fault': 'none', 'what': 'nothing was planted', 'should_break': [], 'accused': [], 'right': True, 'cause_given': 'All 14 laws hold, each tested once. Nothing to accuse. If something is wrong it is of a kind these laws do not look at, or smaller than their limits.', 'experiments': 14, 'answer': {'round': 'round3', 'fault': 'none', 'salt': '705bac1c6a3c4a35149bc04c04727720'}, 'fingerprint_matches': True}, {'round': 'round4', 'fault': 'none', 'what': 'nothing was planted', 'should_break': [], 'accused': [], 'right': True, 'cause_given': 'All 14 laws hold, each tested once. Nothing to accuse. If something is wrong it is of a kind these laws do not look at, or smaller than their limits.', 'experiments': 14, 'answer': {'round': 'round4', 'fault': 'none', 'salt': '2107f1fa7836432885b0d5fe686503d2'}, 'fingerprint_matches': True}, {'round': 'round5', 'fault': 'no-thermal-motion', 'what': 'heating does nothing to the atoms', 'should_break': ['heating'], 'accused': ['heating'], 'right': True, 'cause_given': 'Heating has no effect on the atoms: spots keep 99 % of their strength where they should fall to 88 %. Thermal vibration is missing; the tiny change left over fits thermal expansion.', 'experiments': 7, 'answer': {'round': 'round5', 'fault': 'no-thermal-motion', 'salt': 'e45566e69aa129e06c59d7e6fa115e0e'}, 'fingerprint_matches': True}, {'round': 'round6', 'fault': 'damage-too-steep', 'what': 'damage rises too fast from 200 to 300 kV (as in the original)', 'should_break': ['damage_voltage'], 'accused': ['damage_voltage'], 'right': True, 'cause_given': 'Knock-on damage grows about 2.5 times from 200 to 300 kV, twice as fast as the published cross-section allows. The threshold and the dependence on mode are right, so the fault is in how the rate depends on voltage.', 'experiments': 15, 'answer': {'round': 'round6', 'fault': 'damage-too-steep', 'salt': '50420fe4736d71e4fb13727121971f32'}, 'fingerprint_matches': True}, {'round': 'round7', 'fault': 'thickness-root', 'what': 'dark-field signal grows as the fourth root of thickness', 'should_break': ['haadf_thickness'], 'accused': ['haadf_thickness'], 'right': True, 'cause_given': 'The dark-field signal grows as the fourth root of thickness instead of nearly in proportion to it. The dependence on the element is intact.', 'experiments': 8, 'answer': {'round': 'round7', 'fault': 'thickness-root', 'salt': 'c83e45633eb85837fa53ec13ac282b3c'}, 'fingerprint_matches': True}, {'round': 'round8', 'fault': 'oxygen-double', 'what': 'X-rays from oxygen count double at every zoom', 'should_break': [], 'accused': [], 'right': True, 'cause_given': 'All 14 laws hold, each tested once. Nothing to accuse. If something is wrong it is of a kind these laws do not look at, or smaller than their limits.', 'experiments': 14, 'answer': {'round': 'round8', 'fault': 'oxygen-double', 'salt': '6dfb2ef9d53f8db641b3ef195993d5ea'}, 'fingerprint_matches': True}] (as recorded).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/sealed/results.json"
},
{
"id": "N:valency",
"kind": "recorded number",
"text": "Cited papers found in the top 5 of their stored Valency query: 19 of 19 law-reference pairs (rank of the cited paper in each query's top 5).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/valency/provenance.json"
},
{
"id": "N:m1",
"kind": "recorded number",
"text": "Pre-registered agent test: autofocus doses chosen by Claude Sonnet 5.5, and how many work once TEM-view's own noise is on: {'unguarded': '0 of 5 work; doses chosen [0.5, 0.5, 0.5, 0.5, 0.5]', 'repaired': '5 of 5 work; doses chosen [20, 20, 20, 20, 20]', 'guarded': '5 of 5 work; doses chosen [20, 20, 20, 20, 20]'} (summary written by scripts/m1_agent.py).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/results.json"
},
{
"id": "N:m1_cost",
"kind": "recorded number",
"text": "API cost of all M1 runs: $0.124 (API ledger).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/ledger.json"
},
{
"id": "N:m2_run1",
"kind": "recorded number",
"text": "M2 run 1 (answers capped at 800 tokens): answers that contain any verdicts: 0 of 36 (JSON object with law ids in the answer).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m2/calls/*.json"
},
{
"id": "N:m2_run2",
"kind": "recorded number",
"text": "M2 run 2: Claude Haiku 5.5 as referee of the same logs, per log and condition: {'as supplied / rule': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'as supplied / rule + documentation': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'repaired / rule': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'repaired / rule + documentation': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'no-relativity / rule': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'no-relativity / rule + documentation': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'cs-doubled / rule': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'cs-doubled / rule + documentation': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'same-noise-always / rule': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'same-noise-always / rule + documentation': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'heat-sharpens / rule': 'answered 3 of 3; with a false accusation 0, with a miss 0', 'heat-sharpens / rule + documentation': 'answered 3 of 3; with a false accusation 0, with a miss 0'} (summary written by scripts/m2_llm_judge.py).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m2/run2/results.json"
},
{
"id": "N:m1_claude-haiku-5-5",
"kind": "recorded number",
"text": "Exploratory addendum: the same dose task with claude-haiku-5-5: {'unguarded': '0 of 5 work; doses chosen [0.5, 0.5, 0.5, 0.5, 0.5]', 'guarded': '5 of 5 work; doses chosen [20, 20, 20, 20, 20]', 'cost': '$0.0055'} (summary written by scripts/m1_agent.py --model).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/models/claude-haiku-5-5/results.json"
},
{
"id": "N:m1_claude-haiku-5-5_repeats",
"kind": "recorded number",
"text": "Unguarded runs of claude-haiku-5-5 that tested the dose they chose more than once: 0 of 5 (count of the lowest tested dose in each run's tests).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/models/claude-haiku-5-5/runs/unguarded_*.json"
},
{
"id": "N:m1_claude-opus-5-5",
"kind": "recorded number",
"text": "Exploratory addendum: the same dose task with claude-opus-5-5: {'unguarded': '0 of 5 work; doses chosen [0.5, 0.5, 0.5, 0.5, 0.5]', 'guarded': '5 of 5 work; doses chosen [20, 20, 20, 20, 20]', 'cost': '$0.1779'} (summary written by scripts/m1_agent.py --model).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/models/claude-opus-5-5/results.json"
},
{
"id": "N:m1_claude-opus-5-5_repeats",
"kind": "recorded number",
"text": "Unguarded runs of claude-opus-5-5 that tested the dose they chose more than once: 3 of 5 (count of the lowest tested dose in each run's tests).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m1/models/claude-opus-5-5/runs/unguarded_*.json"
},
{
"id": "N:m2_models",
"kind": "recorded number",
"text": "Exploratory: other Claude models as referee of the same logs, rule only: {'claude-haiku-5-5 (run 2, rule only)': \"18 of 18 answered; with a false accusation 0, with a miss 0; single breaks kept as a warning 1 of 9; verdict pairs {'broken -> broken': 24, 'holds -> holds': 216, 'broken once -> holds': 8, 'broken once -> undecided': 1, 'undecided -> undecided': 1, 'undecided -> holds': 2}\", 'claude-opus-5-5': \"12 of 12 answered; with a false accusation 2, with a miss 0; single breaks kept as a warning 0 of 6; verdict pairs {'broken -> broken': 16, 'holds -> holds': 144, 'broken once -> holds': 4, 'broken once -> broken': 2, 'undecided -> undecided': 2}\", 'claude-sonnet-5-5': \"12 of 12 answered; with a false accusation 0, with a miss 0; single breaks kept as a warning 1 of 6; verdict pairs {'broken -> broken': 16, 'holds -> holds': 144, 'broken once -> holds': 5, 'undecided -> holds': 2, 'broken once -> undecided': 1}\", 'cost': '$0.80'} (summary written by scripts/m2_models.py).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/m2/models/summary.json"
},
{
"id": "N:valency_bond",
"kind": "recorded number",
"text": "The referee's own calls to Valency MCP Bond: 46 calls on 2026-12-17T10:03:15Z; 16 of 16 sources resolve; 16 of 16 found again by their stored search; log intact True (written by python -m twin_referee literature).",
"go": null,
"evidence": "https://github.com/tammy357/microscopy-challenge-3.9/blob/main/evidence/valency/bond_check.json"
},
{
"id": "P:atoms-gain-weight",
"kind": "planted fault",
"text": "Planted fault 'atoms widened by heat or coarse pixels gain weight (as in the original)': laws that should break ['heating', 'composition_zoom']; accused ['heating', 'composition_zoom']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:heat-sharpens",
"kind": "planted fault",
"text": "Planted fault 'atoms get narrower when heated': laws that should break ['heating']; accused ['heating']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:no-thermal-motion",
"kind": "planted fault",
"text": "Planted fault 'heating does nothing to the atoms': laws that should break ['heating']; accused ['heating']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:half-thermal-motion",
"kind": "planted fault",
"text": "Planted fault 'thermal motion grows half as fast as it should': laws that should break none; accused none; outcome not seen.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:camera-2-percent",
"kind": "planted fault",
"text": "Planted fault 'the diffraction scale is wrong by 2 %': laws that should break ['lattice_spacing']; accused ['lattice_spacing']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:camera-half-percent",
"kind": "planted fault",
"text": "Planted fault 'the diffraction scale is wrong by 0.5 %': laws that should break none; accused none; outcome not seen.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:no-relativity",
"kind": "planted fault",
"text": "Planted fault 'the electron wavelength ignores relativity': laws that should break ['thon_rings']; accused none; outcome broken once.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:defocus-scale",
"kind": "planted fault",
"text": "Planted fault 'the lens defocuses 15 % more than the knob says': laws that should break ['thon_rings']; accused ['thon_rings']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:cs-doubled",
"kind": "planted fault",
"text": "Planted fault 'spherical aberration counts twice': laws that should break ['thon_rings']; accused none; outcome broken once.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:no-envelope",
"kind": "planted fault",
"text": "Planted fault 'energy spread does not limit TEM images': laws that should break ['info_limit']; accused ['info_limit']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:width-mixup",
"kind": "planted fault",
"text": "Planted fault 'energy spread: full width used as if it were the standard deviation': laws that should break ['info_limit']; accused ['info_limit']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:probe-ignores-spread",
"kind": "planted fault",
"text": "Planted fault 'energy spread does not blur the scanning probe (as in the original)': laws that should break ['probe_blur']; accused ['probe_blur']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:too-quiet",
"kind": "planted fault",
"text": "Planted fault 'the detector records ten times too many electrons': laws that should break ['shot_noise']; accused ['shot_noise']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:same-noise-always",
"kind": "planted fault",
"text": "Planted fault 'noise is that of 400 electrons per square angstrom at every dose': laws that should break ['shot_noise']; accused none; outcome broken once.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:damage-only-when-imaging",
"kind": "planted fault",
"text": "Planted fault 'the beam damages graphene only in TEM and STEM (as in the original)': laws that should break ['damage_any_mode']; accused ['damage_any_mode']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:low-threshold",
"kind": "planted fault",
"text": "Planted fault 'carbon atoms need half the energy to leave graphene': laws that should break ['damage_threshold']; accused ['damage_threshold']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:damage-too-steep",
"kind": "planted fault",
"text": "Planted fault 'damage rises too fast from 200 to 300 kV (as in the original)': laws that should break ['damage_voltage']; accused ['damage_voltage']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:radiolysis-no-voltage",
"kind": "planted fault",
"text": "Planted fault 'beam-sensitive crystals survive the same dose at every voltage': laws that should break ['radiolysis_voltage']; accused ['radiolysis_voltage']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:radiolysis-weak",
"kind": "planted fault",
"text": "Planted fault 'the critical dose follows the speed of the electrons, not its square': laws that should break ['radiolysis_voltage']; accused ['radiolysis_voltage']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:auto-contrast",
"kind": "planted fault",
"text": "Planted fault 'each dark-field image is scaled to its own maximum (as in the original)': laws that should break ['haadf_thickness']; accused ['haadf_thickness']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:thickness-root",
"kind": "planted fault",
"text": "Planted fault 'dark-field signal grows as the fourth root of thickness': laws that should break ['haadf_thickness']; accused ['haadf_thickness']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:z-linear",
"kind": "planted fault",
"text": "Planted fault 'dark-field signal grows as Z instead of Z^1.7': laws that should break ['z_contrast']; accused ['z_contrast']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:z-slightly-steep",
"kind": "planted fault",
"text": "Planted fault 'dark-field signal grows as Z^1.85 instead of Z^1.7': laws that should break none; accused none; outcome not seen.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:long-mean-free-path",
"kind": "planted fault",
"text": "Planted fault 'electrons lose energy 1.6 times too rarely': laws that should break ['eels_thickness']; accused ['eels_thickness']; outcome named.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "P:oxygen-double",
"kind": "planted fault",
"text": "Planted fault 'X-rays from oxygen count double at every zoom': laws that should break none; accused none; outcome not seen.",
"go": {
"tab": "robust",
"sel": "#faultTable"
},
"evidence": null
},
{
"id": "S:0",
"kind": "session",
"text": "Session 'Sealed round 1' (17 logged rows). Sealed answer: each dark-field image is scaled to its own maximum (as in the original); laws that should break ['haadf_thickness']; the agent accused ['haadf_thickness']; right: True.",
"go": {
"tab": "replay",
"session": 0
},
"evidence": null
},
{
"id": "S:1",
"kind": "session",
"text": "Session 'Sealed round 2' (17 logged rows). Sealed answer: dark-field signal grows as the fourth root of thickness; laws that should break ['haadf_thickness']; the agent accused ['haadf_thickness']; right: True.",
"go": {
"tab": "replay",
"session": 1
},
"evidence": null
},
{
"id": "S:2",
"kind": "session",
"text": "Session 'Sealed round 3' (29 logged rows). Sealed answer: nothing was planted; laws that should break none; the agent accused none; right: True.",
"go": {
"tab": "replay",
"session": 2
},
"evidence": null
},
{
"id": "S:3",
"kind": "session",
"text": "Session 'Sealed round 4' (29 logged rows). Sealed answer: nothing was planted; laws that should break none; the agent accused none; right: True.",
"go": {
"tab": "replay",
"session": 3
},
"evidence": null
},
{
"id": "S:4",
"kind": "session",
"text": "Session 'Sealed round 5' (15 logged rows). Sealed answer: heating does nothing to the atoms; laws that should break ['heating']; the agent accused ['heating']; right: True.",
"go": {
"tab": "replay",
"session": 4
},
"evidence": null
},
{
"id": "S:5",
"kind": "session",
"text": "Session 'Sealed round 6' (31 logged rows). Sealed answer: damage rises too fast from 200 to 300 kV (as in the original); laws that should break ['damage_voltage']; the agent accused ['damage_voltage']; right: True.",
"go": {
"tab": "replay",
"session": 5
},
"evidence": null
},
{
"id": "S:6",
"kind": "session",
"text": "Session 'Sealed round 7' (17 logged rows). Sealed answer: dark-field signal grows as the fourth root of thickness; laws that should break ['haadf_thickness']; the agent accused ['haadf_thickness']; right: True.",
"go": {
"tab": "replay",
"session": 6
},
"evidence": null
},
{
"id": "S:7",
"kind": "session",
"text": "Session 'Sealed round 8' (29 logged rows). Sealed answer: X-rays from oxygen count double at every zoom; laws that should break none; the agent accused none; right: True.",
"go": {
"tab": "replay",
"session": 7
},
"evidence": null
},
{
"id": "S:8",
"kind": "session",
"text": "Session 'Open session on TEM-view as supplied' (19 logged rows).",
"go": {
"tab": "replay",
"session": 8
},
"evidence": null
},
{
"id": "S:9",
"kind": "session",
"text": "Session 'Standard audit: TEM-view as supplied' (74 logged rows).",
"go": {
"tab": "replay",
"session": 9
},
"evidence": null
},
{
"id": "S:10",
"kind": "session",
"text": "Session 'Standard audit: the repaired twin' (74 logged rows).",
"go": {
"tab": "replay",
"session": 10
},
"evidence": null
},
{
"id": "T:agent",
"kind": "fact",
"text": "Pre-registered dose test with Claude Sonnet 5.5: on TEM-view as supplied (no shot noise) it chose a dose that works in 0 of 5 runs (doses [0.5, 0.5, 0.5, 0.5, 0.5]); with the referee's report, 5 of 5 (doses [20, 20, 20, 20, 20]); on the repaired twin, 5 of 5.",
"go": {
"tab": "play"
},
"evidence": null
},
{
"id": "T:summary",
"kind": "fact",
"text": "14 laws. TEM-view as supplied breaks 7 of them in the standard audit; the repaired twin breaks 0. 25 planted faults: 18 named, 0 with a false accusation. 8 sealed rounds: the agent named the fault in 5 of the 5 rounds where a law could see it, cleared 2 clean twins, and missed 1 fault that no law looks at. Valency MCP Bond: 16 of 16 sources resolve, 46 calls.",
"go": {
"tab": "robust"
},
"evidence": null
},
{
"id": "T:method",
"kind": "fact",
"text": "How the referee works: the agent proposes experiments; plain code runs them on the twin, logs every result in a hash-chained record before anyone sees it, and applies each law's limits set before testing. A law is BROKEN only when two independent experiments break it; one break is 'broken once', a warning. The page's Verify button recomputes every fingerprint.",
"go": {
"tab": "replay",
"sel": "#bVerify"
},
"evidence": null
},
{
"id": "C:CsUnc",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: CsUnc = 2.326709 mm, standard uncertainty 8.7e-05 mm, read from the TEM focal series.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:Cc",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: Cc = 1.893749 mm, not identifiable on its own: only the focal spread is in the data, and this value is the point on the curve of constant focal spread with the best expected score.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:dE",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: dE = 0.495 eV, not identifiable on its own: only the focal spread is in the data, and this value is the point on the curve of constant focal spread with the best expected score.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:convTEM",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: convTEM = 0.105308 mrad, standard uncertainty 0.00074 mrad, read from the TEM focal series.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:magCal",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: magCal = 0.968706, standard uncertainty 3.6e-06, read from the TEM focal series and the HAADF-STEM image together.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:camLCal",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: camLCal = 1.047043, standard uncertainty 2.3e-05, read from the gold diffraction pattern.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:ellip",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: ellip = 0.033909, standard uncertainty 4.5e-05, read from the gold diffraction pattern.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:ellipAng",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: ellipAng = 24.075°, standard uncertainty 0.038°, read from the gold diffraction pattern.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:sourceSize",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: sourceSize = 0.86227 Å, standard uncertainty 0.00046 Å, read from the HAADF-STEM image.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:scanAspect",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: scanAspect = 1.039591, standard uncertainty 1.9e-05, read from the HAADF-STEM image.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:scanShear",
"kind": "calibration (3.7)",
"text": "Challenge 3.7, mystery-A instrument: scanShear = -0.686°, standard uncertainty 0.0011°, read from the HAADF-STEM image.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7/blob/main/docs/calibration-certificate.md"
},
{
"id": "C:focal_spread",
"kind": "calibration (3.7)",
"text": "Challenge 3.7: focal spread D = 38.828 Å, standard uncertainty 0.18 Å. TEM-view uses Cc and dE only through D, so the images are identical along the curve of constant D; the submitted Cc 1.894 mm and dE 0.495 eV maximise the expected score under a uniform prior; 68 % intervals on the curve: Cc 1.29 to 2.01 mm, dE 0.41 to 1.02 eV.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7#what-the-data-cannot-tell-said-before-fitting"
},
{
"id": "C:fit",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 fit by simulation, pixel by pixel: Poisson deviance per pixel 1.001 for the focal series, 0.9973 for the HAADF image and 0.903 for the diffraction pattern (pure noise gives about 1).",
"go": {
"tab": "calib"
},
"evidence": null
},
{
"id": "C:cache",
"kind": "calibration (3.7)",
"text": "The cache trap found by the 3.7 entry: TEM-view caches projected potentials under a key that rounds the pixel size to 1e-4 Å, so in one session the same settings can give a different image depending on what was simulated before. In the demonstration the misfit at the same settings differs by up to 3047 in deviance between one long-lived process and fresh ones; with a fresh process for every magnification the minimum is at the true value.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7#a-trap-in-the-twin-found-by-our-own-synthetic-test"
},
{
"id": "C:synthetic",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 on 6 synthetic instruments with known answers, scored by the organisers' scorer: totals [81.7, 89.9, 83.6, 81.3, 93.8, 81.1]; the nine identifiable parameters average 98.2 (97.1 with the first version, before the cache trap was found).",
"go": {
"tab": "calib"
},
"evidence": null
},
{
"id": "C:trackb",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 track B, real data: a HAADF video of Si-doped graphene from a Nion UltraSTEM 200 at 100 kV (50 frames, the organisers' challenge 2.2 data): graphene's bonds give a pixel of 0.1582 Å, a field of 8.1 nm rather than the 16 nm label; scan aspect 0.9625 ± 0.0068 and shear -0.772 ± 0.44 degrees from frame to frame; carbon column FWHM 0.807 Å, while TEM-view's is at least 0.864 Å; Si/C Z exponent 1.38 ± 0.04 (842 Si atoms), TEM-view 1.71 to 1.74 at its smallest source size.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7#track-b-on-real-data-the-organisers-own-graphene-video"
},
{
"id": "C:crossexam",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 cross-examination: data made by the repaired twin (six physics fixes), calibrated with TEM-view as shipped: focal spread 93.54 Å against a true 38.83 Å (2.41 times the truth); convTEM 0.005 against 0.105 mrad; source size 1.087 against 0.8624 Å; deviance per pixel TEM 2.35, STEM 1.23.",
"go": {
"tab": "calib"
},
"evidence": null
},
{
"id": "C:crossexam_fix01",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 cross-examination: data made by TEM-view with fix 01 only, calibrated with TEM-view as shipped: focal spread 93.65 Å against a true 38.84 Å (2.41 times the truth); convTEM 0.005 against 0.105 mrad; source size 0.8628 against 0.8625 Å; deviance per pixel TEM 2.34, STEM 1.",
"go": {
"tab": "calib"
},
"evidence": null
},
{
"id": "C:crossexam_fix04",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 cross-examination: data made by TEM-view with fix 04 only, calibrated with TEM-view as shipped: focal spread 38.63 Å against a true 38.84 Å (0.99 times the truth); convTEM 0.107 against 0.105 mrad; source size 1.093 against 0.8625 Å; deviance per pixel TEM 0.994, STEM 1.32.",
"go": {
"tab": "calib"
},
"evidence": null
},
{
"id": "C:crossexam_fix05",
"kind": "calibration (3.7)",
"text": "Challenge 3.7 cross-examination: data made by TEM-view with fix 05 only, calibrated with TEM-view as shipped: focal spread 38.63 Å against a true 38.84 Å (0.99 times the truth); convTEM 0.107 against 0.105 mrad; source size 0.8596 against 0.8625 Å; deviance per pixel TEM 0.994, STEM 1.02.",
"go": {
"tab": "calib"
},
"evidence": null
},
{
"id": "C:crossexam_lesson",
"kind": "calibration (3.7)",
"text": "Calibrating a real microscope with TEM-view as shipped, as the 3.7 cross-examination shows: trust the geometry, not the coherence. The geometry (camera length, ellipticity, magnification, scan distortion) comes back within 2 % of the challenge tolerance. The focal spread comes out far too large and the illumination angle far too small, both because of finding 01 (atoms gain weight). The STEM source size comes out too large because the twin's probe ignores chromatic blur (finding 04). A deviance per pixel well above 1 on data of known noise is the warning sign. On real data (track B, graphene) the lattice fixes the scale and the scan distortion, but TEM-view cannot match the microscope's sharpness or its Si/C contrast at any setting.",
"go": {
"tab": "calib"
},
"evidence": "https://github.com/tammy357/microscopy-challenge-3.7#cross-examination-what-a-calibration-with-this-twin-gets-wrong-track-b-by-simulation"
}
]
};
