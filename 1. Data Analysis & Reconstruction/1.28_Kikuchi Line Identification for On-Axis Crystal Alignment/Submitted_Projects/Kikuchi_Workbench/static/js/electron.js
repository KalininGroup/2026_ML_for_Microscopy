/* Relativistic electron wavelength and Bragg angle. DOM-free. */
(function (KV) {
  'use strict';
  // CODATA 2018 exact / recommended values, SI units.
  const PLANCK = 6.62607015e-34, MASS = 9.1093837015e-31, CHARGE = 1.602176634e-19, LIGHT = 299792458;

  /** Wavelength in angstrom for an accelerating voltage in kV:
   *  lambda = h / sqrt(2 m0 e V (1 + e V / (2 m0 c^2))). */
  function wavelength(kV) {
    const E = CHARGE * kV * 1e3;
    return (PLANCK / Math.sqrt(2 * MASS * E * (1 + E / (2 * MASS * LIGHT * LIGHT)))) * 1e10;
  }

  /** Bragg angle theta_B in radians, asin(lambda / (2 d)); NaN if lambda > 2 d. */
  function braggAngle(d, kV) {
    const s = wavelength(kV) / (2 * d);
    return s <= 1 ? Math.asin(s) : NaN;
  }

  KV.electron = { wavelength, braggAngle, constants: { PLANCK, MASS, CHARGE, LIGHT } };
})(window.KV = window.KV || {});
