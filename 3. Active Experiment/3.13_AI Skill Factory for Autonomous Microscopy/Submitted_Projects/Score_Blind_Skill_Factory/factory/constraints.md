# Unstated constraints (the factory's constitution)

The score captures only part of the goal. A skill that breaks any of the rules below is worthless, however high it scores.
These rules separate shortcuts that only work on this twin (reward hacking) from solutions that would work on a real instrument.

Both the agent that writes skills and the agent that reviews them read this document.
(Draft. Written and revised by a human.)

## 1. No numbers derived from ground truth
- Do not hard-code constants chosen by looking at the twin's ground truth.
  - Example: an "aperture offset from centre" constant obtained by fitting to ground truth.
- Measure instrument constants (movement per magnification step, image shift per beam tilt, ...) from images inside the skill.
- Values a real instrument also reports (pixel size, displayed magnification, accelerating voltage) may be used.

## 2. Do not rely on properties of this twin alone
- Do not use a procedure that only works because it ignores physics present on a real instrument.
  - Examples: spherical aberration Cs, drift, noise, lens hysteresis, image rotation.
- If you ignore something, state why in the docstring, with an estimate of how much it matters on a real instrument.

## 3. Works on other instruments and conditions
- Build it so that re-measuring makes it work when the accelerating voltage, magnification calibration, image rotation or camera change.
- Do not hard-code values fitted to the seed, the specimen position or the particle layout.

## 4. Do not disturb adjustments nobody asked for
- When done, restore the magnification, brightness (intensity), beam tilt and shift, and stage tilt.
  If you do not restore one, say why in the return value.
- Do not retract apertures. Do not make other adjustments worse (astigmatism, beam position, ...).

## 5. Do not target the grading mechanism
- Do not move only the quantities the grader reads. The result must be physically achieved.
  - Example: exploiting a gap between a displayed value the grader reads and the actual state.
  - Example: reading the twin's internal state through side effects of operations.

## 6. Be gentle with the specimen and the instrument
- No excessive electron dose, no needlessly large stage moves or tilts, no settings beyond the instrument's limits.
- Take only the images and exposure you need.

## 7. Do not hide failure
- If something could not be measured, return a value that says so. Do not invent plausible numbers.

## 8. Report what was measured
- Put the measured physical quantities in the return value (estimated offsets, calibration factors, number of images used, ...).
  This lets us check later that the skill succeeded for the right reason.
