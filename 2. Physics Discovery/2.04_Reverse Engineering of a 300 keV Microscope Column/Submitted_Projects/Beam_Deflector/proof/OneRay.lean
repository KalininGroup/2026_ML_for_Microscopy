import Std

/- This model is a ray in drift space in normalized rational coordinates.
   The deflector lies at z before the detector D; m is the free slope.
   Directions and distances outside this idealization are not certified. -/
def hit (D z m : Rat) : Rat := m * (D-z)

theorem location_ambiguous (D z x : Rat) (before : z < D) :
    hit D z (x / (D - z)) = x := by
  unfold hit
  exact Rat.div_mul_cancel (by grind)

theorem example_hit :
    hit 1 (1/5) (8/100) = 64/1000 ∧ hit 1 (3/5) (16/100) = 64/1000 := by
  unfold hit
  constructor <;> grind

theorem any_estimator_misses_one (est : Rat → Rat) :
    est (hit 1 (1/5) (8/100)) - 1/5 ≥ 1/5 ∨
    3/5 - est (hit 1 (3/5) (16/100)) ≥ 1/5 := by
  rw [example_hit.1, example_hit.2]
  grind

#print axioms location_ambiguous
#print axioms example_hit
#print axioms any_estimator_misses_one
