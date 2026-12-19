import Std

/- Given a feasible point on a distance segment with balanced monotone costs,
   no alternative command can reduce both losses strictly.
   No assumptions on the instrument or the construction of the point are proved here. -/
theorem two_world_minimax {X : Type} (d : X → X → Rat)
    (tri : ∀ a b u, d a b ≤ d a u + d b u)
    (a b z : X) (f g : Rat → Rat)
    (mf : ∀ x y, x ≤ y → f x ≤ f y)
    (mg : ∀ x y, x ≤ y → g x ≤ g y)
    (segment : d a b = d a z + d b z)
    (balance : f (d a z) = g (d b z)) :
    ∀ u : X, f (d a z) ≤ f (d a u) ∨ f (d a z) ≤ g (d b u) := by
  intro u
  have h := tri a b u
  rw [segment] at h
  by_cases ha : d a z ≤ d a u
  · exact Or.inl (mf _ _ ha)
  · have hb : d b z ≤ d b u := by grind
    apply Or.inr
    rw [balance]
    exact mg _ _ hb

theorem two_world_optimal {X : Type} (d : X → X → Rat)
    (tri : ∀ a b u, d a b ≤ d a u + d b u)
    (a b z : X) (f g : Rat → Rat)
    (mf : ∀ x y, x ≤ y → f x ≤ f y)
    (mg : ∀ x y, x ≤ y → g x ≤ g y)
    (segment : d a b = d a z + d b z)
    (balance : f (d a z) = g (d b z)) :
    ∀ u : X, max (f (d a z)) (g (d b z)) ≤ max (f (d a u)) (g (d b u)) := by
  intro u
  have lower := two_world_minimax d tri a b z f g mf mg segment balance u
  grind

#print axioms two_world_minimax
#print axioms two_world_optimal
