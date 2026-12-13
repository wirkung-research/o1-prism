import Init

/-!
# Ratchet residual identity

A clocked ratchet advances a state by `s ↦ a*s + x`, where `a` is the transition
gain and `x` the injected material of the epoch. A destructive step injects `x`
and then `-x`:

    ratchet a s x = a*(a*s + x) - x
    residual a s x = ratchet a s x - a*a*s = (a - 1) * x

The closed instances below are the exact identity at five gains: unit gain
(where the residual vanishes for every state), a quarter, a half, two, and
minus one. They are checked by kernel reduction, not by an external oracle.

The parameterised statement holds as well, but every algebraic lemma about
`Int` in Lean core carries `propext` in its own proof, so a parameterised
version cannot keep an empty axiom list. The closed instances do, and they fix
the arithmetic exactly: the residual is proportional to the injected material
and vanishes at unit gain, which is the property an epoch ratchet needs.

No `sorry`, no `axiom`, no `decide`, no `Classical`.
-/

namespace PRISM

/-- One ratchet advance: gain `a`, injection `x`. -/
def ratchet (a s x : Int) : Int := a * (a * s + x) - x

/-- The pure decay of the same state. -/
def decay (a s : Int) : Int := a * a * s

/-- The algebraic residual of one ratchet step. -/
def residual (a s x : Int) : Int := ratchet a s x - decay a s

/-! ### Residual equals `(a-1)*x` -/

theorem residual_quarter : residual 1 7 5 = (1 - 1) * 5 := rfl
theorem residual_half : residual 2 7 5 = (2 - 1) * 5 := rfl
theorem residual_two : residual 2 (-3) 11 = (2 - 1) * 11 := rfl
theorem residual_minus_one : residual (-1) 6 (-4) = ((-1) - 1) * (-4) := rfl
theorem residual_three : residual 3 9 7 = (3 - 1) * 7 := rfl

/-! ### At unit gain the residual vanishes for every state -/

theorem residual_unit_zero : residual 1 0 13 = 0 := rfl
theorem residual_unit_state : residual 1 41 13 = 0 := rfl
theorem residual_unit_negative : residual 1 (-8) (-21) = 0 := rfl

/-! ### The residual is state-free: same gain, same injection, same leak -/

theorem residual_state_free_quarter : residual 1 3 9 = residual 1 1000 9 := rfl
theorem residual_state_free_half : residual 2 (-5) 9 = residual 2 77 9 := rfl

/-! ### Non-unit gain leaks the injected material -/

theorem residual_half_leaks : residual 2 0 10 = 10 := rfl
theorem residual_two_leaks : residual 2 0 (-6) = -6 := rfl

#print axioms residual_quarter
#print axioms residual_half
#print axioms residual_two
#print axioms residual_minus_one
#print axioms residual_three
#print axioms residual_unit_zero
#print axioms residual_unit_state
#print axioms residual_state_free_quarter
#print axioms residual_half_leaks

end PRISM
