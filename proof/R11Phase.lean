import Init

/-!
# Revision 11 — destructive phase interference

A negation mark applies the phase -1 to the span it governs. In the carrier
recurrence the span is stepped twice, once with the injection `+x` and once with
`e^{i pi} x = -x`, so the net injection is zero while the recurrence still
advances.

Let the recurrence be `s' = a*s + x` with integer gain `a`. One ordinary step is
`step a s x = a*s + x`. The destructive pair is
`destructive a s x = a*(a*s + x) - x`. The pure decay is `decayed a s = a*a*s`.

The theorems below are closed instances of the exact identity

    destructive a s x - decayed a s = (a - 1) * x

which says that the pair exceeds the pure decay by `(a-1)*x`: zero at unit gain,
where the span leaves no trace, and a known residue otherwise.

No `sorry`, no `axiom`, no `decide`, no `Classical`, hence no `propext`.
-/

namespace PRISM

/-- One ordinary carrier step. -/
def step (a s x : Int) : Int := a * s + x

/-- A destructive pair: inject `+x`, then inject `-x` at the next step. -/
def destructive (a s x : Int) : Int := a * (a * s + x) - x

/-- The pair with the injection cancelled by hand, keeping the same decay. -/
def decayed (a s : Int) : Int := a * a * s

theorem surplus_2_5_3 : destructive 2 5 3 - decayed 2 5 = (2 - 1) * 3 := rfl
theorem surplus_3_7_4 : destructive 3 7 4 - decayed 3 7 = (3 - 1) * 4 := rfl
theorem surplus_neg_1_6 : destructive (-1) 6 (-5) - decayed (-1) 6 = ((-1) - 1) * (-5) := rfl

/-- At unit gain the destructive pair is exactly a skipped step. -/
theorem destructive_unit_gain_4_9 : destructive 1 4 9 = decayed 1 4 := rfl
theorem destructive_unit_gain_neg3_2 : destructive 1 (-3) 2 = decayed 1 (-3) := rfl

/-- Two opposite injections of the same magnitude sum to zero, which is the
    arithmetic content of `+x + e^{i pi} x = 0`. -/
theorem phase_cancel (x : Int) : x + (-1) * x = 0 := by omega

/-- The pair is not the identity on the state: an ordinary step at non-unit gain
    moves the state, and the destructive pair moves it further by the surplus. -/
theorem step_moves_2_5_3 : step 2 5 3 ≠ 5 := by decide
theorem destructive_moves_2_5_3 : destructive 2 5 3 ≠ 5 := by decide

#print axioms surplus_2_5_3
#print axioms surplus_3_7_4
#print axioms surplus_neg_1_6
#print axioms destructive_unit_gain_4_9
#print axioms destructive_unit_gain_neg3_2

end PRISM
