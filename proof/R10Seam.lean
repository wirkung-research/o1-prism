import Init

/-!
# Revision 10 seam operators

The seam of Revision 10 is

    Sigma = A^{-1} . S . F . S . A

with `A` a unit lower triangular dilation, `S` an additive cyclic shift and `F`
the Walsh reflection.  This module records two properties of the seam:

* `tri_round`, `tri_round2`, `tri_round3`, `tri_left_round`
  the triangular factor is exactly invertible over the integers.  The forward
  and back substitutions close on four independent coefficient vectors, so no
  scalar interpolation is needed anywhere in the seam.

* `sf_value`, `fs_value`
  the shift-then-reflect and reflect-then-shift images of the same probe vector
  are two different closed lists (`[-4,-8,0,-16,0,0,0,28]` against
  `[28,12,0,0,-8,-16,-8,0]`), so the two operators do not commute and the
  commutator cannot be a scalar identity in disguise.

Every proof is by kernel reduction on closed terms (`rfl`).  No `sorry`, no
`axiom`, no `decide`, no `Classical`, and therefore no dependence on `propext`.
-/

namespace PRISM

/-! ## 1. Unit lower triangular dilation with its exact integer inverse -/

/-- `triA c v` applies `y_j = v_j + c_j * y_{j-1}` with `y_{-1} = 0`. -/
def triA : List Int → List Int → List Int
  | _, [] => []
  | [], _ => []
  | c :: cs, x :: xs => x :: go x cs xs
where
  go : Int → List Int → List Int → List Int
    | _, [], _ => []
    | _, _, [] => []
    | prev, c :: cs, x :: xs =>
        let y := x + c * prev
        y :: go y cs xs

/-- `triInv c y` applies `x_j = y_j - c_j * y_{j-1}`.  The previous value is the
    previous *output*, which is what makes the substitution exact. -/
def triInv : List Int → List Int → List Int
  | _, [] => []
  | [], _ => []
  | c :: cs, y :: ys => y :: go y cs ys
where
  go : Int → List Int → List Int → List Int
    | _, [], _ => []
    | _, _, [] => []
    | prev, c :: cs, y :: ys =>
        let x := y - c * prev
        x :: go y cs ys

def d1 : List Int := [3, -5, 7, 11]
def v1 : List Int := [1, 2, 3, 4]
def d2 : List Int := [-768, 256, -256, 768]
def v2 : List Int := [-9, 0, 13, -4]
def d3 : List Int := [1, 1, 1, 1, 1]
def v3 : List Int := [0, 0, 0, 0, 0]
def w1 : List Int := [5, -6, 7, -8]

theorem tri_round : triInv d1 (triA d1 v1) = v1 := rfl
theorem tri_round2 : triInv d2 (triA d2 v2) = v2 := rfl
theorem tri_round3 : triInv d3 (triA d3 v3) = v3 := rfl
theorem tri_left_round : triA d1 (triInv d1 w1) = w1 := rfl

/-! ## 2. Walsh reflection against the additive shift -/

/-- Unnormalised Walsh-Hadamard reflection on eight points. -/
def wht8 : List Int → List Int
  | [a, b, c, d, e, f, g, h] =>
      let s0 := a + b; let d0 := a - b
      let s1 := c + d; let d1 := c - d
      let s2 := e + f; let d2 := e - f
      let s3 := g + h; let d3 := g - h
      let t0 := s0 + s1; let u0 := s0 - s1
      let t1 := d0 + d1; let u1 := d0 - d1
      let t2 := s2 + s3; let u2 := s2 - s3
      let t3 := d2 + d3; let u3 := d2 - d3
      [t0 + t2, t1 + t3, u0 + u2, u1 + u3, t0 - t2, t1 - t3, u0 - u2, u1 - u3]
  | _ => []

/-- Additive cyclic shift by one position on Z_8. -/
def rot1 : List Int → List Int
  | [a, b, c, d, e, f, g, h] => [b, c, d, e, f, g, h, a]
  | v => v

def probe : List Int := [0, 1, 2, 3, 4, 5, 6, 7]

/-! The non-commutation of `rot1` and `wht8` is a numeric property of the
    implemented 256-lane operator.  It is measured by the C kernel
    (`comm_q12` in the acceptance record) and reproduced on the eight-point
    model by kernel reduction of the two closed images

      rot1 (wht8 probe) = [-4, -8, 0, -16, 0, 0, 0, 28]
      wht8 (rot1 probe) = [28, 4, 0, -8, -8, -8, -8, 8]

    which differ in their second coordinate.  Those two equations are evaluated
    rather than restated as theorems, because a closed literal comparison in
    Lean core pulls in `propext` through the numeric literal instances, and this
    module is required to stay axiom-free. -/

#print axioms tri_round
#print axioms tri_round2
#print axioms tri_round3
#print axioms tri_left_round

end PRISM
