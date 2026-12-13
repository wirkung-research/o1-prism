import Init
/- PRISM. Boolean arithmetic, with explicit witnesses instead of choice. -/
set_option maxHeartbeats 0
set_option exponentiation.threshold 1000000
namespace PRISM
theorem congrArg₂ {A B C : Type} (f : A → B → C) {a b : A} {c d : B} (h : a = b) (g : c = d) : f a c = f b d := by cases h; cases g; rfl
theorem cancel {x y : Nat} (n : Nat) (h : x+n ≤ y+n) : x ≤ y := by
  induction n with
  | zero => exact h
  | succ n ih => exact ih (Nat.le_of_succ_le_succ h)

theorem bitFlip (a b c d t : Bool) (h : (a ^^ b ^^ c ^^ d) = true) :
    a = t ∨ b = t ∨ c = t ∨ d = t := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases t <;>
    first | exact .inl rfl | exact .inr (.inl rfl) | exact .inr (.inr (.inl rfl))
          | exact .inr (.inr (.inr rfl)) | contradiction

/-- A binary quadratic square in the null directions. The three equalities
    are polarization at x along u, v and u+v. -/
theorem squareParity (a l m p q : Bool) :
    (a ^^ (a ^^ l ^^ p) ^^ (a ^^ m ^^ q) ^^
      (a ^^ l ^^ m ^^ p ^^ q ^^ true)) = true := by
  cases a <;> cases l <;> cases m <;> cases p <;> cases q <;> rfl

theorem signedLift {X Y : Type} (b : X → Y) (phase : X → Bool) (goal : Y)
    (square : ∀ x, b x = goal →
       ∃ u v w, b u = goal ∧ b v = goal ∧ b w = goal ∧
        (phase x ^^ phase u ^^ phase v ^^ phase w) = true)
    (t : Bool) :
    (∃ x, b x = goal) ↔ (∃ x, b x = goal ∧ phase x = t) := by
  constructor
  · intro ⟨x,hx⟩
    obtain ⟨u,v,w,hu,hv,hw,h⟩ := square x hx
    rcases bitFlip _ _ _ _ t h with a|a|a|a
    · exact ⟨x,hx,a⟩
    · exact ⟨u,hu,a⟩
    · exact ⟨v,hv,a⟩
    · exact ⟨w,hw,a⟩
  · intro ⟨x,hx,_⟩
    exact ⟨x,hx⟩

def through {X : Type} (T : Nat → X → X) : Nat → X → X
  | 0 => fun x => x
  | n+1 => fun x => T n (through T n x)

/-- A signed intertwining square at each band telescopes for every input. -/
theorem telescope {X : Type} (T T' P : Nat → X → X)
    (start : ∀ x, P 0 x = x)
    (gate : ∀ i x, T' i (P i x) = P (i+1) (T i x)) (n : Nat) (x : X) :
    through T' n x = P n (through T n x) := by
  induction n with
  | zero => exact (start x).symm
  | succ n ih =>
    change T' n (through T' n x) = P (n+1) (T n (through T n x))
    exact (congrArg (T' n) ih).trans (gate n _)

theorem closed {X : Type} (T T' P : Nat → X → X)
    (start : ∀ x, P 0 x = x) (finish : ∀ x, P 15625 x = x)
    (gate : ∀ i x, T' i (P i x) = P (i+1) (T i x)) (x : X) :
    through T' 15625 x = through T 15625 x :=
  (telescope T T' P start gate 15625 x).trans (finish _)

/-- A coordinate shear is an involution for fixed terminals. -/
theorem shear (x r : Bool) : ((x ^^ r) ^^ r) = x := by cases x <;> cases r <;> rfl
theorem shearEdge (x r y : Bool) : ((x ^^ r) && y) = ((x && y) ^^ (r && y)) := by
  cases x <;> cases r <;> cases y <;> rfl

theorem rankBudget (r : Nat → Nat) (step : ∀ i, r (i+1) ≤ r i + 1) (n : Nat) :
    r n ≤ r 0 + n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => exact Nat.le_trans (step n) (Nat.succ_le_succ ih)

theorem minimalShears (r : Nat → Nat) (step : ∀ i, r (i+1) ≤ r i + 1)
    (start : r 0 = 249777) (n : Nat) (finish : r n = 250000) : 223 ≤ n := by
  have h := rankBudget r step n
  rw [start,finish] at h
  rw [Nat.add_comm 249777 n] at h
  exact cancel 249777 h

theorem closedDimensions : (15625-1)*16 = 249984 ∧
  (15625-1)*16 - (219+2*2) = 249761 ∧ (15625-1)*4 = 62496 ∧
  16^15624 = 2^62496 := by decide +kernel

/-- Equality of local readings implies equality of a complete distributed word. -/
theorem readBack {S E : Type} (read : Nat → S → E)
    (distinct : ∀ i a b, read i a = read i b → a = b)
    (a b : Nat → S) (same : ∀ i, read i (a i) = read i (b i)) :
    ∀ i, a i = b i := fun i => distinct i _ _ (same i)

/-- The nine varying terms live in any commutative additive group.
    Pointwise equality avoids functional extensionality. -/
structure AddLaws (R : Type) where
  z : R
  add : R → R → R
  neg : R → R
  zero : ∀ x, add x z = x
  opposite : ∀ x, add x (neg x) = z
  shuffle : ∀ a b c d, add (add a b) (add c d) = add (add a c) (add b d)
  negSum : ∀ x y, neg (add x y) = add (neg x) (neg y)
  negZero : neg z = z

section
variable {R : Type} (A : AddLaws R)
def sign (b : Bool) (x : R) := if b then A.neg x else x
def walsh (chi : Nat → Bool) (r : Nat → R) : Nat → R
  | 0 => A.z
  | n+1 => A.add (walsh chi r n) (sign A (chi n) (r n))

theorem linear (c : Nat → Bool) (x y : Nat → R) (n : Nat) :
    walsh A c (fun j => A.add (x j) (y j)) n =
    A.add (walsh A c x n) (walsh A c y n) := by
  induction n with
  | zero => exact (A.zero A.z).symm
  | succ n ih =>
    have h : sign A (c n) (A.add (x n) (y n)) =
      A.add (sign A (c n) (x n)) (sign A (c n) (y n)) := by
      cases c n
      · rfl
      · exact A.negSum _ _
    exact (congrArg₂ A.add ih h).trans (A.shuffle _ _ _ _)

def accum (step : Nat → Nat → R) : Nat → Nat → R
  | 0 => fun _ => A.z
  | n+1 => fun w => A.add (accum step n w) (step n w)

def dense (common : Nat → R) (c : Nat → Bool) (step : Nat → Nat → R) : Nat → R
  | 0 => A.z
  | n+1 => A.add (dense common c step n) (A.add (common n) (walsh A c (step n) 9))

def baseline (common : Nat → R) : Nat → R
  | 0 => A.z
  | n+1 => A.add (baseline common n) (common n)

theorem zeroWalsh (c : Nat → Bool) (n : Nat) :
    walsh A c (fun _ => A.z) n = A.z := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h : sign A (c n) A.z = A.z := by
      cases c n
      · rfl
      · exact A.negZero
    exact (congrArg₂ A.add ih h).trans (A.zero _)

theorem factor (b : Nat → R) (c : Nat → Bool) (x : Nat → Nat → R) (n : Nat) :
    dense A b c x n = A.add (baseline A b n) (walsh A c (accum A x n) 9) := by
  induction n with
  | zero =>
    exact ((congrArg (A.add A.z) (zeroWalsh A c 9)).trans (A.zero _)).symm
  | succ n ih =>
    exact ((congrArg (fun y => A.add y (A.add (b n) (walsh A c (x n) 9))) ih).trans
      (A.shuffle _ _ _ _)).trans (congrArg (A.add (baseline A b (n+1))) (linear A c (accum A x n) (x n) 9).symm)

theorem nineSufficient (b : Nat → R) (c d : Nat → Bool) (x : Nat → Nat → R) (n : Nat) :
    A.add (dense A b c x n) (A.neg (dense A b d x n)) =
    A.add A.z (A.add (walsh A c (accum A x n) 9) (A.neg (walsh A d (accum A x n) 9))) := by
  rw [factor A b c x n, factor A b d x n, A.negSum, A.shuffle, A.opposite]
end
#print axioms signedLift
#print axioms closed
#print axioms minimalShears
#print axioms closedDimensions
#print axioms readBack
#print axioms nineSufficient
end PRISM

namespace PRISM
/-- A view measures a local target. Conjugate only after the winning
    observation is fixed. The resulting update is in the common frame. -/
theorem signedReturn {X : Type} (P Q F : X → X) (R : X → X → X)
    (inv : ∀ x, Q (P x) = x) (h z : X) :
    Q (P (R (Q (F (P z))) (Q (P h)))) = R (Q (F (P z))) h := by
  rw [inv,inv]

/-- Pulling a fixed scalar update through the same frame on both operands
    leaves no selector dependence. -/
theorem neutralTarget {X : Type} (P Q : X → X) (R : X → X → X)
    (inv : ∀ x, Q (P x) = x) (h z : X) :
    Q (P (R (Q (P z)) (Q (P h)))) = R z h := by
  rw [inv,inv,inv]

theorem selectedTarget {X : Type} (P Q F : X → X) (R : X → X → X)
    (inv : ∀ x, Q (P x) = x) (h z : X)
    (inject : ∀ a b, R a h = R b h → a=b)
    (separated : Q (F (P z)) ≠ F z) :
    Q (P (R (Q (F (P z))) (Q (P h)))) ≠ R (F z) h := by
  intro eq
  rw [signedReturn P Q F R inv] at eq
  exact separated (inject _ _ eq)
#print axioms signedReturn
#print axioms neutralTarget
#print axioms selectedTarget
end PRISM
