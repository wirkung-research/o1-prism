import Init
set_option maxHeartbeats 0
namespace Seam
-- Terminal phases and cocycle sign, one coordinate; XOR-reduce over the 8 wires.
theorem transferPhase (a b c x y q w : Bool) :
 ((q ^^ ((x && b) ^^ (y && c))) ^^ (y && w)) =
 ((q ^^ (a && b)) ^^ ((x ^^ a) && b) ^^ ((w ^^ c) && y)) := by
 cases a <;> cases b <;> cases c <;> cases x <;> cases y <;> cases q <;> cases w <;> rfl
-- Polarization of an edge, including the constant term carried by a signed lift.
theorem polarEdge (x y a b : Bool) :
  ((x ^^ a) && (y ^^ b)) =
  ((x && y) ^^ (x && b) ^^ (a && y) ^^ (a && b)) := by
 cases x <;> cases y <;> cases a <;> cases b <;> rfl

theorem squareSolve (a b c goal : Bool) :
  ∃ x y : Bool, (a ^^ (x && b) ^^ (y && c) ^^ (x && y)) = goal := by
 cases a <;> cases b <;> cases c <;> cases goal <;>
   first | exact ⟨false,false,rfl⟩ | exact ⟨true,false,rfl⟩ | exact ⟨false,true,rfl⟩ | exact ⟨true,true,rfl⟩

theorem signedFiber {X Y : Type} (terminal : X → Y) (q : X → Bool) (t : Y)
  (orbit : X → Bool → Bool → X)
  (fix : ∀ u a b, terminal (orbit u a b) = terminal u)
  (adjacent : ∀ u, ∃ l r, ∀ x y, q (orbit u x y) =
     (q u ^^ (x && l) ^^ (y && r) ^^ (x && y))) (sign : Bool) :
  (∃ x, terminal x = t ∧ q x = sign) ↔ (∃ x, terminal x = t) := by
 constructor
 · intro ⟨u,h,_⟩; exact ⟨u,h⟩
 · intro ⟨u,h⟩
   obtain ⟨l,r,coef⟩ := adjacent u
   obtain ⟨x,y,k⟩ := squareSolve (q u) l r sign
   exact ⟨orbit u x y,(fix u x y).trans h,(coef x y).trans k⟩

-- The only two component sizes in the residual system are one and two.
def two (a b x y : Bool) := (a && x) ^^ (b && y)
theorem twoPivot (a b c d : Bool) (det : two a b d c = true) (x y : Bool) :
    two a b (two d b x y) (two c a x y) = x ∧
    two c d (two d b x y) (two c a x y) = y := by
 cases a <;> cases b <;> cases c <;> cases d <;> cases x <;> cases y <;>
  first | contradiction | exact ⟨rfl,rfl⟩
theorem onePivot (residual y : Bool) : ((residual ^^ y) ^^ y) = residual := by
 cases residual <;> cases y <;> rfl

-- Replace the summed interior bit by its XOR with a terminal. The
-- equality is pointwise in the external variables and uses no division.
theorem signedShear {R : Type} (sum : R → R → R) (comm : ∀ x y, sum x y=sum y x)
    (t : Bool) (k : Bool → R) :
    sum (k (false ^^ t)) (k (true ^^ t)) = sum (k false) (k true) := by
 cases t
 · rfl
 · exact comm _ _

-- A rank-one change can increase the generated span by at most one vector:
-- every new combination has the old result or its translate by that vector.
theorem rankOne {V : Type} (plus : V → V → V) (flip : V → V)
    (move : ∀ x y, plus x (flip y)=flip (plus x y)) (x y : V) (on : Bool) :
    plus x (if on then flip y else y) = if on then flip (plus x y) else plus x y := by
 cases on
 · rfl
 · exact move x y

-- A finite family of independently selectable words gives an injective
-- tuple of observations when the readouts decode pointwise.
theorem joint {I S Y : Type} (read : I → S → Y) (decode : I → Y → S)
 (leftInverse : ∀ i w, decode i (read i w) = w)
 (path : I → S) (i : I) : decode i (read i (path i)) = path i :=
 leftInverse _ _
-- Signed conjugation of a four-bit character and cancellation on the through path.
theorem projective (x z a b : Bool) :
 ((a && b) ^^ (z && a) ^^ (b && (x ^^ a))) = ((z && a) ^^ (x && b)) := by
 cases x <;> cases z <;> cases a <;> cases b <;> rfl
#print axioms transferPhase
#print axioms signedFiber
#print axioms twoPivot
#print axioms signedShear
#print axioms rankOne
#print axioms joint
#print axioms projective
end Seam
namespace Seam
/- Each pair of equations acts on a separate pair of reserved bits.
   Once all other coordinates are fixed, its RHS is arbitrary. -/
structure Pivot where
 a : Bool
 b : Bool
 c : Bool
 d : Bool
 good : two a b d c = true
def applyPair (p : Pivot) (x : Bool × Bool) :=
 (two p.a p.b x.1 x.2, two p.c p.d x.1 x.2)
def solvePair (p : Pivot) (y : Bool × Bool) :=
 (two p.d p.b y.1 y.2, two p.c p.a y.1 y.2)
theorem pairInverse (p : Pivot) (y : Bool × Bool) : applyPair p (solvePair p y) = y := by
  obtain ⟨x,y⟩:=y
  obtain ⟨u,v⟩:=twoPivot _ _ _ _ p.good x y
  exact Prod.ext u v
theorem pairUnique (p : Pivot) (x : Bool × Bool) : solvePair p (applyPair p x) = x := by
  obtain ⟨a,b,c,d,h⟩:=p
  obtain ⟨s,t⟩:=x
  have inv : two d b a c = true := by
    cases a <;> cases b <;> cases c <;> cases d <;> first | rfl | contradiction
  obtain ⟨u,v⟩:=twoPivot _ _ _ _ inv s t
  exact Prod.ext u v

/-- Solve one block system, covering an arbitrary RHS function of the
    unreserved bits. Uniqueness is pointwise to avoid function extensionality. -/
theorem completePath {Free : Type}
 (one : Free → Fin 211 → Bool) (rhs : Free → Fin 6 → Bool × Bool)
 (pivot : Fin 6 → Pivot) (x : Free) :
 ∃ (s : Fin 211 → Bool) (d : Fin 6 → Bool × Bool),
    (∀ i, s i = one x i) ∧ (∀ j, applyPair (pivot j) (d j) = rhs x j) ∧
    (∀ (t : Fin 211 → Bool) (e : Fin 6 → Bool × Bool),
     (∀ i, t i = one x i) → (∀ j, applyPair (pivot j) (e j) = rhs x j) →
     (∀ i, t i = s i) ∧ (∀ j, e j = d j)) := by
  refine ⟨one x,fun j => solvePair (pivot j) (rhs x j),fun _ => rfl,fun _ => pairInverse _ _,?_⟩
  intro t e h k
  refine ⟨h,?_⟩
  intro j
  exact (pairUnique (pivot j) (e j)).symm.trans (congrArg (solvePair (pivot j)) (k j))

theorem dimensionCount :
  (211+6*2 = 223) ∧ (249761+211+6*2 = 249984) ∧
  (15404*16+219*15+2*14 = 249777) ∧ (249777+223=15625*16) := ⟨rfl,rfl,rfl,rfl⟩

/-- A row shear can generate at most two translates of the previous image.
    This is a covering bound, and does not assume rank growth per step. -/
def Switches : Nat → Type
  | 0 => Unit
  | k+1 => Bool × Switches k
def cover {A : Type} (shift : Nat → A → A) (base : A) : (n : Nat) → Switches n → A
  | 0, _ => base
  | k+1, bits =>
     let prev := cover shift base k bits.2
     if bits.1 then shift k prev else prev

theorem covered {A : Type} (shift : Nat → A → A) (path : Nat → A)
  (step : ∀ i, path (i+1) = path i ∨ path (i+1) = shift i (path i)) (n : Nat) :
  ∃ bits, path n = cover shift (path 0) n bits := by
  induction n with
  | zero => exact ⟨(),rfl⟩
  | succ k ih =>
    obtain ⟨bits,eq⟩:=ih
    cases step k with
    | inl h => exact ⟨(false,bits),h.trans eq⟩
    | inr h => exact ⟨(true,bits),h.trans (congrArg (shift k) eq)⟩
#print axioms completePath
#print axioms dimensionCount
#print axioms covered
end Seam
