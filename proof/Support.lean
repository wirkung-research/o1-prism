import Init
set_option maxHeartbeats 0
set_option maxRecDepth 8192
namespace PRISM
structure Word where
  a : Bool
  b : Bool
  c : Bool
  d : Bool

def zero : Word := ⟨false,false,false,false⟩
def dot (u v : Word) : Bool :=
  ((u.a && v.a) ^^ (u.b && v.b)) ^^ ((u.c && v.c) ^^ (u.d && v.d))
def word (i : Nat) : Word :=
  ⟨i%2 == 1, (i/2)%2 == 1,(i/4)%2 == 1,(i/8)%2 == 1⟩
def nz (i : Word) := i.a || i.b || i.c || i.d
def fits (x y z p : Word) :=
  nz p && (!dot x p) && (!dot y p) && (!dot z p)
def pick (x y z : Word) : Nat → Word
  | 0 => zero
  | k+1 => if fits x y z (word (k+1)) then word (k+1) else pick x y z k
def allW (f : Word → Bool) : Bool :=
  (f (word 0) && f (word 1) && f (word 2) && f (word 3)) &&
  (f (word 4) && f (word 5) && f (word 6) && f (word 7)) &&
  (f (word 8) && f (word 9) && f (word 10) && f (word 11)) &&
  (f (word 12) && f (word 13) && f (word 14) && f (word 15))
theorem inst (f : Word → Bool) (h : allW f = true) (w : Word) : f w = true := by
  obtain ⟨a,b,c,d⟩ := w
  unfold allW at h
  have pair {x y : Bool} (h : (x && y) = true) : x = true ∧ y = true := by
    cases x <;> cases y <;> first | contradiction | exact ⟨rfl,rfl⟩
  have split {i j k l : Bool} (h : (i && j && k && l)=true) :
      i=true ∧ j=true ∧ k=true ∧ l=true :=
    ⟨(pair (pair (pair h).1).1).1,(pair (pair (pair h).1).1).2,(pair (pair h).1).2,(pair h).2⟩
  obtain ⟨p,q,r,s⟩ := split h
  obtain ⟨h0,h1,h2,h3⟩ := split p
  obtain ⟨h4,h5,h6,h7⟩ := split q
  obtain ⟨h8,h9,h10,h11⟩ := split r
  obtain ⟨h12,h13,h14,h15⟩ := split s
  cases a <;> cases b <;> cases c <;> cases d <;> assumption
def check3 := allW (fun x => allW (fun y => allW (fun z => fits x y z (pick x y z 15))))
theorem triple : check3 = true := by decide +kernel
theorem hide (x y z : Word) :
    ∃ p, p ≠ zero ∧ dot x p=false ∧ dot y p=false ∧ dot z p=false := by
  have h := inst _ (inst _ (inst _ triple x) y) z
  let w := pick x y z 15
  have co : ∀ a b c d : Bool, (a && (!b) && (!c) && (!d)) = true →
        a = true ∧ b = false ∧ c = false ∧ d = false := by
    intro a b c d
    cases a <;> cases b <;> cases c <;> cases d <;> intro t <;>
      first | contradiction | exact ⟨rfl,rfl,rfl,rfl⟩
  have good := co (nz w) (dot x w) (dot y w) (dot z w) h
  refine ⟨w, ?_,good.2⟩
  intro e
  have a := good.1
  rw [e] at a
  contradiction

/-- On four support points every visible character factors through the
    three independent point differences from the first point. A left
    inverse of the projected permutation gives their three labels. -/
theorem fourImpossible {B : Type} (x y z : Word) (response : Bool → Bool → Bool → B) :
  ∃ p, p ≠ zero ∧ response (dot x p) (dot y p) (dot z p)
    = response (dot x zero) (dot y zero) (dot z zero) := by
  obtain ⟨p,h,a,b,c⟩ := hide x y z
  have d0 (u : Word) : dot u zero = false := by
    obtain ⟨a,b,c,d⟩ := u
    cases a <;> cases b <;> cases c <;> cases d <;> rfl
  exact ⟨p,h,by rw [a,b,c,d0,d0,d0]⟩

/-- Probe energy numerator from the actual signed Pauli coefficients.
    The ninth, weight-four character vanishes on the five-term probe. -/
def sgn (x : Bool) (n : Int) := if x then -n else n
def energy (a b c d e f g h : Int) (s : Word) : Int :=
  163840 + 2 * (sgn s.a a + sgn s.b b + sgn (s.a ^^ s.b) c +
    sgn s.c d + sgn (s.b ^^ s.c) e + sgn s.d f + sgn (s.a ^^ s.d) g +
    sgn (s.c ^^ s.d) h)
def q := energy (-22790) (-24744) 22310 9340 (-2108) 8692 (-916) 8642
def k := energy (-1110) (-21584) (-3082) 5862 (-126) 5196 772 6920
def v := energy (-4566) (-23664) (-718) 1216 1828 1772 1500 4090
def same (x y : Word) :=
  (x.a==y.a) && (x.b==y.b) && (x.c==y.c) && (x.d==y.d)
def separated (f : Word → Int) (n : Nat) :=
  allW (fun x => allW (fun y => same x y || Nat.ble n (Int.natAbs (f x - f y))))
theorem sharp_Q : separated q 416 = true := by decide +kernel
theorem sharp_K : separated k 80 = true := by decide +kernel
theorem sharp_V : separated v 912 = true := by decide +kernel
#print axioms sharp_Q
#print axioms sharp_K
#print axioms sharp_V
#print axioms fourImpossible
end PRISM
namespace PRISM
theorem sameImplies (u v : Word) (h : same u v = true) : u=v := by
 obtain ⟨a,b,c,d⟩:=u
 obtain ⟨e,f,g,j⟩:=v
 cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> cases g <;> cases j <;> first | rfl | contradiction

def unique (f : Word → Int) :=
 allW (fun x => allW (fun y => same x y || !((Nat.ble (f x).natAbs (f y).natAbs) && (Nat.ble (f y).natAbs (f x).natAbs))))
theorem imply {a b : Bool} (h : (a || !b) = true) (h' : b=true) : a=true := by
 cases a <;> cases b <;> first | rfl | contradiction
theorem inject (f : Word → Int) (h : unique f = true)
 (x y : Word) (e : f x = f y) : x=y := by
 have b : ((Nat.ble (f x).natAbs (f y).natAbs) && (Nat.ble (f y).natAbs (f x).natAbs)) = true := by
   rw [e]
   have aux (n : Nat) : Nat.ble n n = true := by
     induction n with
     | zero => rfl
     | succ j ih => exact ih
   rw [aux];rfl
 exact sameImplies x y (imply (inst _ (inst _ h x) y) b)
theorem qUnique : unique q = true := by decide +kernel
theorem kUnique : unique k = true := by decide +kernel
theorem vUnique : unique v = true := by decide +kernel
theorem fiveWorks (x y : Word) : (q x=q y → x=y) ∧ (k x=k y → x=y) ∧ (v x=v y → x=y) :=
 ⟨inject q qUnique x y,inject k kUnique x y,inject v vUnique x y⟩
#print axioms fiveWorks
end PRISM
#print axioms PRISM.sameImplies
#print axioms PRISM.qUnique
#print axioms PRISM.inject
namespace PRISM
/- The left inverse of the four independent X-columns labels each support
   position relative to the first. On an edge the two endpoint phases XOR.
   The following collision holds simultaneously for every edge coefficient. -/
inductive Slot where | origin | first | second | third
def atSlot (x y z : Word) : Slot → Word
 | .origin => zero
 | .first => x
 | .second => y
 | .third => z
def edgeCharacter (v : Slot → Word) (p : Word) (i j : Slot) :=
  dot (v i) p ^^ dot (v j) p

theorem fourPointEnergy {B : Type} (x y z : Word)
    (value : (Slot → Slot → Bool) → B)
    (pointwise : ∀ a b, (∀ i j, a i j = b i j) → value a = value b) :
    ∃ p, p ≠ zero ∧ value (edgeCharacter (atSlot x y z) p) =
                       value (edgeCharacter (atSlot x y z) zero) := by
  obtain ⟨p,h,hx,hy,hz⟩ := hide x y z
  have neutral (w : Word) : dot w zero = false := by
    obtain ⟨a,b,c,d⟩:=w
    cases a <;> cases b <;> cases c <;> cases d <;> rfl
  have invisible (i : Slot) : dot (atSlot x y z i) p = false := by
    cases i
    · rfl
    · exact hx
    · exact hy
    · exact hz
  refine ⟨p,h,pointwise _ _ ?_⟩
  intro i j
  unfold edgeCharacter
  rw [invisible i, invisible j, neutral, neutral]

def plusW (x y : Word) : Word := ⟨x.a ^^ y.a,x.b ^^ y.b,x.c ^^ y.c,x.d ^^ y.d⟩
def probe : List Word := [word 0,word 1,word 2,word 4,word 8]
def basisHit (w i j : Word) : Int :=
  if same (plusW w i) j then sgn ((w.a && i.c) ^^ (w.b && i.d)) 1 else 0
def entry (w : Word) : Int :=
  (probe.map fun i => (probe.map fun j => basisHit w i j).sum).sum
def frameSupport := [word 1,word 2,word 3,word 4,word 6,word 8,word 9,word 12,word 15]
theorem fiveMatrix :
  (frameSupport.map entry) = [2,2,2,2,2,2,2,2,0] ∧ entry zero = 5 := by decide +kernel

/-- Each column is calculated from the actual 5 by 5 signed adjacency of
    the pulled-back basis in the labels Z₁,Z₂,X₁,X₂. -/
def contract (a b c d e f g h j : Int) (s : Word) : Int :=
  32768 * entry zero + sgn (dot s (word 1)) (a * entry (word 1)) +
  sgn (dot s (word 2)) (b * entry (word 2)) + sgn (dot s (word 3)) (c * entry (word 3)) +
  sgn (dot s (word 4)) (d * entry (word 4)) + sgn (dot s (word 6)) (e * entry (word 6)) +
  sgn (dot s (word 8)) (f * entry (word 8)) + sgn (dot s (word 9)) (g * entry (word 9)) +
  sgn (dot s (word 12)) (h * entry (word 12)) + sgn (dot s (word 15)) (j * entry (word 15))
def q5 := contract (-22790) (-24744) 22310 9340 (-2108) 8692 (-916) 8642 94
def k5 := contract (-1110) (-21584) (-3082) 5862 (-126) 5196 772 6920 (-2504)
def v5 := contract (-4566) (-23664) (-718) 1216 1828 1772 1500 4090 (-2826)
theorem projection (s : Word) : q5 s=q s ∧ k5 s=k s ∧ v5 s=v s := by
  obtain ⟨a,b,c,d⟩:=s
  cases a <;> cases b <;> cases c <;> cases d <;> exact ⟨rfl,rfl,rfl⟩
theorem fiveSigned (s t : Word) :
    (q5 s=q5 t → s=t) ∧ (k5 s=k5 t → s=t) ∧ (v5 s=v5 t → s=t) := by
  obtain ⟨a,b,c⟩ := projection s
  obtain ⟨u,w,d⟩ := projection t
  rw [a,b,c,u,w,d]
  exact fiveWorks s t
#print axioms fourPointEnergy
#print axioms fiveMatrix
#print axioms fiveSigned
end PRISM
