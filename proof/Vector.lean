import Init
namespace PRISM
set_option maxHeartbeats 0
set_option maxRecDepth 8192
-- Fixed 64-bit XOR without a dependency on extensional array equality.
def xorN : Nat → Nat → Nat → Nat
 | 0,_,_ => 0
 | k+1,x,y => (x+y)%2 + 2*xorN k (x/2) (y/2)
def split (j : Nat) : Nat :=
 let x := (j + 0x9E3779B97F4A7C15) % 2^64
 let y := (xorN 64 x (x/2^30) * 0xBF58476D1CE4E5B9) % 2^64
 let z := (xorN 64 y (y/2^27) * 0x94D049BB133111EB) % 2^64
 xorN 10 z (z/2^31)
def magnitude (j : Nat) :=
 let v := split j
 if Nat.ble 512 v then v - 512 else 512 - v
def normPrefix : Nat → Nat
 | 0 => 0
 | n+1 => normPrefix n + magnitude n * magnitude n
theorem entranceNorm : normPrefix 256 = 21928320 := by decide +kernel
theorem entranceScale : 256 * 32768 * normPrefix 256 = 183948080578560 := by
 rw [entranceNorm]
#print axioms entranceNorm
#print axioms entranceScale
end PRISM
namespace PRISM
def numeral (x i : Nat) := (x >>> (60*i)) % 1152921504606846976
def orderGap (x idx delta : Nat) : Nat → Bool
  | 0 => true
  | n+1 => Nat.ble (numeral x (idx%16) + delta) (numeral x ((idx /16)%16)) &&
       orderGap x (idx /16) delta n
def reading (x idx : Nat) : Nat → Nat
 | 0 => numeral x (idx%16)
 | n+1 => reading x (idx/16) n
theorem both {a b : Bool} (h : (a && b)=true) : a=true ∧ b=true := by
 cases a <;> cases b <;> first | contradiction | exact ⟨rfl,rfl⟩
theorem adjacentGap (x idx delta n : Nat) (d : 1 ≤ delta)
 (ok : orderGap x idx delta n=true) (i : Nat) (hi : i<n) :
 reading x idx i < reading x idx (i+1) := by
 induction n generalizing idx i with
 | zero => exact False.elim (Nat.not_lt_zero i hi)
 | succ n ih =>
   have h:=both ok
   cases i with
   | zero =>
     exact Nat.le_trans (Nat.add_le_add_left d _) (Nat.le_of_ble_eq_true h.1)
   | succ i => exact ih _ h.2 _ (Nat.lt_of_succ_lt_succ hi)
theorem separatedGap (x idx delta n : Nat) (d : 1 ≤ delta)
 (ok : orderGap x idx delta n=true) (i j : Nat) (ij : i<j) (hj : j≤n) :
 reading x idx i < reading x idx j := by
 induction j with
 | zero => exact False.elim (Nat.not_lt_zero i ij)
 | succ j ih =>
   have hj' : j<n:=hj
   have a:=adjacentGap x idx delta n d ok j hj'
   cases Nat.lt_or_eq_of_le (Nat.le_of_succ_le_succ ij) with
   | inl h => exact Nat.lt_trans (ih h (Nat.le_of_lt hj')) a
   | inr h => rw [h];exact a
theorem uniqueRank (x idx delta : Nat) (d : 1 ≤ delta)
 (ok : orderGap x idx delta 15=true) (i j : Nat) (hi : i≤15) (hj : j≤15)
 (eq : reading x idx i = reading x idx j) : i=j := by
 rcases Nat.lt_trichotomy i j with h|h|h
 · have a:=separatedGap _ _ _ _ d ok i j h hj
   rw [eq] at a
   exact False.elim (Nat.lt_irrefl _ a)
 · exact h
 · have a:=separatedGap _ _ _ _ d ok j i h hi
   rw [eq] at a
   exact False.elim (Nat.lt_irrefl _ a)
#print axioms uniqueRank
end PRISM
