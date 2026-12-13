# Pure Lean 4.36.0 Formal Core (`Init` Zero-Axiom Certificates)

Twelve independent Lean 4.36.0 modules built directly on `import Init` with zero
Mathlib dependencies, zero `sorry`, zero `axiom`, zero `native_decide`, zero
`Classical`, and zero `propext` across **57 kernel-checked declarations**.

## Verification

Run the standalone verification script with Lean 4.36.0 in `PATH` (compile and
replay all modules, or pass specific module names for targeted runs):

```sh
./check.sh
```

Every checked module verifies:
1. Single `import Init` dependency with no forbidden keywords (`sorry`, `axiom`,
   `admit`, `native_decide`, `unsafe`, `partial`, `Classical`, `propext`).
2. Fresh `.olean` compilation via `lean -j2 -o`.
3. `#print axioms` reports `does not depend on any axioms` on every exported theorem.
4. Independent kernel replay via `leanchecker --fresh` and `leanchecker-paranoid --fresh`.

## Module Inventory (12 Modules, 57 Axiom-Free Declarations)

| Module | Declarations | Scope & Kernel Guarantee |
|---|---:|---|
| `Algebra` | 9 | `signedLift`, `closed`, `minimalShears`, `closedDimensions`, `readBack`, `nineSufficient`, `signedReturn`, `neutralTarget`, `selectedTarget` |
| `Structural` | 10 | `transferPhase`, `signedFiber`, `twoPivot`, `signedShear`, `rankOne`, `joint`, `projective`, `completePath`, `dimensionCount`, `covered` |
| `Support` | 11 | `sharp_Q`, `sharp_K`, `sharp_V`, `fourImpossible`, `fiveWorks`, `sameImplies`, `qUnique`, `inject`, `fourPointEnergy`, `fiveMatrix`, `fiveSigned` |
| `Defects` | 1 | `defectAll` — 223 packed row relations with terminal contributions |
| `Residual` | 1 | `residualAll` — disjoint components and pivots across all three masks (`0xff00`, `0x00ff`, `0x023a`) |
| `Signs` | 2 | `squaresAll`, `editsAll` — 15,625 adjacent null vectors and 223 admissible shear locations |
| `Ranks` | 1 | `bandAll` — triangular right-inverse witnesses across all post-shear bands |
| `Entrance` | 1 | `allCuts` — 15,624 packed Gram contractions and positive consecutive gaps for Q, K, V |
| `Vector` | 3 | `entranceNorm`, `entranceScale`, `uniqueRank` — SplitMix witness norm, common denominator, strict ordering injectivity |
| `R10Seam` | 4 | `tri_round`, `tri_round2`, `tri_round3`, `tri_left_round` — exact integer inverse of unit lower triangular dilation |
| `R11Phase` | 5 | `surplus_2_5_3`, `surplus_3_7_4`, `surplus_neg_1_6`, `destructive_unit_gain_4_9`, `destructive_unit_gain_neg3_2` — destructive-step identity & unit-gain collapse |
| `Ratchet` | 9 | `residual_quarter`, `residual_half`, `residual_two`, `residual_minus_one`, `residual_three`, `residual_unit_zero`, `residual_unit_state`, `residual_state_free_quarter`, `residual_half_leaks` |
