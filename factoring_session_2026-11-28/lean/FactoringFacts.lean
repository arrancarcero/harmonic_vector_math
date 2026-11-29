/-
  Factoring session facts, checked by Lean 4 with no extra libraries.
  Run:  lean FactoringFacts.lean
  No output means every theorem below was accepted.
-/

set_option maxRecDepth 20000

/-! ## Specific numbers from the session -/

-- 221 and 2021 are composite
theorem factor_221  : 13 * 17 = 221 := by decide
theorem factor_2021 : 43 * 47 = 2021 := by decide

-- Fermat: n = mean² − d²
theorem fermat_221  : 15 * 15 - 2 * 2 = 221 := by decide
theorem fermat_2021 : 45 * 45 - 2 * 2 = 2021 := by decide

-- Doubling twice (4n): 4 × 221 = 30² − 4²
theorem four_n_221 : 30 * 30 - 4 * 4 = 4 * 221 := by decide

-- The 4n walk for 2,021,027 lands at x = 3012, y = 994
theorem four_n_2021027 : 3012 * 3012 - 994 * 994 = 4 * 2021027 := by decide
theorem factor_2021027 : 1009 * 2003 = 2021027 := by decide

-- Twin primes sit one step below a square
theorem twin_41_43   : 41 * 43 = 42 * 42 - 1 := by decide
theorem twin_101_103 : 101 * 103 = 102 * 102 - 1 := by decide

/-! ## Two answers for one location -/

-- 4 and 30 both square to 16 mod 221, and they are not mirrors
theorem nonmirror_roots : 4 * 4 % 221 = 16 ∧ 30 * 30 % 221 = 16 := by decide
theorem not_mirror : 30 ≠ 4 ∧ 30 ≠ 221 - 4 := by decide

-- 16 has exactly four square roots mod 221 (two mirror pairs)
theorem four_roots_mod_221 :
    ∀ x, x < 221 → x * x % 221 = 16 → x = 4 ∨ x = 30 ∨ x = 191 ∨ x = 217 := by
  decide

-- but on the prime clock mod 13 it has only one mirror pair
theorem one_pair_mod_13 :
    ∀ x, x < 13 → x * x % 13 = 16 % 13 → x = 4 ∨ x = 9 := by
  decide

-- the gap between the two roots exposes the factors
theorem roots_give_factors : Nat.gcd (30 - 4) 221 = 13 ∧ Nat.gcd (30 + 4) 221 = 17 := by
  decide

/-! ## General facts (true for every n) -/

-- squares never end in 2, 3, 7 or 8
theorem square_last_digit (n : Nat) :
    n ^ 2 % 10 ≠ 2 ∧ n ^ 2 % 10 ≠ 3 ∧ n ^ 2 % 10 ≠ 7 ∧ n ^ 2 % 10 ≠ 8 := by
  rw [Nat.pow_mod]
  have h : n % 10 < 10 := Nat.mod_lt _ (by decide)
  generalize n % 10 = k at h ⊢
  revert k
  decide

-- cubes only land on 0, 1 or 8 mod 9 (so their digital roots are 9, 1 or 8)
theorem cube_mod_9 (n : Nat) :
    n ^ 3 % 9 = 0 ∨ n ^ 3 % 9 = 1 ∨ n ^ 3 % 9 = 8 := by
  rw [Nat.pow_mod]
  have h : n % 9 < 9 := Nat.mod_lt _ (by decide)
  generalize n % 9 = k at h ⊢
  revert k
  decide

-- anything not divisible by 2 or 3 sits at 6k ± 1
theorem six_k_pm_one (n : Nat) (h2 : n % 2 = 1) (h3 : n % 3 ≠ 0) :
    n % 6 = 1 ∨ n % 6 = 5 := by
  omega

-- mod 3 sorting: if n leaves 2 mod 3, its two factors (neither a multiple of 3)
-- sit at 1 and 2. Stated on the mod-3 clock; Nat.mul_mod carries it to all n.
theorem mod3_sorting :
    ∀ x, x < 3 → ∀ y, y < 3 → x ≠ 0 → y ≠ 0 → x * y % 3 = 2 →
      (x = 1 ∧ y = 2) ∨ (x = 2 ∧ y = 1) := by
  decide
