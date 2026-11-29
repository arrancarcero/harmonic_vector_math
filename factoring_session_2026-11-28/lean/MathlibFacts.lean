/-
  General versions of the session's ideas. Needs Mathlib.
  See README.md in this folder for how to run it.
-/
import Mathlib

/-- Fermat: a product of two numbers equals mean² − half-distance². -/
theorem fermat_identity (m d : ℤ) : (m - d) * (m + d) = m ^ 2 - d ^ 2 := by
  ring

/-- Doubling twice: (p + q)² − (q − p)² = 4pq, so the 4n walk finds the sum. -/
theorem four_n_identity (p q : ℤ) : (p + q) ^ 2 - (q - p) ^ 2 = 4 * (p * q) := by
  ring

/-- Twin primes (or any pair 2 apart) sit one step below a square. -/
theorem twin_identity (m : ℤ) : (m - 1) * (m + 1) = m ^ 2 - 1 := by
  ring

/-- Every prime past 3 sits at 6k ± 1. -/
theorem prime_six_k_pm_one (p : ℕ) (hp : p.Prime) (h : 3 < p) :
    p % 6 = 1 ∨ p % 6 = 5 := by
  have h2 : ¬ 2 ∣ p := fun hd => by
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_two hp).1 hd
    omega
  have h3 : ¬ 3 ∣ p := fun hd => by
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).1 hd
    omega
  omega

/-- On a prime clock, a square has only the mirror pair of roots. -/
theorem prime_only_mirror_roots {p : ℕ} [Fact p.Prime] (x a : ZMod p)
    (h : x ^ 2 = a ^ 2) : x = a ∨ x = -a :=
  sq_eq_sq_iff_eq_or_eq_neg.mp h
