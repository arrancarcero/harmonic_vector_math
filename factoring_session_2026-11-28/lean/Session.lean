/-
  Factoring session, Nov 27–28, 2026: what was presented, stated in Lean.

  Each idea is written as a definition or a claim. No claim is proved here:
  every proof is `sorry`, so Lean only checks that each statement is well
  formed and says what it means. Whether a claim is true is left open.

  Section 1 states the ideas from the conversation.
  Section 2 states the digit rules that were proposed for 2,021,027.
-/

/-! ## Basic definitions -/

/-- `n` is prime: at least 2, and its only divisors are 1 and itself. -/
def IsPrime (n : Nat) : Prop :=
  2 ≤ n ∧ ∀ d : Nat, d ∣ n → d = 1 ∨ d = n

/-- Digital root: repeatedly add the digits until one digit is left. -/
def digitalRoot (n : Nat) : Nat :=
  if n = 0 then 0 else 1 + (n - 1) % 9

/-- Number of decimal digits. -/
def numDigits (n : Nat) : Nat :=
  (Nat.toDigits 10 n).length

/-- Whole-number square root: the largest `r` with `r * r ≤ n`. -/
def floorSqrt (n : Nat) : Nat :=
  go n
where
  go : Nat → Nat
    | 0 => 0
    | k + 1 => if (k + 1) * (k + 1) ≤ n then k + 1 else go k

/-- The mean of two factors: halfway between them. -/
def mean (p q : Nat) : Nat := (p + q) / 2

/-- Half the distance between two factors. -/
def halfDistance (p q : Nat) : Nat := (q - p) / 2

/-- The gap between the square root of `p * q` and the mean of `p` and `q`. -/
def gap (p q : Nat) : Nat := mean p q - floorSqrt (p * q)


/-! ## 1. Ideas from the conversation -/

/-- If n = NP and NP = −n, then n is 0. -/
theorem n_eq_np_eq_neg_n (n np : Int) (h1 : n = np) (h2 : np = -n) : n = 0 := by
  sorry

/-- If the square root of n is exactly 2, then n is 4. -/
theorem sqrt_two_means_four (n r : Nat) (hr : r * r = n) (h : r = 2) : n = 4 := by
  sorry

/-- The mean of the opposite count (Fermat): two factors with an even sum
    multiply to mean² − halfDistance². -/
theorem mean_of_opposites (p q : Nat) (hpq : p ≤ q) (heven : (p + q) % 2 = 0) :
    p * q = mean p q * mean p q - halfDistance p q * halfDistance p q := by
  sorry

/-- Doubling the denominator twice (4n): the sum of the factors appears directly. -/
theorem doubling_twice (p q : Nat) (hpq : p ≤ q) :
    4 * (p * q) = (p + q) * (p + q) - (q - p) * (q - p) := by
  sorry

/-- Twin primes sit one step below a square. -/
theorem twin_below_square (m : Nat) (hm : 1 ≤ m) :
    (m - 1) * (m + 1) = m * m - 1 := by
  sorry

/-- Every prime past 3 sits at 6k ± 1. -/
theorem prime_six_k_pm_one (p : Nat) (hp : IsPrime p) (h : 3 < p) :
    p % 6 = 1 ∨ p % 6 = 5 := by
  sorry

/-- Primes past 3 never have digital root 3, 6 or 9. -/
theorem prime_digital_root (p : Nat) (hp : IsPrime p) (h : 3 < p) :
    digitalRoot p ≠ 3 ∧ digitalRoot p ≠ 6 ∧ digitalRoot p ≠ 9 := by
  sorry

/-- A square of a whole number never ends in 2, 3, 7 or 8. -/
theorem square_last_digit (n : Nat) :
    n * n % 10 ≠ 2 ∧ n * n % 10 ≠ 3 ∧ n * n % 10 ≠ 7 ∧ n * n % 10 ≠ 8 := by
  sorry

/-- A cube lands only on 0, 1 or 8 on the mod-9 clock. -/
theorem cube_mod_nine (n : Nat) :
    n * n * n % 9 = 0 ∨ n * n * n % 9 = 1 ∨ n * n * n % 9 = 8 := by
  sorry

/-- On a prime clock, two numbers with the same square are the same
    or mirrors of each other. -/
theorem prime_clock_mirror_only (p x a : Nat) (hp : IsPrime p)
    (hx : x < p) (ha : a < p) (h : x * x % p = a * a % p) :
    x = a ∨ x + a = p := by
  sorry

/-- Two answers for one location: when n is a product of two different
    odd primes, some square has roots that are neither equal nor mirrors. -/
theorem composite_clock_two_answers (p q : Nat) (hp : IsPrime p) (hq : IsPrime q)
    (hp2 : p ≠ 2) (hq2 : q ≠ 2) (hpq : p ≠ q) :
    ∃ x a : Nat, x < p * q ∧ a < p * q ∧
      x * x % (p * q) = a * a % (p * q) ∧ x ≠ a ∧ x + a ≠ p * q := by
  sorry

/-- The two non-mirror answers expose a factor. -/
theorem two_answers_expose_factor (n x a : Nat) (hx : x < n) (ha : a < n)
    (hxa : a < x) (h : x * x % n = a * a % n) (hne : x + a ≠ n) :
    1 < Nat.gcd (x - a) n ∧ Nat.gcd (x - a) n < n := by
  sorry

/-- Mod-3 sorting: if p * q leaves 2 on the mod-3 clock, one factor sits
    at 1 and the other at 2. -/
theorem mod_three_sorting (p q : Nat) (hp : p % 3 ≠ 0) (hq : q % 3 ≠ 0)
    (h : p * q % 3 = 2) :
    (p % 3 = 1 ∧ q % 3 = 2) ∨ (p % 3 = 2 ∧ q % 3 = 1) := by
  sorry


/-! ## 2. Digit rules proposed for 2,021,027 = 1,009 × 2,003 -/

/-- Rule A: the digital root of √n plus its digit count gives the digital
    root of the mean. -/
theorem rule_digital_root_of_mean (p q : Nat) (hp : IsPrime p) (hq : IsPrime q)
    (hpq : p < q) :
    digitalRoot (digitalRoot (floorSqrt (p * q)) + numDigits (floorSqrt (p * q)))
      = digitalRoot (mean p q) := by
  sorry

/-- Rule B: the digital root of √n as the tens digit and its digit count
    as the ones digit give the gap. -/
theorem rule_gap (p q : Nat) (hp : IsPrime p) (hq : IsPrime q) (hpq : p < q) :
    10 * digitalRoot (floorSqrt (p * q)) + numDigits (floorSqrt (p * q)) = gap p q := by
  sorry

/-- Rule C: the digital root of √n divided by its digit count gives the
    ratio of the factors (whole-number division). -/
theorem rule_ratio (p q : Nat) (hp : IsPrime p) (hq : IsPrime q) (hpq : p < q) :
    digitalRoot (floorSqrt (p * q)) / numDigits (floorSqrt (p * q)) = q / p := by
  sorry
