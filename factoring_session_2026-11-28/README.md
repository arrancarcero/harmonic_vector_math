# Factoring session notes — Nov 27–28, 2026

A long conversation exploring P vs NP through factoring, mirrors, mods and
square roots. These notes record the ideas raised, which known methods they
lined up with, and what was tested in code.

## The starting question

P vs NP asks whether every problem whose answer is quick to **check** is
also quick to **find**. "Quick" means the number of steps grows like a
polynomial in the size of the input (n², n³), not like 2ⁿ. It counts steps,
not seconds, so computer speed drops out of the question.

P and NP are names for groups of problems, not numbers, so they can't be
solved for like an equation. Factoring was used as the working example,
though it is not known to be one of the hardest NP problems.

## Ideas raised and where they connect

Ranked by how directly they matched a working method.

| Idea from the conversation | Known method / fact | Result |
|---|---|---|
| The mean of the opposite count | **Fermat's method** (1640s): n = mean² − d² | 2021 = 45² − 2² = 43 × 47 in one step |
| Doubling the denominator twice (use 4n) | **Lehman's method** (1974), about n^(1/3) steps | 4 × 221 = 884 = 30² − 4² → 13 × 17 |
| Two answers for one location | Non-mirror square roots: basis of the **quadratic and number field sieves** | 4² ≡ 30² ≡ 16 (mod 221); gcd(30 − 4, 221) = 13 |
| Quadrants, sign flips, a sphere of coordinates | **Chinese remainder theorem**: mod 221 is a torus of (mod 13, mod 17) | The 4 roots of 16 are (±4, ±4); one-sided flips expose the factors |
| Ruling out by frequency | **Wheel factorization**, last-digit filters | Fixed saving only (8 of every 30 candidates remain) |
| Mirrors / opposite points | Symmetry of xy = n | Explains the √n cutoff; saves a factor of 4 |
| Rounding errors as markers | **Hart's one-line method** (2012) | Rounding gap of √2021 ≈ 0.0445 ≈ d²/(2·mean) = 4/90 |
| Quantizing possibilities / frequencies | **Shor's algorithm** (quantum, polynomial time) | 1/221 repeats every 48 digits; 10²⁴ ≡ (+1, −1) gives factor 13 |
| Monte Carlo / entropy that "knows when to restart" | **Pollard's rho** (1975), "A Monte Carlo method for factorization", about n^(1/4) steps | 2,000,009,000,009 split in 1,276 steps |
| Golden ratio | Fibonacci/Lucas sequences, **Williams' p+1 method** | Works only when p+1 has small factors |

## Key facts that came out of it

- **Composite vs prime:** a square mod n has 4 roots in 2 mirror pairs when
  n = p × q, but only 1 pair when n is prime. The second pair holds the factors.
- **Step count of the Fermat walk** ≈ 2 × (mean − √n) + 1 in the 4n version.
  For 2,021,027 = 1,009 × 2,003: gap ≈ 84, steps = 169 (84 + 84 + 1).
- **The gap grows with the square** of how far apart the factors are, which
  is why far-apart factors defeat Fermat.
- **Twin primes** are always one step below a square: 41 × 43 = 42² − 1.
- **Primes past 3** sit at 6k ± 1, leave 1 or 2 mod 3 about half the time
  each, and never have digital root 3, 6 or 9.
- **Squares** never end in 2, 3, 7 or 8. **Cubes** have digital root 1, 8 or 9 only.
- **Mod 3 sorting:** if n ≡ 2 (mod 3), its two prime factors sit at 1 and 2.
  Example: 221 = 13 × 17, 2021 = 43 × 47.

## The wall every method hits

Each trick cuts the search by a fixed amount (half, a quarter, 8/30). A
polynomial method would need a signal that keeps halving the search at
every step, like binary search. No one has found one for factoring on an
ordinary computer, and a fast factoring method still would not settle
P vs NP.

## Rules that were tested and ruled out

Tested with Python on thousands of random products of two primes:

| Rule | Matched on 2,021,027? | Overall hit rate | Chance level |
|---|---|---|---|
| dr(⌊√n⌋) + digit count → dr(mean) | yes | 10% | ~11% |
| dr(⌊√n⌋) as tens, digit count as ones → gap | 84 vs 85 | 0.5% | — |
| dr(⌊√n⌋) ÷ digit count → factor ratio | 2 vs 1.99 | no pattern | — |

2,021,027 happened to hit several coincidences at once. One number can fit
almost any rule by luck; testing across many numbers separates pattern from
coincidence.

## The test ladder

Each rung is about 1,000× bigger. All factors verified prime.

| n | Factors |
|---|---|
| 2,021 | 43 × 47 |
| 2,021,027 | 1,009 × 2,003 |
| 2,000,312,869 | 31,627 × 63,247 |
| 2,000,009,000,009 | 1,000,003 × 2,000,003 |

## Results from `factor_ladder.py`

| n | Trial + wheel | Fermat 4n | Hart | Monte Carlo |
|---|---|---|---|---|
| 2,021 | 14 | 1 | 1 | 5 |
| 14,189 (7 × 2,027) | 4 | 1,796 | 273 | 1 |
| 2,021,027 | 272 | 169 | 8 | 45 |
| 2,000,312,869 | 8,436 | 5,425 | 8 | 203 |
| 2,000,009,000,009 | 266,670 | 171,573 | 8 | 1,276 |
| 2,024,359 (337 × 6,007) | 92 | 3,499 | 72 | 11 |
| 1,997,831,029 (12,347 × 161,807) | 3,295 | 84,760 | 3,360 | 132 |

Hart's constant 8 steps on the main ladder is an artifact: every rung has
factors about 2:1 apart, which its multiplier k = 8 fits exactly. Uneven
ratios make its step count climb too.

Monte Carlo (Pollard's rho) does not depend on the factor ratio. Its steps
grow like the square root of the smaller factor (about 32, 178, 1,000 on
the main rungs), so about 5× per rung while n grows 1,000×: fast, but
still exponential in the digit count.

Run it with:

```
python factor_ladder.py
```

## Next step

Fill in `your_method` in `factor_ladder.py` with your own rule and rerun the
ladder. A real breakthrough would show up as a step count that grows slowly
(like a power of the digit count) as the rungs climb, instead of ~30× or
~1000× per rung.

## Other threads touched on

- P vs NP can't decide between interpretations of quantum mechanics: they
  predict the same results, so proofs can't separate them.
- Measurement gives random outcomes, not chosen ones; Grover's search gives
  only a square-root speedup for blind search.
- Gödel asked essentially the P vs NP question in a 1956 letter to von Neumann.
- Simulated annealing borrows nature's "heat up and restart" strategy.
